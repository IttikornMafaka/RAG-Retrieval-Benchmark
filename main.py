from pathlib import Path
from time import perf_counter

import numpy as np

from sentence_transformers import CrossEncoder, SentenceTransformer

from src.rag_retrieval_benchmark.evaluation.metrics import evaluate_query
from src.rag_retrieval_benchmark.visualization.charts import save_benchmark_charts
from src.rag_retrieval_benchmark.indexing.dense_index import build_dense_index
from src.rag_retrieval_benchmark.indexing.sparse_index import build_sparse_index
from src.rag_retrieval_benchmark.retrieval.bm25 import search_bm25
from src.rag_retrieval_benchmark.retrieval.dense import search_dense
from src.rag_retrieval_benchmark.retrieval.dense_reranker import (
    search_dense_reranked,
)
from src.rag_retrieval_benchmark.retrieval.hybrid import reciprocal_rank_fusion
from src.rag_retrieval_benchmark.retrieval.hybrid_reranker import (
    search_hybrid_reranked,
)


def main() -> None:
    documents_by_id = {
        "doc-1": "Asthma symptoms and treatment options",
        "doc-2": "How to grow tomatoes in a garden",
        "doc-3": "Exercise and respiratory health",
    }
    document_ids = list(documents_by_id)
    document_texts = list(documents_by_id.values())

    query = "How is asthma treated?"
    final_k = 10
    candidate_k = 100
    rrf_k = 60

    # โหลดโมเดลและสร้าง index ครั้งเดียวก่อนทดลอง
    model = SentenceTransformer("BAAI/bge-small-en-v1.5", device="cpu")
    reranker = CrossEncoder(
        "cross-encoder/ms-marco-MiniLM-L-6-v2", device="cpu"
    )
    start = perf_counter()
    document_embeddings = build_dense_index(model, document_texts)
    dense_index_ms = (perf_counter() - start) * 1_000

    start = perf_counter()
    bm25 = build_sparse_index(document_texts)
    sparse_index_ms = (perf_counter() - start) * 1_000

    def dense(k: int = final_k):
        return search_dense(model, document_embeddings, document_ids, query, top_k=k)

    def sparse(k: int = final_k):
        return search_bm25(bm25, document_ids, query, top_k=k)

    def hybrid():
        return reciprocal_rank_fusion(
            dense(candidate_k), sparse(candidate_k), top_k=final_k, rrf_k=rrf_k
        )

    experiments = {
        "E1 Dense": dense,
        "E2 BM25": sparse,
        "E3 Hybrid": hybrid,
        "E4 Dense + Reranking": lambda: search_dense_reranked(
            model, reranker, document_embeddings, document_ids, documents_by_id,
            query, candidate_k=candidate_k, top_k=final_k,
        ),
        "E5 Hybrid + Reranking": lambda: search_hybrid_reranked(
            model, reranker, bm25, document_embeddings, document_ids,
            documents_by_id, query, candidate_k=candidate_k, top_k=final_k,
            rrf_k=rrf_k,
        ),
    }

    demo_qrels = {"doc-1": 1}
    summaries = {}
    print("Dense Index shape =", document_embeddings.shape)
    print("Query =", query)

    for name, search in experiments.items():
        search()  # Warm up before timing.
        latencies = []
        for _ in range(5):
            start = perf_counter()
            results = search()
            latencies.append((perf_counter() - start) * 1_000)

        metrics = evaluate_query(results, demo_qrels)
        metrics["MRR@10"] = metrics.pop("RR@10")
        summaries[name] = {
            **metrics,
            "latency_ms": float(np.mean(latencies)),
            "latency_p50_ms": float(np.percentile(latencies, 50)),
            "latency_p95_ms": float(np.percentile(latencies, 95)),
        }
        print(f"\n{name}")
        for rank, (document_id, score) in enumerate(results, start=1):
            print(f"{rank}. {document_id} | score={score:.6f}")

    figures_dir = Path(__file__).resolve().parent / "reports" / "figures" / "demo"
    save_benchmark_charts(
        summaries,
        figures_dir,
        indexing_caption=f"Demo | {len(document_ids)} documents | 1 build per index",
        indexing_times_ms={"Dense index": dense_index_ms, "BM25 index": sparse_index_ms},
        reranking_overhead_ms={
            "E4 minus E1": summaries["E4 Dense + Reranking"]["latency_ms"]
            - summaries["E1 Dense"]["latency_ms"],
            "E5 minus E3": summaries["E5 Hybrid + Reranking"]["latency_ms"]
            - summaries["E3 Hybrid"]["latency_ms"],
        },
        caption="Demo · 1 query · 3 documents · 5 timed runs per method",
    )
    print(f"\nDemo charts saved to {figures_dir}")


if __name__ == "__main__":
    main()
