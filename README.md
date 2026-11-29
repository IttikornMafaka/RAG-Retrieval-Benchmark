# RAGLab

**A retrieval benchmark for comparing dense, sparse, hybrid, and reranked search.**

RAGLab compares which documents each retrieval method returns, how well it ranks relevant documents, and how much time it spends retrieving them. Each method exposes a ranked list of document IDs and scores.

![Demo latency comparison across the five retrieval methods](reports/figures/demo/latency_comparison.png)

## Retrieval methods

| ID | Method | Ranking pipeline |
| --- | --- | --- |
| E1 | Dense | BGE-small embeddings → cosine similarity |
| E2 | Sparse | Tokenization → BM25 |
| E3 | Hybrid | Dense + BM25 → Reciprocal Rank Fusion |
| E4 | Dense + Reranking | Dense candidates → MiniLM Cross-Encoder |
| E5 | Hybrid + Reranking | Dense + BM25 → Reciprocal Rank Fusion → MiniLM Cross-Encoder |

The demo uses up to 100 candidates for fusion and reranking, returns up to 10 results, and sets the RRF constant to 60.

## Run locally

Use Python 3.11 or later and [uv](https://docs.astral.sh/uv/). From the project root, run:

```powershell
uv sync
uv run python main.py
```

The default entry point runs on CPU. The first run may download the BGE-small and MiniLM model weights. It prints the ranked results and saves PNG figures to `reports/figures/demo/`. Figures for metrics that tie across all methods are omitted.

## Demo results

The included demo uses one query, three documents, and one manually assigned relevance judgment. It runs five timed searches per method after warm-up and measures one build per index. The figures document this demo run. A dataset-level comparison requires running the evaluation on NFCorpus.

| View | What it shows |
| --- | --- |
| [Latency comparison](reports/figures/demo/latency_comparison.png) | Mean retrieval time per query |
| [Latency percentiles](reports/figures/demo/latency_percentiles.png) | P50 and P95 across timed runs |
| [Index construction](reports/figures/demo/indexing_time_comparison.png) | Dense and BM25 build times |
| [Reranking overhead](reports/figures/demo/reranking_overhead.png) | Change in mean latency for E4 versus E1 and E5 versus E3 |
| [Summary table](reports/figures/demo/benchmark_summary.png) | Metrics that differ across methods |

## Dataset

Download [BEIR NFCorpus on Hugging Face](https://huggingface.co/datasets/BeIR/nfcorpus) for dataset-level experiments. Keep local dataset files under `Dataset/`, which Git ignores.

NFCorpus supplies document text, search queries, and graded relevance judgments (qrels). Use the development split to choose retrieval settings and the official test split for final evaluation. The current `main.py` runs the built-in demo independently of the dataset.

## Project layout

```text
main.py                          Demo entry point
src/rag_retrieval_benchmark/
  indexing/                      Dense and BM25 index construction
  retrieval/                     Search, rank fusion, and reranking
  evaluation/                    Per-query ranking metrics
  visualization/                 Matplotlib figure export
reports/figures/demo/            Generated demo figures
```

## Author

[IttikornMafaka on GitHub](https://github.com/IttikornMafaka)
