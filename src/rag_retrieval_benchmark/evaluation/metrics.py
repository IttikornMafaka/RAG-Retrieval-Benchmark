from math import log2

def recall_at_k(results: list[tuple[str, float]],qrels: dict[str, int],k: int = 10,) -> float:
    """Return the fraction of relevant documents retrieved in the top k."""
    if k <= 0:
        raise ValueError("k must be positive")

    relevant_ids = {
        document_id for document_id, grade in qrels.items() if grade > 0
    }
    if not relevant_ids:
        return 0.0

    retrieved_ids = {document_id for document_id, _ in results[:k]}
    return len(retrieved_ids & relevant_ids) / len(relevant_ids)

def reciprocal_rank_at_k(
    results: list[tuple[str, float]],
    qrels: dict[str, int],
    k: int = 10,
) -> float:
    for rank, (document_id, _) in enumerate(results[:k], start=1):
        if qrels.get(document_id, 0) > 0:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(results: list[tuple[str, float]],qrels: dict[str, int],k: int = 10,) -> float:
    dcg = sum(max(0, qrels.get(document_id, 0)) / log2(rank + 1)for rank, (document_id, _) in enumerate(results[:k], start=1))

    ideal_grades = sorted((grade for grade in qrels.values() if grade > 0),reverse=True,)[:k]
    ideal_dcg = sum(grade / log2(rank + 1)for rank, grade in enumerate(ideal_grades, start=1))

    return dcg / ideal_dcg if ideal_dcg else 0.0


def evaluate_query(results: list[tuple[str, float]],qrels: dict[str, int],) -> dict[str, float]:
    """Evaluate one query using its ranked results and relevance judgments."""
    metrics = {}

    for k in (5, 10):
        retrieved_ids = {document_id for document_id, _ in results[:k]}
        hits = sum(qrels.get(document_id, 0) > 0 for document_id in retrieved_ids)

        metrics[f"Recall@{k}"] = recall_at_k(results, qrels, k)
        metrics[f"Precision@{k}"] = hits / k
        metrics[f"HitRate@{k}"] = float(hits > 0)

    metrics["RR@10"] = reciprocal_rank_at_k(results, qrels)
    metrics["nDCG@10"] = ndcg_at_k(results, qrels)
    return metrics