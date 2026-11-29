from math import isclose
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt


def save_benchmark_charts(
    summaries: dict[str, dict[str, float]],
    output_dir: Path,
    *,
    indexing_times_ms: dict[str, float] | None = None,
    reranking_overhead_ms: dict[str, float] | None = None,
    caption: str = "",
    indexing_caption: str = "",
) -> None:
    """Export figures from the supplied benchmark measurements."""
    if not summaries:
        raise ValueError("Provide at least one benchmark summary.")

    output_dir.mkdir(parents=True, exist_ok=True)
    names = list(summaries)
    quality_metrics = (
        "Recall@5", "Recall@10", "Precision@5", "Precision@10",
        "HitRate@5", "HitRate@10", "MRR@10", "nDCG@10",
    )

    def values(metric: str) -> list[float]:
        return [summaries[name][metric] for name in names]

    def varies(scores: list[float]) -> bool:
        return any(
            not isclose(score, scores[0], rel_tol=0.0, abs_tol=1e-12)
            for score in scores[1:]
        )

    def save(fig, filename: str, figure_caption: str = caption) -> None:
        if figure_caption:
            fig.text(0.5, 0.02, figure_caption, ha="center", fontsize=9, color="#475569")
        fig.tight_layout(rect=(0, 0.05, 1, 1))
        fig.savefig(output_dir / filename, dpi=180)
        plt.close(fig)

    def bars(labels, series, title, axis_label, filename, *, bounded=False, show_values=False, figure_caption=caption):
        series = {label: scores for label, scores in series.items() if varies(scores)}
        if not series:
            (output_dir / filename).unlink(missing_ok=True)
            return

        fig, ax = plt.subplots(figsize=(9, 4.5))
        positions = np.arange(len(labels))
        height = 0.7 / len(series)
        for i, (label, scores) in enumerate(series.items()):
            offset = (i - (len(series) - 1) / 2) * height
            bars = ax.barh(positions + offset, scores, height=height, label=label)
            if show_values:
                ax.bar_label(
                    bars, labels=[f"{score:.4g} ms" for score in scores], padding=5
                )
                ax.margins(x=0.22)
        if len(series) > 1:
            ax.legend()
        if bounded:
            ax.set_xlim(0, 1.05)
        ax.set_yticks(positions, labels)
        ax.invert_yaxis()
        ax.set(title=title, xlabel=axis_label)
        ax.set_axisbelow(True)
        ax.grid(axis="x", alpha=0.25)
        save(fig, filename, figure_caption)

    specs = [
        (("Recall@5", "Recall@10"), "Recall", "recall_comparison.png"),
        (("Precision@10",), "Precision@10", "precision_comparison.png"),
        (("MRR@10",), "MRR@10", "mrr_comparison.png"),
        (("nDCG@10",), "nDCG@10", "ndcg_comparison.png"),
    ]
    for metrics, title, filename in specs:
        series = {metric: values(metric) for metric in metrics}
        bars(names, series, title, "Score (0–1)", filename, bounded=True)

    bars(names, {"Mean": values("latency_ms")}, "Mean retrieval latency",
         "Milliseconds per query", "latency_comparison.png")
    bars(names, {"P50": values("latency_p50_ms"), "P95": values("latency_p95_ms")},
         "P50 and P95 retrieval latency", "Milliseconds per query",
         "latency_percentiles.png")

    if indexing_times_ms:
        bars(list(indexing_times_ms), {"Build time": list(indexing_times_ms.values())},
             "Index construction time", "Milliseconds", "indexing_time_comparison.png", show_values=True,
             figure_caption=indexing_caption)
    if reranking_overhead_ms:
        bars(list(reranking_overhead_ms), {"Latency difference": list(reranking_overhead_ms.values())},
             "Reranking overhead by pipeline comparison", "Difference in mean latency (ms/query)",
             "reranking_overhead.png")

    if varies(values("nDCG@10")) and varies(values("latency_ms")):
        fig, ax = plt.subplots(figsize=(9, 5))
        for name, latency, score in zip(names, values("latency_ms"), values("nDCG@10"), strict=True):
            ax.scatter(latency, score, label=name, s=65)
        ax.set(title="Ranking quality versus latency", xlabel="Mean latency (ms/query)",
               ylabel="nDCG@10", ylim=(0, 1.05))
        ax.legend(loc="lower right")
        ax.grid(alpha=0.25)
        save(fig, "quality_vs_latency.png")
    else:
        (output_dir / "quality_vs_latency.png").unlink(missing_ok=True)

    quality_metrics = tuple(metric for metric in quality_metrics if varies(values(metric)))
    if quality_metrics:
        quality = [[summaries[name][metric] for metric in quality_metrics] for name in names]
        fig, ax = plt.subplots(figsize=(12, 4.5))
        image = ax.imshow(quality, vmin=0, vmax=1, cmap="Blues", aspect="auto")
        ax.set(title="Retrieval quality heatmap")
        ax.set_xticks(range(len(quality_metrics)), quality_metrics, rotation=35, ha="right")
        ax.set_yticks(range(len(names)), names)
        for row, scores in enumerate(quality):
            for column, score in enumerate(scores):
                ax.text(column, row, f"{score:.2f}", ha="center", va="center",
                        color="white" if score > 0.6 else "#0f172a")
        fig.colorbar(image, ax=ax, label="Score")
        save(fig, "performance_heatmap.png")
    else:
        (output_dir / "performance_heatmap.png").unlink(missing_ok=True)

    latency_columns = {
        label: metric
        for label, metric in {
            "Mean ms": "latency_ms",
            "P50 ms": "latency_p50_ms",
            "P95 ms": "latency_p95_ms",
        }.items()
        if varies(values(metric))
    }
    if not quality_metrics and not latency_columns:
        (output_dir / "benchmark_summary.png").unlink(missing_ok=True)
        return

    fig, ax = plt.subplots(figsize=(13, 4))
    ax.axis("off")
    ax.set_title("Benchmark summary")
    rows = [
        [f"{summaries[name][metric]:.3f}" for metric in quality_metrics]
        + [f"{summaries[name][metric]:.2f}" for metric in latency_columns.values()]
        for name in names
    ]
    table = ax.table(
        cellText=rows, rowLabels=names,
        colLabels=[*quality_metrics, *latency_columns],
        cellLoc="center", loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1, 1.5)
    save(fig, "benchmark_summary.png")
