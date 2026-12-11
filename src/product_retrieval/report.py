"""Render experiment evidence without importing the training stack."""

import json
from collections import Counter
from pathlib import Path

from .evaluation import bootstrap


def plot(
    path: Path,
    series: dict[str, list[float]],
    title: str,
    x_label: str,
    y_label: str,
    unit_interval: bool,
    categories: list[str] | None = None,
) -> None:
    nonempty = {name: data for name, data in series.items() if data}
    if not nonempty:
        return

    from matplotlib import rc_context
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(8, 4.2), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots()
    for i, (name, data) in enumerate(nonempty.items()):
        if categories:
            width = 0.82 / len(nonempty)
            positions = [index - 0.41 + width * (i + 0.5) for index in range(len(data))]
            axes.bar(positions, data, width=width, label=name)
        else:
            axes.plot(
                range(1, len(data) + 1),
                data,
                label=name,
                marker="o" if len(data) <= 48 else None,
                markersize=3,
            )
    if categories:
        axes.set_xticks(range(len(categories)), categories)
    if unit_interval:
        axes.set_ylim(0, 1)
    axes.set(title=title, xlabel=x_label, ylabel=y_label)
    axes.set_axisbelow(True)
    axes.grid(axis="y", alpha=0.25)
    axes.spines[["top", "right"]].set_visible(False)
    axes.legend(frameon=False, loc="best")
    with rc_context({"svg.fonttype": "none", "svg.hashsalt": "product-retrieval"}):
        figure.savefig(path, metadata={"Date": None})
    path.write_text(
        "\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n"
    )


def report(output: Path, scores: list[Path], logs: list[Path]) -> None:
    loaded = [(path.stem, json.loads(path.read_text())) for path in scores]
    reference = loaded[0][1]
    if any(
        run[key] != reference[key]
        for _, run in loaded
        for key in ("protocol", "data", "split")
    ):
        raise ValueError(
            "Report inputs must share a frozen evaluation protocol and split"
        )
    output.mkdir(parents=True, exist_ok=False)
    lines = [
        "# Retrieval evaluation",
        "",
        f"Split **{reference['split']}**.",
        "",
        "| Run | Locale | Recall@10 | Recall@50 | Recall@100 | NDCG@10 | MRR@10 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    fields = ("recall@10", "recall@50", "recall@100", "ndcg@10", "mrr@10")
    quality = {}
    failures = {}
    intervals = {}
    for name, run in loaded:
        for locale, result in run["metrics"].items():
            values = " | ".join(f"{result[key]:.4f}" for key in fields)
            lines.append(f"| {name} | {locale} | {values} |")
        quality[name] = [
            run["metrics"][locale]["ndcg@10"] for locale in sorted(reference["metrics"])
        ]
        worst = sorted(
            run["per_query"],
            key=lambda row: (row["metrics"]["ndcg@10"], -row["unjudged_at10"]),
        )[:20]
        failures[name] = {
            "by_locale": {
                locale: {
                    "queries": len(rows),
                    "queries_without_known_exact": sum(
                        row["known_exact"] == 0 for row in rows
                    ),
                    "queries_with_exact_but_zero_mrr": sum(
                        row["known_exact"] > 0 and row["metrics"]["mrr@10"] == 0
                        for row in rows
                    ),
                    "first_result_labels": dict(
                        Counter(row["top_label"] for row in rows)
                    ),
                    "mean_unjudged_at10": sum(row["unjudged_at10"] for row in rows)
                    / len(rows),
                }
                for locale in sorted(run["metrics"].keys() - {"all"})
                if (rows := [r for r in run["per_query"] if r["locale"] == locale])
            },
            "lowest_ndcg_examples": worst,
        }
        if run is not reference:
            intervals[name] = bootstrap(reference["per_query"], run["per_query"])
    lines += [
        "",
        "| Run | Build seconds | Retrieval seconds | Queries/s | Catalog embeddings/s | Peak RSS MiB | Peak CUDA MiB |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, run in loaded:
        timing, memory = run["timing"], run["memory"]
        rate = timing["catalog_embeddings_per_s"]
        lines.append(
            f"| {name} | {timing['build_s']:.3f} | {timing['retrieve_s']:.3f} | "
            f"{timing['queries_per_s']:.2f} | "
            f"{format(rate, '.2f') if rate is not None else 'n/a'} | "
            f"{memory['cpu_peak_rss_bytes'] / 2**20:.1f} | "
            f"{memory['gpu_peak_allocated_bytes'] / 2**20:.1f} |"
        )
    lines += [
        "",
        f"Paired bootstrap intervals use **{loaded[0][0]}** as the reference.",
    ]
    (output / "comparison.md").write_text("\n".join(lines) + "\n")
    (output / "bootstrap.json").write_text(json.dumps(intervals, indent=2))
    (output / "failure-cases.json").write_text(
        json.dumps(failures, ensure_ascii=False, indent=2)
    )
    names = {"all": "Overall", "es": "Spanish", "jp": "Japanese", "us": "US English"}
    plot(
        output / "quality.svg",
        quality,
        "Validation retrieval quality"
        if reference["split"] == "validation"
        else "Held-out retrieval quality",
        "Query locale",
        "NDCG@10",
        True,
        [names.get(locale, locale) for locale in sorted(reference["metrics"])],
    )
    events = {
        (path.parent.name if path.name == "events.jsonl" else path.stem): [
            json.loads(line) for line in path.read_text().splitlines()
        ]
        for path in logs
    }
    plot(
        output / "training-loss.svg",
        {
            name: [row["loss"] for row in rows if row["event"] == "step"]
            for name, rows in events.items()
        },
        "Contrastive training loss",
        "Optimizer step",
        "Loss",
        False,
    )
    plot(
        output / "validation.svg",
        {
            name: [
                row["metrics"]["all"]["ndcg@10"]
                for row in rows
                if row["event"] == "validation"
            ]
            for name, rows in events.items()
        },
        "Validation retrieval quality",
        "Epoch",
        "NDCG@10",
        True,
    )
