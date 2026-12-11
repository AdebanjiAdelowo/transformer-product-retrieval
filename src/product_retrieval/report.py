"""Render experiment evidence without importing the training stack."""

import html
import json
from collections import Counter
from pathlib import Path

from .evaluation import bootstrap


def svg(
    path: Path, series: dict[str, list[float]], title: str, unit_interval: bool
) -> None:
    nonempty = {name: data for name, data in series.items() if data}
    values = [value for data in nonempty.values() for value in data]
    if not values:
        return
    low, high = (0.0, 1.0) if unit_interval else (min(0.0, min(values)), max(values))
    high = max(low + 1e-8, high)
    count = max(map(len, nonempty.values()))
    height = 350 + 20 * len(nonempty)
    items = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="720" height="{height}" viewBox="0 0 720 {height}">',
        f'<title>{html.escape(title)}</title><rect width="100%" height="100%" fill="white"/>',
        f'<text x="60" y="24" font-size="17">{html.escape(title)}</text>',
    ]
    for tick in range(6):
        y = 52 + 48 * tick
        value = high - (high - low) * tick / 5
        items.append(f'<path d="M66 {y}H690" stroke="#ddd"/>')
        items.append(f'<text x="6" y="{y + 4}" font-size="11">{value:.3g}</text>')
    colors = ("#245c87", "#a64522", "#34764a", "#78478d", "#927126")
    for i, (name, data) in enumerate(nonempty.items()):
        color = colors[i % len(colors)]
        points = [
            (
                72 + 610 * index / max(1, count - 1),
                292 - 240 * (value - low) / (high - low),
            )
            for index, value in enumerate(data)
        ]
        coords = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
        items.append(
            f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="2"/>'
        )
        for x, y in points if len(points) <= 48 else ():
            items.append(f'<circle cx="{x}" cy="{y}" r="3" fill="{color}"/>')
        items.append(
            f'<text x="72" y="{348 + i * 20}" fill="{color}">{html.escape(name)}</text>'
        )
    items.append(
        f'<text x="72" y="317" font-size="12">Observation 1</text>'
        f'<text x="690" y="317" text-anchor="end" font-size="12">{count}</text></svg>'
    )
    path.write_text("\n".join(items))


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
    title = "NDCG@10 by group (" + ", ".join(sorted(reference["metrics"])) + ")"
    svg(output / "quality.svg", quality, title, True)
    events = {
        path.parent.name: [json.loads(line) for line in path.read_text().splitlines()]
        for path in logs
    }
    svg(
        output / "training-loss.svg",
        {
            name: [row["loss"] for row in rows if row["event"] == "step"]
            for name, rows in events.items()
        },
        "Contrastive training loss by optimizer step",
        False,
    )
    svg(
        output / "validation.svg",
        {
            name: [
                row["metrics"]["all"]["ndcg@10"]
                for row in rows
                if row["event"] == "validation"
            ]
            for name, rows in events.items()
        },
        "Validation NDCG@10 by epoch",
        True,
    )
