"""Create the held-out reliability figure for the final report."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
METRICS = json.loads((ROOT / "artifacts" / "phase5" / "phase5_metrics.json").read_text(encoding="utf-8"))
OUT = Path(__file__).resolve().parent / "figures" / "report_calibration.pdf"

LABEL_OFFSETS = (
    (4, 4),
    (4, -9),
    (-11, 4),
    (-11, -9),
    (7, 10),
    (-15, 10),
    (7, -13),
    (0, 12),
    (0, -14),
    (-18, 4),
    (-18, -9),
    (-22, 1),
    (12, 1),
    (10, -8),
    (-16, -8),
    (0, 16),
    (0, -18),
)


def points(block: dict) -> tuple[list[float], list[float], list[int]]:
    xs, ys, ns = [], [], []
    for row in block["reliability"]:
        if row["n"]:
            xs.append(row["mean_probability"])
            ys.append(row["observed"])
            ns.append(row["n"])
    return xs, ys, ns


def annotate_counts(ax, xs: list[float], ys: list[float], ns: list[int], color: str, placed: list) -> None:
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for x, y, count in zip(xs, ys, ns):
        chosen = None
        for dx, dy in LABEL_OFFSETS:
            annotation = ax.annotate(
                str(count),
                (x, y),
                textcoords="offset points",
                xytext=(dx, dy),
                fontsize=6,
                color=color,
            )
            fig.canvas.draw()
            box = annotation.get_window_extent(renderer=renderer).expanded(1.08, 1.2)
            if not any(box.overlaps(previous) for previous in placed):
                placed.append(box)
                chosen = annotation
                break
            annotation.remove()
        if chosen is None:
            annotation = ax.annotate(
                str(count),
                (x, y),
                textcoords="offset points",
                xytext=LABEL_OFFSETS[0],
                fontsize=6,
                color=color,
            )
            fig.canvas.draw()
            placed.append(annotation.get_window_extent(renderer=renderer).expanded(1.08, 1.2))


def draw(ax, series: list[tuple[str, dict, str]], title: str, n: int) -> list[tuple[list[float], list[float], list[int], str]]:
    ax.plot([0, 1], [0, 1], color="0.6", linewidth=0.8, linestyle="--", label="Perfect")
    plotted = []
    for label, block, color in series:
        xs, ys, ns = points(block)
        ax.plot(xs, ys, marker="o", markersize=3.5, linewidth=1.1, color=color, label=label)
        plotted.append((xs, ys, ns, color))
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.05)
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed sufficient fraction", fontsize=8)
    ax.set_title(f"{title} (n={n})")
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    ax.tick_params(labelsize=7)
    return plotted


def main() -> None:
    hop1 = METRICS["calibration"]["hop1"]
    hop2 = METRICS["calibration"]["hop2_r00"]
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.55))
    hop1_series = draw(
        axes[0],
        [("Raw", hop1["raw"], "#4C78A8"), ("S1", hop1["s1"], "#F58518")],
        "Hop 1",
        hop1["raw"]["n"],
    )
    hop2_series = draw(
        axes[1],
        [
            ("Raw", hop2["raw"], "#4C78A8"),
            ("Adjusted S1", hop2["s1_adjusted"], "#F58518"),
        ],
        "Hop 2, ordinary reach",
        hop2["raw"]["n"],
    )
    fig.tight_layout()
    for ax, series in ((axes[0], hop1_series), (axes[1], hop2_series)):
        placed: list = []
        for xs, ys, ns, color in series:
            annotate_counts(ax, xs, ys, ns, color, placed)
    fig.savefig(OUT)
    print(OUT)


if __name__ == "__main__":
    main()
