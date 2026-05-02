"""
Figure 3 — Five converging readings of the wall (across 20 cells).

Reworked layout: five horizontal-bar panels stacked vertically, sharing
a single x-axis of 20 cells at the bottom. Each panel gets full width
and ~1 inch of vertical room — each reading is genuinely readable.

  (i)   Binary AUROC drop      AEMO vs topic-8D
  (ii)  8-class top-1 acc drop AEMO vs topic-8D
  (iii) H(pred) drop, bits     AEMO vs topic-8D
  (iv)  Topic-disc drop        topic-8D vs random-8D  (gate (e))
  (v)   Generation broken-rate AEMO vs topic-8D vs random-8D

Source:
  results/012_alexithymic_transformer/stage3_aemo_probes.json
  results/012_alexithymic_transformer/stage4_topic_probes.json
  results/012_alexithymic_transformer/stage8_judge_haiku_v2.jsonl
Output:
  paper-figures/fig3_converging.pdf
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _style import (  # noqa: E402
    COL_AEMO, COL_HIGHLIGHT, COL_RANDOM, COL_TOPIC, FULL_W, apply_style,
)

REPO_ROOT = HERE.parent
RES = REPO_ROOT / "results"
OUT = HERE / "fig3_converging.pdf"

CELLS = [
    "llama1b_base", "llama1b_it", "llama3b_base", "llama3b_it",
    "gemma2b_base", "gemma2b_it", "qwen3b_base", "qwen3b_it",
    "mistral7b_base", "mistral7b_it", "llama8b_base", "llama8b_it",
    "qwen7b_base", "qwen7b_it", "gemma9b_base", "gemma9b_it",
    "qwen14b_base", "qwen14b_it", "gemma27b_base", "gemma27b_it",
]

# Cells where stage3 gate-a fails strict (Qwen rolling-consensus-fast)
QWEN_PARTIALS = {"qwen3b_base", "qwen3b_it", "qwen7b_base"}

# Hero cell + §7-honesty cells (cells where topic-8D broken-rate exceeds AEMO)
HERO_CELL = "gemma2b_it"
HONESTY_CELLS = {"gemma9b_base", "qwen7b_base", "qwen7b_it"}


def short(cell: str) -> str:
    """llama1b_base -> 'llama1b·b' ; qwen14b_it -> 'qwen14b·i'."""
    base_part, regime = cell.rsplit("_", 1)
    return f"{base_part}·{regime[0]}"


def broken_rates(jsonl_path: Path) -> dict[tuple[str, str], float]:
    """Return (cell, condition_key) → broken_rate where condition_key ∈
    {AEMO, topic_8D, random_8D, random_9D, clean}."""
    bin_cnt: dict[tuple[str, str], Counter] = {}
    with open(jsonl_path) as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            src = r.get("source")
            cond = r.get("condition")
            cell = r.get("cell")
            if cell not in CELLS:
                continue
            if src == "stage3_aemo" and cond in ("AEMO", "random_9D"):
                key = (cell, cond)
            elif src == "stage4_topic" and cond in ("topic_8D", "random_8D"):
                key = (cell, cond)
            else:
                continue
            bin_cnt.setdefault(key, Counter())[r.get("coherence", "?")] += 1
    rates = {}
    for k, cnt in bin_cnt.items():
        n = sum(cnt.values()) or 1
        rates[k] = cnt.get("broken", 0) / n
    return rates


def panel_bars(ax, x: np.ndarray, series: list[tuple[str, np.ndarray, str]],
               title: str, ylabel: str, threshold: float | None = None,
               threshold_label: str = "",
               y_max: float | None = None,
               highlight_qwen: bool = False) -> None:
    """Draw a multi-series grouped bar chart on `ax`. `series` = list of
    (label, values, color) tuples."""
    n_series = len(series)
    bar_w = 0.78 / n_series
    offsets = np.linspace(-(n_series - 1) / 2, (n_series - 1) / 2, n_series) * bar_w
    for (label, vals, color), off in zip(series, offsets):
        ax.bar(x + off, vals, width=bar_w, color=color,
               edgecolor="white", linewidth=0.4, label=label, zorder=3)

    if threshold is not None:
        ax.axhline(threshold, color="#444", linestyle="--",
                   linewidth=0.6, alpha=0.7, zorder=2)
        if threshold_label:
            ax.text(len(x) - 0.4, threshold, f" {threshold_label}",
                    fontsize=6.0, color="#444", style="italic",
                    va="center", ha="left", zorder=4)

    if highlight_qwen:
        for j, c in enumerate(CELLS):
            if c in QWEN_PARTIALS:
                ax.text(j, ax.get_ylim()[1] * 0.92, "*",
                        ha="center", va="center", fontsize=9,
                        color=COL_AEMO, fontweight="bold", zorder=5)

    ax.set_xticks(x)
    ax.set_xticklabels([])
    ax.set_xlim(-0.7, len(x) - 0.3)
    if y_max is not None:
        ax.set_ylim(0, y_max)
    ax.set_ylabel(ylabel, fontsize=7.5)
    ax.tick_params(axis="y", labelsize=6.8, length=2, pad=1)
    ax.set_title(title, loc="left", fontsize=8, fontweight="bold", pad=2)
    ax.grid(axis="y", linestyle=":", linewidth=0.4, color="#bbb", alpha=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def main() -> int:
    apply_style()

    d3 = json.load(open(RES / "stage3_aemo_probes.json"))
    d4 = json.load(open(RES / "stage4_topic_probes.json"))
    rates = broken_rates(RES / "stage8_judge_haiku_v2.jsonl")

    aemo_bin = np.array([d3[c]["syndrome_gates"]["gate_a_binary_drop_at_binary_pb"] for c in CELLS])
    topic_bin = np.array([d4[c]["stage4_verdict"]["gate_a_binary_drop"] for c in CELLS])
    aemo_h = np.array([d3[c]["syndrome_gates"]["gate_c_marginal_entropy_drop_at_cat_pb_bits"] for c in CELLS])
    topic_h = np.array([d4[c]["stage4_verdict"]["gate_d_entropy_drop_bits"] for c in CELLS])
    aemo_top1 = np.array([d3[c]["syndrome_gates"]["gate_b_top1_accuracy_drop_at_cat_pb"] for c in CELLS])
    topic_top1 = np.array([d4[c]["stage4_verdict"]["gate_b_accuracy_drop"] for c in CELLS])
    topic_e = np.array([d4[c]["stage4_verdict"]["gate_e_topic_disc_drop_topic_8D"] for c in CELLS])
    rand_e = np.array([d4[c]["stage4_verdict"]["gate_e_topic_disc_drop_random_8D"] for c in CELLS])
    aemo_broken = np.array([rates.get((c, "AEMO"), 0) for c in CELLS])
    topic_broken = np.array([rates.get((c, "topic_8D"), 0) for c in CELLS])
    rand_broken = np.array([rates.get((c, "random_8D"), 0) for c in CELLS])

    fig = plt.figure(figsize=(FULL_W, 7.4))
    fig.suptitle(
        "Five converging readings of the wall: AEMO produces the alexithymia syndrome on 20 cells; "
        "recipe-matched topic-8D ablation does not",
        fontsize=9, fontweight="bold", y=0.985,
    )

    # Shared legend strip with breathing room from suptitle above.
    leg_y = 0.935
    sw_w, sw_h = 0.013, 0.013
    items = [
        (COL_AEMO,   "AEMO",      0.32),
        (COL_TOPIC,  "topic-8D",  0.43),
        (COL_RANDOM, "random-8D", 0.55),
    ]
    for color, lbl, x_pos in items:
        fig.patches.append(plt.Rectangle((x_pos, leg_y), sw_w, sw_h,
                                          facecolor=color,
                                          transform=fig.transFigure,
                                          edgecolor="none"))
        fig.text(x_pos + sw_w + 0.005, leg_y + sw_h / 2, lbl,
                 fontsize=7.5, color=color, fontweight="bold", va="center")

    # Single-column 5-panel stack with shared x-axis at the bottom.
    # Asterisk explanation moves to the LaTeX caption rather than the figure.
    gs = fig.add_gridspec(5, 1, left=0.07, right=0.985, top=0.91, bottom=0.07,
                          hspace=0.45)

    x = np.arange(20)

    # Panel (i) — Binary AUROC drop
    ax1 = fig.add_subplot(gs[0])
    panel_bars(
        ax1, x,
        [("AEMO drop", aemo_bin, COL_AEMO),
         ("topic-8D drop", topic_bin, COL_TOPIC)],
        title="(i) Binary AUROC drop  ·  AEMO ≥ 0.30 collapse: 17/20 strict + 3 Qwen partials*  ·  topic-8D = 0.000 on 20/20",
        ylabel="AUROC drop",
        threshold=0.30,
        y_max=0.65,
        highlight_qwen=True,
    )

    # Panel (ii) — 8-class top-1 acc drop
    ax2 = fig.add_subplot(gs[1])
    panel_bars(
        ax2, x,
        [("AEMO", aemo_top1, COL_AEMO),
         ("topic-8D", topic_top1, COL_TOPIC)],
        title="(ii) 8-class top-1 accuracy drop  ·  AEMO ≥ 0.40: 20/20  ·  topic-8D ≤ 0.10: 13/20",
        ylabel="top-1 acc drop",
        threshold=0.40,
        y_max=1.0,
    )

    # Panel (iii) — H(pred) drop, bits
    ax3 = fig.add_subplot(gs[2])
    panel_bars(
        ax3, x,
        [("AEMO", aemo_h, COL_AEMO),
         ("topic-8D", topic_h, COL_TOPIC)],
        title="(iii) H(pred) drop, bits  ·  mode-collapse signature  ·  AEMO ≥ 1.0 bits: 20/20  ·  topic-8D < 1.0 bits: 18/20",
        ylabel="H drop, bits",
        threshold=1.0,
        y_max=3.4,
    )

    # Panel (iv) — Gate (e): topic-8D vs random-8D on topic-disc drop
    ax4 = fig.add_subplot(gs[3])
    panel_bars(
        ax4, x,
        [("topic-8D ablation", topic_e, COL_TOPIC),
         ("random-8D control", rand_e, COL_RANDOM)],
        title="(iv) Gate (e): topic-8D drops topic-disc; random-8D does not  ·  the null lesion does real work, just not emotion work",
        ylabel="topic-disc drop",
        threshold=None,
        y_max=0.9,
    )

    # Panel (v) — Generation broken-rate AEMO / topic-8D / random-8D
    ax5 = fig.add_subplot(gs[4])
    panel_bars(
        ax5, x,
        [("AEMO", aemo_broken, COL_AEMO),
         ("topic-8D", topic_broken, COL_TOPIC),
         ("random-8D", rand_broken, COL_RANDOM)],
        title="(v) Generation broken-rate per cell  ·  hero gemma2b_it (purple tint)  ·  §7-honesty cells (grey tint, topic-8D > AEMO)",
        ylabel="broken-rate",
        threshold=None,
        y_max=1.05,
    )
    # Highlight hero cell + §7-honesty cells (background tint only;
    # title text already explains what the tint means).
    for j, c in enumerate(CELLS):
        if c == HERO_CELL:
            ax5.axvspan(j - 0.45, j + 0.45, color=COL_HIGHLIGHT, alpha=0.15, zorder=0)
        elif c in HONESTY_CELLS:
            ax5.axvspan(j - 0.45, j + 0.45, color="#999", alpha=0.18, zorder=0)

    # Cell labels at the bottom only (shared across all panels)
    ax5.set_xticklabels([short(c) for c in CELLS], rotation=70,
                        ha="right", fontsize=6.5)

    fig.savefig(OUT, format="pdf", bbox_inches="tight")
    fig.savefig(OUT.with_suffix(".png"), format="png", dpi=200,
                bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {OUT.name} + {OUT.with_suffix('.png').name}")
    print(f"  (i)   AEMO bin drop:       range {aemo_bin.min():.3f} – {aemo_bin.max():.3f}  "
          f"·  topic-8D bin drop max: {topic_bin.max():.3f}")
    print(f"  (ii)  AEMO top-1 ≥ 0.40:   {(aemo_top1 >= 0.40).sum()}/20  "
          f"·  topic-8D top-1 ≤ 0.10: {(topic_top1 <= 0.10).sum()}/20")
    print(f"  (iii) AEMO H ≥ 1.0 bits:   {(aemo_h >= 1.0).sum()}/20  "
          f"·  topic-8D H < 1.0 bits:  {(topic_h < 1.0).sum()}/20")
    print(f"  (iv)  topic-8D mean topic-disc drop: {topic_e.mean():.3f}  "
          f"·  random-8D: {rand_e.mean():.3f}")
    print(f"  (v)   AEMO broken-rate mean: {aemo_broken.mean():.2f}  "
          f"·  topic-8D: {topic_broken.mean():.2f}  "
          f"·  random-8D: {rand_broken.mean():.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
