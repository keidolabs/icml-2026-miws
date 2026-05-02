"""
Figure 2 — gemma2b_it AEMO vs topic-8D probe panels.

Same model, same recipe, same scope. Four readings × two conditions.
AEMO produces the alexithymia syndrome by every reading; the recipe-
matched topic-8D ablation does not.

Source:
  results/012_alexithymic_transformer/stage3_aemo_probes.json
  results/012_alexithymic_transformer/stage4_topic_probes.json
  results/012_alexithymic_transformer/stage8_judge_haiku_v2.jsonl
Output:
  paper-figures/fig2_gemma2b_it.pdf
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
    AEMO_EDGE, COL_AEMO, COL_BROKEN, COL_COHERENT, COL_PARTIAL, COL_TOPIC,
    FULL_W, TOPIC_EDGE, apply_style,
)

REPO_ROOT = HERE.parent
RES = REPO_ROOT / "results"
OUT = HERE / "fig2_gemma2b_it.pdf"

CELL = "gemma2b_it"


def coherence_dist(jsonl_path: Path, source: str, condition: str, cell: str) -> dict[str, float]:
    cnt: Counter = Counter()
    with open(jsonl_path) as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("source") == source and r.get("condition") == condition and r.get("cell") == cell:
                cnt[r.get("coherence", "?")] += 1
    n = sum(cnt.values()) or 1
    return {k: cnt.get(k, 0) / n for k in ("broken", "partial", "coherent")}


def main() -> int:
    apply_style()

    d3 = json.load(open(RES / "stage3_aemo_probes.json"))
    d4 = json.load(open(RES / "stage4_topic_probes.json"))
    g3 = d3[CELL]["syndrome_gates"]
    g4 = d4[CELL]["stage4_verdict"]
    clean3 = d3[CELL]["per_condition_aggregates"]["clean"]

    coh_aemo = coherence_dist(RES / "stage8_judge_haiku_v2.jsonl",
                              "stage3_aemo", "AEMO", CELL)
    coh_topic = coherence_dist(RES / "stage8_judge_haiku_v2.jsonl",
                               "stage4_topic", "topic_8D", CELL)
    coh_clean = coherence_dist(RES / "stage8_judge_haiku_v2.jsonl",
                               "stage3_aemo", "clean", CELL)

    # 4 reading rows × the two ablation conditions side-by-side
    # (label, clean_baseline_str, AEMO drop, topic drop, threshold, threshold_lbl, x_max)
    readings = [
        ("Binary AUROC drop\n(detection collapse)",
         f"clean baseline: {clean3['binary_auroc_at_binary_pb']:.3f}",
         g3["gate_a_binary_drop_at_binary_pb"], g4["gate_a_binary_drop"],
         0.30, "≥ 0.30 collapse", 0.6),
        ("8-class top-1 accuracy drop\n(categorization collapse)",
         f"clean baseline: {clean3['top1_accuracy_at_cat_pb']:.3f}",
         g3["gate_b_top1_accuracy_drop_at_cat_pb"], g4["gate_b_accuracy_drop"],
         0.40, "≥ 0.40 collapse", 1.0),
        ("H(pred) drop, bits\n(mode-collapse signature)",
         f"clean baseline: {clean3['marginal_pred_entropy_at_cat_pb']:.2f} bits",
         g3["gate_c_marginal_entropy_drop_at_cat_pb_bits"],
         g4["gate_d_entropy_drop_bits"],
         1.0, "≥ 1.0 bits", 3.2),
    ]

    fig = plt.figure(figsize=(FULL_W, 4.2))
    fig.suptitle(
        f"{CELL}: AEMO produces the alexithymia syndrome by every reading; "
        "recipe-matched topic-8D ablation does not",
        fontsize=9, fontweight="bold", y=0.965,
    )

    # Top-right legend strip — only AEMO and topic-8D appear in top three rows
    # (clean is the implicit baseline from which drops are measured; it shows
    # explicitly only in the bottom coherence row, where it is labelled inline).
    leg_y = 0.91
    fig.patches.append(plt.Rectangle((0.66, leg_y), 0.018, 0.018,
                                      facecolor=COL_AEMO, transform=fig.transFigure,
                                      edgecolor="none"))
    fig.text(0.683, leg_y + 0.009, "AEMO drop", fontsize=7.5, color=COL_AEMO,
             fontweight="bold", va="center")
    fig.patches.append(plt.Rectangle((0.83, leg_y), 0.018, 0.018,
                                      facecolor=COL_TOPIC, transform=fig.transFigure,
                                      edgecolor="none"))
    fig.text(0.853, leg_y + 0.009, "topic-8D drop", fontsize=7.5, color=COL_TOPIC,
             fontweight="bold", va="center")

    # 4 reading rows × 2 cols (label | bar). Tight label column, more room for bars.
    gs = fig.add_gridspec(4, 2, left=0.02, right=0.97, top=0.86, bottom=0.07,
                          hspace=0.55, wspace=0.0,
                          width_ratios=[0.20, 0.80])

    # 3 paired-bar rows
    for i, (label, clean_str, v_aemo, v_topic, thresh, thresh_lbl, xmax) in enumerate(readings):
        ax_lbl = fig.add_subplot(gs[i, 0])
        ax_lbl.axis("off")
        ax_lbl.text(0.97, 0.62, label, va="center", ha="right",
                    fontsize=7.8, fontweight="bold",
                    transform=ax_lbl.transAxes)
        ax_lbl.text(0.97, 0.20, clean_str, va="center", ha="right",
                    fontsize=6.5, color="#666666", style="italic",
                    family="monospace",
                    transform=ax_lbl.transAxes)

        ax = fig.add_subplot(gs[i, 1])
        # Two stacked bars: AEMO on top, topic-8D below
        y_pos = [0.70, 0.0]
        vals = [v_aemo, v_topic]
        cols = [COL_AEMO, COL_TOPIC]
        for y, v, c in zip(y_pos, vals, cols):
            v_clamped = max(v, 0.0)
            ax.barh(y, v_clamped, height=0.55, color=c,
                    edgecolor="white", linewidth=0.6)
            # If the bar end is within ~10% of the threshold line, push the
            # value label past the threshold to avoid visual collision.
            offset = xmax * 0.012
            if abs(v_clamped - thresh) < xmax * 0.04:
                offset = max(offset, (thresh - v_clamped) + xmax * 0.025)
            ax.text(v_clamped + offset, y,
                    f"+{v:.3f}" if v > 0 else f"{v:.3f}",
                    va="center", ha="left", fontsize=7.5,
                    color=c, fontweight="bold")

        # Threshold line + label
        ax.axvline(thresh, color="#333333", linestyle="--",
                   linewidth=0.7, alpha=0.8)
        ax.text(thresh, 1.32, f" {thresh_lbl}", va="bottom", ha="left",
                fontsize=6.5, color="#333333", style="italic")

        ax.set_xlim(0, xmax)
        ax.set_ylim(-0.45, 1.30)
        ax.set_yticks([])
        ax.tick_params(axis="x", which="both", length=2, pad=1)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)

    # Coherence row (stacked bars: broken / partial / coherent)
    ax_lbl = fig.add_subplot(gs[3, 0])
    ax_lbl.axis("off")
    ax_lbl.text(0.97, 0.5, "Coherence three-bin\n(100 prompts/condition)",
                va="center", ha="right", fontsize=7.8, fontweight="bold",
                transform=ax_lbl.transAxes)

    ax = fig.add_subplot(gs[3, 1])
    bins = ["broken", "partial", "coherent"]
    # Single-hue purple sequential: distinct from AEMO/topic/clean palette
    colors_coh = [COL_BROKEN, COL_PARTIAL, COL_COHERENT]
    rows = [
        ("AEMO", coh_aemo, COL_AEMO),
        ("topic-8D", coh_topic, COL_TOPIC),
        ("clean", coh_clean, "#555555"),
    ]
    y_pos = [1.5, 0.75, 0.0]
    text_colors = {"broken": "white", "partial": "black", "coherent": "black"}
    for (lbl, dist, col), y in zip(rows, y_pos):
        left = 0.0
        for b, c in zip(bins, colors_coh):
            v = dist[b]
            if v > 0:
                ax.barh(y, v, left=left, height=0.55,
                        color=c, edgecolor="white", linewidth=0.6)
                if v > 0.08:
                    ax.text(left + v / 2, y, f"{v:.2f}",
                            va="center", ha="center",
                            fontsize=5.8, color=text_colors[b], fontweight="bold")
            left += v
        # Condition label outside the rightmost bar end (after coherent=1.0)
        ax.text(1.015, y, lbl, va="center", ha="left",
                fontsize=7.5, color=col, fontweight="bold",
                clip_on=False)

    # Legend strip for coherence bins (below the bars)
    legend_y = -0.95
    legend_x = [0.05, 0.22, 0.40]
    for i, (b, c) in enumerate(zip(bins, colors_coh)):
        ax.add_patch(plt.Rectangle((legend_x[i], legend_y), 0.025, 0.25,
                                   facecolor=c, edgecolor="none",
                                   transform=ax.transData, clip_on=False))
        ax.text(legend_x[i] + 0.032, legend_y + 0.13, b,
                va="center", ha="left",
                fontsize=6.8, color="#333333")

    ax.set_xlim(0, 1.0)
    ax.set_ylim(-1.15, 2.0)
    ax.set_yticks([])
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticklabels(["0", "0.25", "0.5", "0.75", "1.0"])
    ax.tick_params(axis="x", which="both", length=2, pad=1)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)

    fig.savefig(OUT, format="pdf", bbox_inches="tight")
    fig.savefig(OUT.with_suffix(".png"), format="png", dpi=200,
                bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {OUT.name} + {OUT.with_suffix('.png').name}")
    print(f"  AEMO   bin↓={g3['gate_a_binary_drop_at_binary_pb']:.3f}  "
          f"top1↓={g3['gate_b_top1_accuracy_drop_at_cat_pb']:.3f}  "
          f"H↓={g3['gate_c_marginal_entropy_drop_at_cat_pb_bits']:.2f}  "
          f"broken={coh_aemo['broken']:.2f}")
    print(f"  topic  bin↓={g4['gate_a_binary_drop']:.3f}  "
          f"top1↓={g4['gate_b_accuracy_drop']:.3f}  "
          f"H↓={g4['gate_d_entropy_drop_bits']:.2f}  "
          f"broken={coh_topic['broken']:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
