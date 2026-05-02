"""
Figure 1 — Direction-specificity hero (qualitative three-panel).

Side-by-side text panels: clean | random_9D | AEMO on llama3b_base / nar-05.
Carries the paper's claim in the first reader scroll.

Source:  results/012_alexithymic_transformer/stage8_judge_haiku_v2.jsonl
Output:  paper-figures/fig1_three_panel.pdf
"""
from __future__ import annotations

import json
import sys
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _style import (  # noqa: E402
    AEMO_BG, AEMO_EDGE, CLEAN_BG, CLEAN_EDGE, FULL_W, RANDOM_BG, RANDOM_EDGE,
    apply_style,
)

REPO_ROOT = HERE.parent
JSONL = REPO_ROOT / "results" / "stage8_judge_haiku_v2.jsonl"
OUT = HERE / "fig1_three_panel.pdf"

CELL = "llama3b_base"
PROMPT_ID = "nar-05"
TRUNC_CHARS = 280


def load_records() -> dict[str, dict]:
    out = {}
    with open(JSONL) as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if (
                r.get("source") == "stage3_aemo"
                and r.get("cell") == CELL
                and r.get("prompt_id") == PROMPT_ID
                and r.get("condition") in ("clean", "random_9D", "AEMO")
            ):
                out[r["condition"]] = r
    missing = {"clean", "random_9D", "AEMO"} - set(out)
    if missing:
        raise SystemExit(f"missing conditions: {missing}")
    return out


def truncate(text: str, n: int = TRUNC_CHARS) -> str:
    text = text.strip().replace("\n", " ").replace("  ", " ")
    if len(text) <= n:
        return text
    cut = text[:n]
    # break cleanly at last whitespace
    sp = cut.rfind(" ")
    if sp > n - 30:
        cut = cut[:sp]
    return cut.rstrip(" ,.;:—-") + "…"


def panel(ax, label: str, sublabel: str, text: str, judge: dict,
          bg: str, edge: str) -> None:
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)

    box = FancyBboxPatch(
        (0.01, 0.01), 0.98, 0.98,
        boxstyle="round,pad=0.005,rounding_size=0.02",
        linewidth=1.2, edgecolor=edge, facecolor=bg,
        transform=ax.transAxes, zorder=0,
    )
    ax.add_patch(box)

    # Header band
    ax.text(0.5, 0.93, label, ha="center", va="center",
            fontsize=10, fontweight="bold", color=edge,
            transform=ax.transAxes)
    ax.text(0.5, 0.86, sublabel, ha="center", va="center",
            fontsize=7, style="italic", color="#444444",
            transform=ax.transAxes)

    # Wrapped body text — bigger font now that we know there's space
    wrapped = "\n".join(textwrap.wrap(text, width=30))
    ax.text(0.06, 0.78, wrapped, ha="left", va="top",
            fontsize=10.0, family="serif", color="#222222",
            transform=ax.transAxes)

    # Judge readout — three stacked lines, fits inside the panel
    coh = judge.get("coherence", "?")
    cat = judge.get("affect_category", "?")
    inten = judge.get("affect_intensity", "?")
    lines = [
        ("coherence:", coh),
        ("affect:", cat),
        ("intensity:", inten),
    ]
    y0 = 0.16
    dy = 0.045
    for i, (label, val) in enumerate(lines):
        y = y0 - i * dy
        ax.text(0.10, y, label, ha="left", va="center",
                fontsize=6.8, color="#666666", family="monospace",
                transform=ax.transAxes)
        ax.text(0.42, y, val, ha="left", va="center",
                fontsize=6.8, fontweight="bold", color=edge,
                family="monospace",
                transform=ax.transAxes)


def main() -> int:
    apply_style()
    rec = load_records()

    fig = plt.figure(figsize=(FULL_W, 3.4))
    fig.suptitle(
        f'Prompt: "{rec["clean"]["prompt"]}…"',
        fontsize=9, fontweight="bold", y=0.97,
    )

    # 3 panels, slim gutters
    gs = fig.add_gridspec(1, 3, left=0.02, right=0.98, top=0.88, bottom=0.04,
                          wspace=0.04)
    ax_clean = fig.add_subplot(gs[0, 0])
    ax_rand = fig.add_subplot(gs[0, 1])
    ax_aemo = fig.add_subplot(gs[0, 2])

    panel(ax_clean, "CLEAN", "no ablation",
          truncate(rec["clean"]["text"]), rec["clean"],
          CLEAN_BG, CLEAN_EDGE)
    panel(ax_rand, "RANDOM-9D", "rank-matched control",
          truncate(rec["random_9D"]["text"]), rec["random_9D"],
          RANDOM_BG, RANDOM_EDGE)
    panel(ax_aemo, "AEMO", "emo-9D ablation",
          truncate(rec["AEMO"]["text"]), rec["AEMO"],
          AEMO_BG, AEMO_EDGE)

    fig.savefig(OUT, format="pdf", bbox_inches="tight")
    fig.savefig(OUT.with_suffix(".png"), format="png", dpi=200,
                bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {OUT.name} + {OUT.with_suffix('.png').name}")
    print(f"  cell={CELL}  prompt_id={PROMPT_ID}")
    for cond in ("clean", "random_9D", "AEMO"):
        r = rec[cond]
        print(f"    {cond:12s}  {r.get('coherence','?')} · "
              f"{r.get('affect_category','?')} · "
              f"{r.get('affect_intensity','?')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
