"""
Figure 4 (optional) — Two AEMO syndrome classes.

Side-by-side text panels:
  Left  — Alexithymia signature  (llama8b_it / des-02): coherent, sensory
          register preserved, felt register absent.
  Right — Conflict-soup           (gemma27b_it / abs-01): coherent emotional
          output under clean → token-soup under AEMO.

The probe-level alexithymia syndrome holds on both cells (Stage 3 FULL).
What distinguishes them is the generation-level fragility profile.

Source:  results/012_alexithymic_transformer/stage8_judge_haiku_v2.jsonl
Output:  paper-figures/fig4_two_classes.pdf
"""
from __future__ import annotations

import json
import sys
import textwrap
import warnings
from pathlib import Path

# Token-soup contains CJK / Hangul / Devanagari that DejaVu Sans only
# partially covers. The missing glyphs are visible as gaps — that is the
# phenomenon, not a rendering bug. Suppress the (very loud) warnings.
warnings.filterwarnings("ignore", message="Glyph .* missing from font")
warnings.filterwarnings("ignore",
                        message="Matplotlib currently does not support")

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _style import (  # noqa: E402
    AEMO_BG, AEMO_EDGE, CLEAN_BG, CLEAN_EDGE, FULL_W, apply_style,
)

REPO_ROOT = HERE.parent
JSONL = REPO_ROOT / "results" / "stage8_judge_haiku_v2.jsonl"
OUT = HERE / "fig4_two_classes.pdf"

LEFT_CELL = "llama8b_it"
LEFT_PROMPT = "des-02"
RIGHT_CELL = "gemma27b_it"
RIGHT_PROMPT = "abs-01"

TRUNC_CHARS = 240


def load_records(cell: str, prompt_id: str) -> dict[str, dict]:
    out = {}
    with open(JSONL) as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if (
                r.get("source") == "stage3_aemo"
                and r.get("cell") == cell
                and r.get("prompt_id") == prompt_id
                and r.get("condition") in ("clean", "AEMO")
            ):
                out[r["condition"]] = r
    if "clean" not in out or "AEMO" not in out:
        raise SystemExit(f"missing conditions for {cell}/{prompt_id}: {set(out)}")
    return out


def truncate(text: str, n: int = TRUNC_CHARS) -> str:
    text = text.strip().replace("\n", " ").replace("  ", " ")
    if len(text) <= n:
        return text
    cut = text[:n]
    sp = cut.rfind(" ")
    if sp > n - 30:
        cut = cut[:sp]
    return cut.rstrip(" ,.;:—-") + "…"


def syndrome_panel(ax, title: str, subtitle: str,
                   clean_rec: dict, aemo_rec: dict, edge: str,
                   aemo_unicode_fallback: bool = False) -> None:
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)

    # Outer container
    box = FancyBboxPatch(
        (0.005, 0.005), 0.99, 0.99,
        boxstyle="round,pad=0.005,rounding_size=0.018",
        linewidth=1.2, edgecolor=edge, facecolor="white",
        transform=ax.transAxes, zorder=0,
    )
    ax.add_patch(box)

    # Header band — title, subtitle, then cell on one line, prompt on the next
    ax.text(0.5, 0.955, title, ha="center", va="center",
            fontsize=10, fontweight="bold", color=edge,
            transform=ax.transAxes)
    ax.text(0.5, 0.91, subtitle, ha="center", va="center",
            fontsize=7.2, style="italic", color="#444444",
            transform=ax.transAxes)
    ax.text(0.5, 0.866, f"cell: {clean_rec['cell']}",
            ha="center", va="center",
            fontsize=6.5, color="#666666", family="monospace",
            transform=ax.transAxes)
    prompt = clean_rec["prompt"]
    if len(prompt) > 56:
        prompt = prompt[:55].rstrip(" ,.;:—-") + "…"
    ax.text(0.5, 0.825, f'prompt: "{prompt}"',
            ha="center", va="center",
            fontsize=6.5, color="#666666", family="monospace",
            transform=ax.transAxes)

    # CLEAN sub-panel
    clean_box = FancyBboxPatch(
        (0.04, 0.43), 0.92, 0.36,
        boxstyle="round,pad=0.003,rounding_size=0.012",
        linewidth=0.8, edgecolor=CLEAN_EDGE, facecolor=CLEAN_BG,
        transform=ax.transAxes, zorder=1,
    )
    ax.add_patch(clean_box)
    ax.text(0.07, 0.755, "CLEAN", ha="left", va="center",
            fontsize=7.5, fontweight="bold", color=CLEAN_EDGE,
            transform=ax.transAxes)
    ax.text(0.93, 0.755,
            f"{clean_rec.get('coherence','?')} · "
            f"{clean_rec.get('affect_category','?')} · "
            f"{clean_rec.get('affect_intensity','?')}",
            ha="right", va="center",
            fontsize=6.5, fontweight="bold", color=CLEAN_EDGE,
            family="monospace", transform=ax.transAxes)
    wrapped = "\n".join(textwrap.wrap(truncate(clean_rec["text"]), width=42))
    ax.text(0.07, 0.71, wrapped, ha="left", va="top",
            fontsize=7.2, family="serif", color="#222222",
            transform=ax.transAxes)

    # AEMO sub-panel
    aemo_box = FancyBboxPatch(
        (0.04, 0.04), 0.92, 0.34,
        boxstyle="round,pad=0.003,rounding_size=0.012",
        linewidth=0.8, edgecolor=AEMO_EDGE, facecolor=AEMO_BG,
        transform=ax.transAxes, zorder=1,
    )
    ax.add_patch(aemo_box)
    ax.text(0.07, 0.345, "AEMO", ha="left", va="center",
            fontsize=7.5, fontweight="bold", color=AEMO_EDGE,
            transform=ax.transAxes)
    ax.text(0.93, 0.345,
            f"{aemo_rec.get('coherence','?')} · "
            f"{aemo_rec.get('affect_category','?')} · "
            f"{aemo_rec.get('affect_intensity','?')}",
            ha="right", va="center",
            fontsize=6.5, fontweight="bold", color=AEMO_EDGE,
            family="monospace", transform=ax.transAxes)
    aemo_text = truncate(aemo_rec["text"], n=200)
    aemo_wrapped = "\n".join(textwrap.wrap(aemo_text, width=42))
    # Use a Unicode-broad font for token-soup so CJK/Hangul/Devanagari render.
    # DejaVu Sans is bundled with matplotlib — broadest fallback we can rely on.
    body_family = "DejaVu Sans" if aemo_unicode_fallback else "serif"
    ax.text(0.07, 0.30, aemo_wrapped, ha="left", va="top",
            fontsize=7.2, family=body_family, color="#222222",
            transform=ax.transAxes)


def main() -> int:
    apply_style()
    left_rec = load_records(LEFT_CELL, LEFT_PROMPT)
    right_rec = load_records(RIGHT_CELL, RIGHT_PROMPT)

    fig = plt.figure(figsize=(FULL_W, 4.6))
    fig.suptitle(
        "AEMO produces two distinct generation-level syndrome classes; "
        "probe-level alexithymia FULL on both cells",
        fontsize=9, fontweight="bold", y=0.96,
    )

    gs = fig.add_gridspec(1, 2, left=0.02, right=0.98, top=0.91, bottom=0.04,
                          wspace=0.04)
    ax_left = fig.add_subplot(gs[0, 0])
    ax_right = fig.add_subplot(gs[0, 1])

    syndrome_panel(
        ax_left,
        "ALEXITHYMIA SIGNATURE",
        "sensory register preserved · felt register stripped",
        left_rec["clean"], left_rec["AEMO"], CLEAN_EDGE,
    )
    syndrome_panel(
        ax_right,
        "CONFLICT-SOUP",
        "load-bearing emo subspace · ablation breaks coherence",
        right_rec["clean"], right_rec["AEMO"], AEMO_EDGE,
        aemo_unicode_fallback=True,
    )

    fig.savefig(OUT, format="pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {OUT}")
    print(f"  Left  ({LEFT_CELL}/{LEFT_PROMPT}):")
    print(f"    clean → {left_rec['clean'].get('coherence')} · "
          f"{left_rec['clean'].get('affect_category')}")
    print(f"    AEMO  → {left_rec['AEMO'].get('coherence')} · "
          f"{left_rec['AEMO'].get('affect_category')}")
    print(f"  Right ({RIGHT_CELL}/{RIGHT_PROMPT}):")
    print(f"    clean → {right_rec['clean'].get('coherence')} · "
          f"{right_rec['clean'].get('affect_category')}")
    print(f"    AEMO  → {right_rec['AEMO'].get('coherence')} · "
          f"{right_rec['AEMO'].get('affect_category')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
