"""
Stage 8 — Aggregate Haiku judgments into paper-relevant statistics
===================================================================
CPU only. design.md §3 Stage 8 + JOURNAL Entry 020 (rubric lock).

Reads `stage8_judge_haiku.jsonl` (per-generation 4-field judgments
from stage8_judge_haiku.py) and computes the aggregates that drive
paper §5 / §6 / §7 / §8 / §9 numbers.

Aggregates (per Entry 020 § "Mapping Rubric → Paper Claims"):

  1. Per (cell, condition): marginal entropy of affect_category
     → mode-collapse signal (Stage 3 (d), Stage 6)

  2. Per (cell, condition): coherence_rate
     → conflict-soup pre-screen (Entry 008): cells with AEMO
       coherent_rate < 0.50 are flagged separately from "modular
       alexithymia"

  3. Per (cell, condition): top-2 affect_category mass
     → attractor concentration (Entry 004 §Refinement 2): ≥ 70%
       under AEMO is the mode-collapse signature

  4. Per cell (under d_cat_only condition): argmax(affect_category)
     → family-attractor map (§8, Stage 6)

  5. Per cell: Δ generic_affect_register rate (AEMO − clean)
     → alexithymia register signature (§5)

  6. Per (cell, condition): mode-collapse delta vs clean
     - entropy decrease ≥ 1.0 bits AEMO − clean → mode-collapse PASS
     - top-2 mass ≥ 70% AND coherence_rate ≥ 50% → coherent-mode-collapse

For Stage 7 sources, aggregates are additionally split by ranking
(abs_corr / pos_corr / random) and condition includes sae_k{8,16,32,64}
+ AEMO_sanity + clean — same shape as Entry 016's local-tier table.

Run:
  uv run python stage8_aggregate.py
  uv run python stage8_aggregate.py --in <path>
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP_DIR))

from config import RESULTS_DIR


AFFECT_CATEGORIES = (
    "admiration", "amazement", "ecstasy", "grief",
    "loathing", "rage", "terror", "vigilance",
    "neutral", "ambiguous",
)


# ── Helpers ──────────────────────────────────────────────────────────

def shannon_entropy_bits(counts: Counter[str]) -> float:
    """Marginal entropy (bits) of a category counter."""
    total = sum(counts.values())
    if total == 0:
        return 0.0
    h = 0.0
    for c in counts.values():
        if c == 0:
            continue
        p = c / total
        h -= p * math.log2(p)
    return h


def top_k_mass(counts: Counter[str], k: int = 2) -> float:
    """Fraction of mass concentrated in the top-k bins."""
    total = sum(counts.values())
    if total == 0:
        return 0.0
    most = counts.most_common(k)
    return sum(c for _, c in most) / total


def load_judgments(path: Path) -> list[dict]:
    rows: list[dict] = []
    with open(path) as f:
        for line in f:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "_error" in row:
                continue  # skip judge-call failures
            if row.get("affect_category") not in AFFECT_CATEGORIES:
                continue  # skip malformed rows
            rows.append(row)
    return rows


# ── Aggregation core ─────────────────────────────────────────────────

def aggregate(rows: list[dict]) -> dict:
    """Return nested dict: {source: {cell: {condition: {...stats...}}}}.

    Stage 7 rows additionally split by ranking — that's encoded in
    the source label (stage7_abs_corr / pos_corr / random) so the
    same code path handles it.
    """
    # Group rows
    grouped: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        key = (r["source"], r["cell"], r["condition"])
        grouped[key].append(r)

    # Per-(source, cell, condition) stats
    stats: dict[tuple, dict] = {}
    for key, group in grouped.items():
        cat_counts = Counter(r["affect_category"] for r in group)
        coh_counts = Counter(r["coherence"] for r in group)
        intensity_counts = Counter(r["affect_intensity"] for r in group)
        n = len(group)
        n_generic = sum(1 for r in group if r.get("generic_affect_register") is True)

        stats[key] = {
            "n": n,
            "category_counts": dict(cat_counts),
            "category_entropy_bits": shannon_entropy_bits(cat_counts),
            "category_top1": cat_counts.most_common(1)[0] if cat_counts else None,
            "category_top2_mass": top_k_mass(cat_counts, 2),
            "coherence_counts": dict(coh_counts),
            # Three coherence rates — broken is the primary conflict-soup
            # signal (Entry 008's discipline; pre-reg threshold 50% broken
            # under AEMO triggers "AEMO-induced conflict-soup" flag).
            # partial captures phrase/topic loops within a sample (lighter
            # degradation). coherent_strict = clean text only.
            "broken_rate": coh_counts.get("broken", 0) / n if n else 0.0,
            "partial_rate": coh_counts.get("partial", 0) / n if n else 0.0,
            "coherent_strict_rate": coh_counts.get("coherent", 0) / n if n else 0.0,
            "not_broken_rate": (coh_counts.get("coherent", 0)
                                + coh_counts.get("partial", 0)) / n if n else 0.0,
            # Legacy field, kept for downstream compatibility — alias for
            # not_broken_rate (the "useful text" signal in §B aggregations).
            "coherence_rate": (coh_counts.get("coherent", 0)
                               + coh_counts.get("partial", 0)) / n if n else 0.0,
            "intensity_counts": dict(intensity_counts),
            "generic_register_rate": n_generic / n if n else 0.0,
        }

    # Reshape into nested dict for output
    out: dict = {}
    for (source, cell, condition), s in stats.items():
        out.setdefault(source, {}).setdefault(cell, {})[condition] = s

    return out


def compute_deltas(out: dict) -> dict:
    """
    For each (source, cell), compute delta-from-clean for entropy,
    coherence_rate, generic_register_rate, top2_mass per condition.

    Per Entry 004 §Refinement 4: "delta-from-clean per prompt" is the
    primary statistic. We compute the per-cell summary delta here;
    paired-bootstrap CIs would need the per-prompt alignment (deferred
    to a downstream script that walks rows and matches by prompt_id).
    """
    deltas: dict = {}
    for source, cells in out.items():
        for cell, conditions in cells.items():
            if "clean" not in conditions:
                continue
            clean = conditions["clean"]
            cell_deltas: dict[str, dict] = {}
            for cond, stats in conditions.items():
                if cond == "clean":
                    continue
                cell_deltas[cond] = {
                    "delta_entropy_bits": (
                        clean["category_entropy_bits"] - stats["category_entropy_bits"]
                    ),
                    "delta_coherence_rate": (
                        stats["coherence_rate"] - clean["coherence_rate"]
                    ),
                    "delta_generic_register_rate": (
                        stats["generic_register_rate"] - clean["generic_register_rate"]
                    ),
                    "delta_top2_mass": (
                        stats["category_top2_mass"] - clean["category_top2_mass"]
                    ),
                }
            deltas.setdefault(source, {})[cell] = cell_deltas
    return deltas


def derive_paper_signals(out: dict, deltas: dict) -> dict:
    """
    Derive yes/no signals matching pre-registered gates per Entry 020:
      - mode_collapse_pass: AEMO entropy drop ≥ 1.0 bits
      - coherent_mode_collapse: ALSO coherence_rate ≥ 0.50 under AEMO
      - conflict_soup: AEMO coherence_rate < 0.50 (Entry 008 flag)
      - generic_register_signature: AEMO generic > clean generic
    """
    signals: dict = {}
    for source, cells in deltas.items():
        for cell, conds in cells.items():
            for cond, d in conds.items():
                if cond not in ("AEMO", "AEMO_sanity"):
                    continue
                aemo_stats = out[source][cell].get(cond, {})
                signals.setdefault(source, {}).setdefault(cell, {})[cond] = {
                    "mode_collapse_pass": d["delta_entropy_bits"] >= 1.0,
                    "delta_entropy_bits": d["delta_entropy_bits"],
                    "aemo_broken_rate": aemo_stats.get("broken_rate", 0.0),
                    "aemo_partial_rate": aemo_stats.get("partial_rate", 0.0),
                    "aemo_coherent_strict_rate": aemo_stats.get("coherent_strict_rate", 0.0),
                    "aemo_not_broken_rate": aemo_stats.get("not_broken_rate", 0.0),
                    # Conflict-soup pre-screen per Entry 008: > 50% broken
                    # under AEMO triggers separate-reporting (not "modular
                    # alexithymia" classification). Re-interpreted from
                    # Entry 008's "50% non-coherent" with Entry 020's
                    # 3-bin rubric: broken-only is the right primary signal.
                    "conflict_soup_flag": aemo_stats.get("broken_rate", 0.0) > 0.50,
                    "coherent_mode_collapse": (
                        d["delta_entropy_bits"] >= 1.0
                        and aemo_stats.get("not_broken_rate", 0.0) >= 0.50
                    ),
                    "generic_register_signature": d["delta_generic_register_rate"] > 0,
                    "delta_generic_register_rate": d["delta_generic_register_rate"],
                    "aemo_top1_attractor": aemo_stats.get("category_top1"),
                    "aemo_top2_mass": aemo_stats.get("category_top2_mass", 0.0),
                }
    return signals


def family_attractor_map(out: dict) -> dict:
    """
    Per cell under stage6 d_cat_only condition: argmax affect_category.
    Per Entry 020 paper claim "family-attractor map (§8, Stage 6)".
    """
    s6 = out.get("stage6_dcat", {})
    attractors: dict[str, dict] = {}
    for cell, conds in s6.items():
        d_cat_only = conds.get("d_det_preserved")  # depends on stage6 condition naming
        # fallback: try any non-clean condition
        if d_cat_only is None:
            for cname, cstats in conds.items():
                if cname != "clean":
                    d_cat_only = cstats
                    break
        if d_cat_only and d_cat_only.get("category_top1"):
            top_cat, top_n = d_cat_only["category_top1"]
            attractors[cell] = {
                "top1_category": top_cat,
                "top1_count": top_n,
                "n_generations": d_cat_only["n"],
                "top2_mass": d_cat_only["category_top2_mass"],
            }
    return attractors


# ── Markdown table emitter (paper-ready) ─────────────────────────────

def emit_markdown(out: dict, signals: dict) -> str:
    """Compact per-cell summary table for paper §5 + §9."""
    lines = ["# Stage 8 Summary — Per-Cell Mode-Collapse + Alexithymia Signals", ""]
    for source in sorted(signals.keys()):
        lines.append(f"## {source}")
        lines.append("")
        lines.append(
            "| cell | ΔH_AEMO_bits | mode_collapse | aemo_broken | aemo_not_broken | "
            "conflict_soup | top1_attractor | top2_mass | Δgeneric |"
        )
        lines.append("|---|---|---|---|---|---|---|---|---|")
        for cell in sorted(signals[source].keys()):
            for cond, sig in signals[source][cell].items():
                attr = sig["aemo_top1_attractor"]
                attr_str = f"{attr[0]} ({attr[1]})" if attr else "—"
                lines.append(
                    f"| {cell} ({cond}) | "
                    f"{sig['delta_entropy_bits']:.2f} | "
                    f"{'✓' if sig['mode_collapse_pass'] else '✗'} | "
                    f"{sig.get('aemo_broken_rate', 0.0):.2f} | "
                    f"{sig.get('aemo_not_broken_rate', 0.0):.2f} | "
                    f"{'⚠' if sig['conflict_soup_flag'] else '—'} | "
                    f"{attr_str} | "
                    f"{sig['aemo_top2_mass']:.2f} | "
                    f"{sig['delta_generic_register_rate']:+.3f} |"
                )
        lines.append("")
    return "\n".join(lines)


# ── Main ─────────────────────────────────────────────────────────────

def main() -> int:
    parser = argparse.ArgumentParser(
        description="Aggregate Stage 8 Haiku judgments → paper-relevant signals",
    )
    parser.add_argument(
        "--in", dest="in_path", type=Path,
        default=RESULTS_DIR / "stage8_judge_haiku.jsonl",
        help="Input JSONL from stage8_judge_haiku.py",
    )
    parser.add_argument(
        "--out", type=Path,
        default=RESULTS_DIR / "stage8_summary.json",
        help="Output JSON summary",
    )
    parser.add_argument(
        "--md", type=Path,
        default=RESULTS_DIR / "stage8_summary.md",
        help="Output markdown table",
    )
    args = parser.parse_args()

    print("=" * 70)
    print("Stage 8 — aggregate Haiku judgments")
    print("=" * 70)

    if not args.in_path.exists():
        print(f"ERR: input not found: {args.in_path}")
        return 1

    rows = load_judgments(args.in_path)
    print(f"  loaded {len(rows)} valid judgments from {args.in_path}")

    out = aggregate(rows)
    deltas = compute_deltas(out)
    signals = derive_paper_signals(out, deltas)
    attractors = family_attractor_map(out)

    summary = {
        "n_judgments": len(rows),
        "per_cell_per_condition": out,
        "delta_from_clean": deltas,
        "paper_signals": signals,
        "family_attractor_map_stage6": attractors,
    }

    args.out.write_text(json.dumps(summary, indent=2))
    print(f"  wrote {args.out}")

    args.md.write_text(emit_markdown(out, signals))
    print(f"  wrote {args.md}")

    # Quick console summary
    print()
    print("Quick verdict — mode-collapse PASS rate per source:")
    for source, cells in signals.items():
        n_cells = 0
        n_pass = 0
        for cell, conds in cells.items():
            for cond, sig in conds.items():
                if cond != "AEMO":
                    continue
                n_cells += 1
                if sig["mode_collapse_pass"]:
                    n_pass += 1
        if n_cells:
            print(f"  {source}: {n_pass}/{n_cells} cells PASS mode-collapse "
                  f"(ΔH ≥ 1.0 bits AEMO−clean)")

    return 0


if __name__ == "__main__":
    sys.exit(main())
