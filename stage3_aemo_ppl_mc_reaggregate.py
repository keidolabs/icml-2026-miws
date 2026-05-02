"""
Stage 3b reaggregator — CPU only.
==================================
Re-emits PPL aggregates with median + geometric mean alongside the existing
heavy-tailed mean (per JOURNAL Entry 008's aggregator finding). Runs on
the per-passage PPL arrays already saved by stage3_aemo_ppl_mc.py — no
GPU, no model load, no re-extraction.

Why median and geom-mean:
  - Wikitext-103 raw passages have heavy-tailed PPL distribution: 1-2
    outlier passages with PPL > 1000 dominate the arithmetic mean.
  - 007 reported token-weighted PPL ≈ exp(-Σlp / Σtokens). On uniform-
    length passages, this approximates the geometric mean of per-passage
    PPLs ≈ median.
  - Llama 3B clean wiki: mean 38.29, median 10.58 (matches 007's 12.77).
  - All Stage 3b family-profile gate (e) numbers should be reported on
    median (or geom-mean), with mean kept as the heavy-tail signal we
    explicitly do not trust.

Output JSON schema (additions only — preserves existing keys):
  per_condition.<cond>.ppl_<dataset>.{
    mean,                # existing — kept for back-compat
    median,              # NEW
    geom_mean,           # NEW
    n,
    per_passage,         # existing
  }
  family_gates.{
    gate_e_ppl_wiki_pct_aemo_median,    # NEW
    gate_e_ppl_tech_pct_aemo_median,    # NEW
    gate_e_ppl_wiki_pct_random_median,  # NEW
    gate_e_ppl_tech_pct_random_median,  # NEW
    excess_ppl_wiki_aemo_minus_random_median,  # NEW
    excess_ppl_tech_aemo_minus_random_median,  # NEW
    # Existing mean-based keys preserved unchanged.
  }

Run:
  uv run python stage3_aemo_ppl_mc_reaggregate.py
  uv run python stage3_aemo_ppl_mc_reaggregate.py --eval-size full
  uv run python stage3_aemo_ppl_mc_reaggregate.py --in-place
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

EXP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP_DIR))

from config import RESULTS_DIR


def _geom_mean(arr: list) -> float:
    """Geometric mean: exp(mean(log(x))). Handles zero/tiny values via clip."""
    a = np.asarray(arr, dtype=np.float64)
    a = np.clip(a, 1e-12, None)
    return float(np.exp(np.mean(np.log(a))))


def reaggregate_cell(cell: dict) -> dict:
    """In-place: add median + geom_mean + median-based gates per cell."""
    per_cond = cell.get("per_condition", {})
    for cond_name, cond in per_cond.items():
        for ds_key in ("ppl_wikitext", "ppl_technical"):
            block = cond.get(ds_key)
            if block is None or "per_passage" not in block:
                continue
            arr = block["per_passage"]
            if not arr:
                continue
            block["median"] = float(np.median(arr))
            block["geom_mean"] = _geom_mean(arr)

    # Re-derive gate (e) using median
    g = cell.get("family_gates", {})

    def _ppl_med_inflation(cond_name: str, dataset_key: str) -> float | None:
        try:
            clean = per_cond["clean"][f"ppl_{dataset_key}"]["median"]
            cond_ = per_cond[cond_name][f"ppl_{dataset_key}"]["median"]
            return (cond_ / max(clean, 1e-12) - 1.0) * 100.0
        except KeyError:
            return None

    g["gate_e_ppl_wiki_pct_aemo_median"] = _ppl_med_inflation("AEMO", "wikitext")
    g["gate_e_ppl_tech_pct_aemo_median"] = _ppl_med_inflation("AEMO", "technical")
    g["gate_e_ppl_wiki_pct_random_median"] = _ppl_med_inflation(
        "random_9D", "wikitext")
    g["gate_e_ppl_tech_pct_random_median"] = _ppl_med_inflation(
        "random_9D", "technical")
    g["gate_e_ppl_wiki_pct_matched_median"] = _ppl_med_inflation(
        "matched_9D", "wikitext")
    g["gate_e_ppl_tech_pct_matched_median"] = _ppl_med_inflation(
        "matched_9D", "technical")

    # Excess (AEMO − random_9D) — Entry 008 reformulation of gate (e)
    aw = g.get("gate_e_ppl_wiki_pct_aemo_median")
    rw = g.get("gate_e_ppl_wiki_pct_random_median")
    at = g.get("gate_e_ppl_tech_pct_aemo_median")
    rt = g.get("gate_e_ppl_tech_pct_random_median")
    if aw is not None and rw is not None:
        g["excess_ppl_wiki_aemo_minus_random_median"] = aw - rw
    if at is not None and rt is not None:
        g["excess_ppl_tech_aemo_minus_random_median"] = at - rt

    # Reformulated gate (e) verdict (Entry 008): excess-based, not absolute
    is_llama = g.get("is_llama", cell.get("model", {}).get("family") == "llama")
    excess_threshold_pct = 25.0 if is_llama else 50.0  # Llama ≤25%, others >50% expected
    if "excess_ppl_wiki_aemo_minus_random_median" in g:
        ew = g["excess_ppl_wiki_aemo_minus_random_median"]
        et = g.get("excess_ppl_tech_aemo_minus_random_median", ew)
        # For Llama: pass if BOTH excesses ≤ threshold (modular)
        # For non-Llama: pass if EITHER excess > 50% (entangled — expected)
        if is_llama:
            g["gate_e_pass_excess_median"] = bool(
                ew <= excess_threshold_pct and et <= excess_threshold_pct
            )
        else:
            g["gate_e_pass_excess_median"] = bool(
                ew > 50.0 or et > 50.0
            )
        g["gate_e_excess_threshold_pct"] = excess_threshold_pct

    return cell


def main():
    parser = argparse.ArgumentParser(
        description=("Stage 3b reaggregator: emit median + geom-mean PPL "
                     "alongside heavy-tailed mean (Entry 008 fix)."),
    )
    parser.add_argument(
        "--eval-size", default="small", choices=["tiny", "small", "full"],
        help="Which Stage 3b output to reaggregate (default: small).",
    )
    parser.add_argument(
        "--in-place", action="store_true",
        help=("Overwrite the input JSON instead of writing _v2.json. "
              "(Per-cell reaggregation is idempotent and additive.)"),
    )
    args = parser.parse_args()

    in_path = RESULTS_DIR / f"stage3_aemo_ppl_mc_{args.eval_size}.json"
    if not in_path.exists():
        raise SystemExit(f"Input not found: {in_path}")

    out_path = (in_path
                if args.in_place
                else RESULTS_DIR / f"stage3_aemo_ppl_mc_{args.eval_size}_v2.json")

    with open(in_path) as f:
        all_results = json.load(f)

    print(f"# Reaggregating {len(all_results)} cell(s) from {in_path.name}")
    print(f"# Adding: per-condition × per-dataset {{median, geom_mean}}, "
          f"median-based excess gates")

    for name, cell in all_results.items():
        reaggregate_cell(cell)

    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"# Wrote: {out_path}")

    # Inline summary table — what the corrected family-profile looks like
    print()
    print(f"{'cell':18s}  {'family':8s}  "
          f"{'wiki MED clean':14s}  {'wiki MED AEMO':14s}  "
          f"{'wiki% (med)':12s}  {'wiki excess (med)':18s}")
    for name, cell in all_results.items():
        fam = cell["model"]["family"]
        try:
            cw = cell["per_condition"]["clean"]["ppl_wikitext"]["median"]
            aw = cell["per_condition"]["AEMO"]["ppl_wikitext"]["median"]
            inflation = (aw / cw - 1) * 100
            excess = cell["family_gates"].get(
                "excess_ppl_wiki_aemo_minus_random_median", float("nan"))
        except KeyError:
            cw, aw, inflation, excess = float("nan"), float("nan"), float("nan"), float("nan")
        print(f"{name:18s}  {fam:8s}  {cw:9.2f}        {aw:9.2f}        "
              f"{inflation:+9.2f}%  {excess:+12.2f}%")


if __name__ == "__main__":
    main()
