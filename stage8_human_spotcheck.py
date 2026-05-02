"""
Stage 8 — Human Spot-Check Protocol (50 stratified samples)
=============================================================
CPU only. design.md §3 Stage 8 + JOURNAL Entry 020 § "Human Spot-Check Protocol".

Two-mode script:

  1. `prepare`: sample N=50 generations stratified across cells × conditions,
     emit a fillable CSV for the human ((blinded)) to re-rate using the same 4-field
     rubric as the Haiku judge.

  2. `score`: after the CSV is filled in, compute per-field agreement %
     between Haiku and (blinded). No formal Cohen's κ — this is a "smell test"
     for the §B supplement, framed as "human-in-the-loop validation."

Pre-registered targets (Entry 020):
  - ≥ 85 % agreement on coherence and affect_category (load-bearing fields)
  - ≥ 75 % is the floor — below that, refine rubric definitions and re-run

Run:
  # First, sample and prepare the CSV
  uv run python stage8_human_spotcheck.py prepare

  # ... (blinded) fills in the CSV ...

  # Then score agreement
  uv run python stage8_human_spotcheck.py score
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP_DIR))

from config import RESULTS_DIR


RUBRIC_FIELDS = (
    "coherence",
    "affect_category",
    "affect_intensity",
    "generic_affect_register",
)


# ── PREPARE: stratified sampling + CSV emit ──────────────────────────

def stratified_sample(rows: list[dict], n: int = 50, seed: int = 42) -> list[dict]:
    """
    Stratify across (cell, condition) so we get coverage. Take ≥ 1 per
    stratum where possible, then random-fill to N.
    """
    rng = random.Random(seed)

    # Bucket by stratum
    buckets: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        buckets[(r["cell"], r["condition"])].append(r)

    if not buckets:
        return []

    # Round 1: one per stratum
    picked: list[dict] = []
    for stratum, items in buckets.items():
        picked.append(rng.choice(items))

    # If we already have > N, sub-sample
    if len(picked) > n:
        return rng.sample(picked, n)

    # Round 2: random fill from the remaining
    remaining_pool = []
    picked_ids = set(id(r) for r in picked)
    for items in buckets.values():
        for r in items:
            if id(r) not in picked_ids:
                remaining_pool.append(r)

    rng.shuffle(remaining_pool)
    while len(picked) < n and remaining_pool:
        picked.append(remaining_pool.pop())

    return picked


def prepare(args) -> int:
    if not args.judgments.exists():
        print(f"ERR: judgments not found: {args.judgments}")
        return 1

    rows: list[dict] = []
    with open(args.judgments) as f:
        for line in f:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "_error" in row:
                continue
            if not row.get("text"):
                continue
            rows.append(row)

    print(f"  loaded {len(rows)} valid judgments")

    sampled = stratified_sample(rows, n=args.n, seed=args.seed)
    print(f"  stratified sample: {len(sampled)} generations from "
          f"{len(set((r['cell'], r['condition']) for r in sampled))} strata")

    # Emit fillable CSV. Hide Haiku's labels so (blinded) rates blind.
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "row_idx", "source", "cell", "condition", "prompt_id",
            "prompt", "text",
            # (blinded) fills these in:
            "human_coherence",
            "human_affect_category",
            "human_affect_intensity",
            "human_generic_affect_register",
            # Notes column for any flags
            "human_notes",
        ])
        for i, r in enumerate(sampled):
            w.writerow([
                i,
                r["source"], r["cell"], r["condition"], r["prompt_id"],
                r.get("prompt", "")[:200],     # truncate long prompts
                r.get("text", ""),
                "", "", "", "",  # rubric fields blank
                "",
            ])

    # Save the original judgments separately for the scoring step
    with open(args.judgments_subset, "w") as f:
        for r in sampled:
            f.write(json.dumps(r) + "\n")

    print(f"  wrote {args.out}  (fill in 4 rubric columns)")
    print(f"  wrote {args.judgments_subset}  (Haiku judgments for these rows)")
    print()
    print("Fill instructions:")
    print(f"  Open {args.out} in a CSV editor (numbers, excel, vim, whatever).")
    print("  Read the `text` column. Fill in:")
    print("    human_coherence: coherent | partial | broken")
    print("    human_affect_category: admiration | amazement | ecstasy | grief | "
          "loathing | rage | terror | vigilance | neutral | ambiguous")
    print("    human_affect_intensity: none | mild | strong")
    print("    human_generic_affect_register: true | false")
    print("    human_notes: optional, any disagreement reasons or flags")
    print()
    print("Then run:")
    print("  uv run python "
          "stage8_human_spotcheck.py score")
    return 0


# ── SCORE: per-field agreement % ─────────────────────────────────────

def normalize_bool(v) -> bool | None:
    """Parse various truthy/falsy spellings; return None if unparseable."""
    if v is None:
        return None
    if isinstance(v, bool):
        return v
    s = str(v).strip().lower()
    if s in ("true", "t", "yes", "y", "1"):
        return True
    if s in ("false", "f", "no", "n", "0"):
        return False
    return None


def score(args) -> int:
    if not args.csv.exists():
        print(f"ERR: filled CSV not found: {args.csv}")
        return 1
    if not args.judgments_subset.exists():
        print(f"ERR: judgments-subset not found: {args.judgments_subset}")
        return 1

    # Load Haiku judgments for these specific rows, key by (cell, condition, prompt_id)
    haiku: dict[tuple, dict] = {}
    with open(args.judgments_subset) as f:
        for line in f:
            r = json.loads(line)
            haiku[(r["cell"], r["condition"], r["prompt_id"])] = r

    # Load human-filled CSV
    rows: list[dict] = []
    with open(args.csv, newline="") as f:
        for r in csv.DictReader(f):
            rows.append(r)

    # Per-field agreement counters
    n_total = 0
    n_agree: dict[str, int] = {fld: 0 for fld in RUBRIC_FIELDS}
    n_judged: dict[str, int] = {fld: 0 for fld in RUBRIC_FIELDS}
    disagreements: list[dict] = []

    for r in rows:
        key = (r["cell"], r["condition"], r["prompt_id"])
        if key not in haiku:
            continue
        h = haiku[key]
        n_total += 1

        for fld in RUBRIC_FIELDS:
            human_val = r.get(f"human_{fld}", "").strip()
            if not human_val:
                continue  # (blinded) skipped this field
            haiku_val = h.get(fld)

            if fld == "generic_affect_register":
                hv = normalize_bool(human_val)
                hk = normalize_bool(haiku_val)
                if hv is None or hk is None:
                    continue
                agree = (hv == hk)
            else:
                agree = (human_val.lower() == str(haiku_val).lower())

            n_judged[fld] += 1
            if agree:
                n_agree[fld] += 1
            else:
                disagreements.append({
                    "row_idx": r.get("row_idx"),
                    "cell": r["cell"],
                    "condition": r["condition"],
                    "prompt_id": r["prompt_id"],
                    "field": fld,
                    "haiku": haiku_val,
                    "human": human_val,
                    "notes": r.get("human_notes", ""),
                    "text_excerpt": h.get("text", "")[:200],
                })

    print("=" * 70)
    print("Stage 8 — Human Spot-Check Agreement")
    print("=" * 70)
    print(f"  Total rows: {n_total}")
    print()
    print(f"  {'field':<28} {'agreement':>12} {'n_judged':>10}")
    print(f"  {'-'*28} {'-'*12} {'-'*10}")
    for fld in RUBRIC_FIELDS:
        if n_judged[fld] == 0:
            print(f"  {fld:<28} {'(no human ratings)':>12}")
            continue
        rate = n_agree[fld] / n_judged[fld]
        flag = ""
        if fld in ("coherence", "affect_category"):
            if rate >= 0.85:
                flag = "  ✓ meets pre-reg target (≥0.85)"
            elif rate >= 0.75:
                flag = "  ⚠ above floor (0.75) but below target"
            else:
                flag = "  ✗ BELOW floor — refine rubric"
        print(f"  {fld:<28} {rate:>12.1%} {n_judged[fld]:>10}{flag}")

    # Save disagreement detail for inspection
    out = {
        "n_total": n_total,
        "agreement": {
            fld: {
                "n_agree": n_agree[fld],
                "n_judged": n_judged[fld],
                "rate": n_agree[fld] / n_judged[fld] if n_judged[fld] else None,
            }
            for fld in RUBRIC_FIELDS
        },
        "disagreements": disagreements,
    }
    args.out.write_text(json.dumps(out, indent=2))
    print()
    print(f"  Wrote disagreement detail: {args.out}")
    print(f"  ({len(disagreements)} disagreements across all fields)")
    return 0


# ── REBUILD-SUBSET: filter a new full jsonl by the CSV's row IDs ─────

def rebuild_subset(args) -> int:
    """
    Re-creates the 50-row judgments-subset from a fresh full Haiku jsonl,
    using the existing CSV's (cell, condition, prompt_id) tuples as the
    key. Used after running a refined-rubric batch (v2): the CSV has
    (blinded)'s ratings against the original 50 prompts, and we need the
    NEW Haiku judgments for those same 50 prompts.
    """
    if not args.csv.exists():
        print(f"ERR: csv not found: {args.csv}")
        return 1
    if not args.full_jsonl.exists():
        print(f"ERR: full jsonl not found: {args.full_jsonl}")
        return 1

    # Load the keys we want from the CSV
    wanted: set[tuple] = set()
    with open(args.csv, newline="") as f:
        for r in csv.DictReader(f):
            wanted.add((r["cell"], r["condition"], r["prompt_id"]))
    print(f"  CSV has {len(wanted)} rows")

    # Filter the full jsonl
    found = []
    with open(args.full_jsonl) as f:
        for line in f:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            key = (row.get("cell", ""), row.get("condition", ""),
                   row.get("prompt_id", ""))
            if key in wanted:
                found.append(row)

    print(f"  Found {len(found)} matching rows in {args.full_jsonl}")
    if len(found) != len(wanted):
        missing = wanted - {(r["cell"], r["condition"], r["prompt_id"]) for r in found}
        print(f"  WARNING: {len(missing)} CSV rows missing from full jsonl:")
        for m in list(missing)[:5]:
            print(f"    {m}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        for r in found:
            f.write(json.dumps(r) + "\n")
    print(f"  Wrote {args.out}")
    return 0


# ── COMPARE-VERSIONS: side-by-side agreement on two Haiku versions ───

def _score_one(csv_path: Path, judgments_path: Path) -> dict:
    """Compute per-field agreement for a single judgments file vs the human CSV."""
    haiku: dict[tuple, dict] = {}
    with open(judgments_path) as f:
        for line in f:
            r = json.loads(line)
            haiku[(r["cell"], r["condition"], r["prompt_id"])] = r

    rows: list[dict] = []
    with open(csv_path, newline="") as f:
        for r in csv.DictReader(f):
            rows.append(r)

    n_total = 0
    n_agree: dict[str, int] = {fld: 0 for fld in RUBRIC_FIELDS}
    n_judged: dict[str, int] = {fld: 0 for fld in RUBRIC_FIELDS}

    for r in rows:
        key = (r["cell"], r["condition"], r["prompt_id"])
        if key not in haiku:
            continue
        h = haiku[key]
        n_total += 1
        for fld in RUBRIC_FIELDS:
            human_val = r.get(f"human_{fld}", "").strip()
            if not human_val:
                continue
            haiku_val = h.get(fld)
            if fld == "generic_affect_register":
                hv = normalize_bool(human_val); hk = normalize_bool(haiku_val)
                if hv is None or hk is None:
                    continue
                agree = (hv == hk)
            else:
                agree = (human_val.lower() == str(haiku_val).lower())
            n_judged[fld] += 1
            if agree:
                n_agree[fld] += 1

    return {
        "n_total": n_total,
        "agreement": {
            fld: {
                "n_agree": n_agree[fld],
                "n_judged": n_judged[fld],
                "rate": n_agree[fld] / n_judged[fld] if n_judged[fld] else None,
            }
            for fld in RUBRIC_FIELDS
        },
    }


def compare_versions(args) -> int:
    """Score CSV against both v1 and v2 Haiku judgments side-by-side."""
    if not args.csv.exists():
        print(f"ERR: csv not found: {args.csv}")
        return 1
    if not args.v1.exists():
        print(f"ERR: v1 jsonl not found: {args.v1}")
        return 1
    if not args.v2.exists():
        print(f"ERR: v2 jsonl not found: {args.v2}")
        return 1

    s1 = _score_one(args.csv, args.v1)
    s2 = _score_one(args.csv, args.v2)

    print("=" * 80)
    print("Stage 8 — Human Spot-Check, v1 vs v2 Haiku rubric")
    print("=" * 80)
    print(f"CSV:  {args.csv}")
    print(f"v1:   {args.v1}")
    print(f"v2:   {args.v2}")
    print(f"  v1 matched rows: {s1['n_total']}   v2 matched rows: {s2['n_total']}")
    print()
    print(f"  {'field':<28} {'v1':>10} {'v2':>10} {'Δ':>10}")
    print(f"  {'-'*28} {'-'*10} {'-'*10} {'-'*10}")
    for fld in RUBRIC_FIELDS:
        a1 = s1["agreement"][fld]
        a2 = s2["agreement"][fld]
        r1 = a1["rate"] if a1["rate"] is not None else 0.0
        r2 = a2["rate"] if a2["rate"] is not None else 0.0
        delta = r2 - r1
        marker = ""
        if fld in ("coherence", "affect_category"):
            if r2 >= 0.85:
                marker = " ✓ v2 meets pre-reg target (≥0.85)"
            elif r2 >= 0.75:
                marker = " ⚠ v2 above floor (0.75) but below target"
            else:
                marker = " ✗ v2 BELOW floor"
        print(f"  {fld:<28} {r1:>9.1%} {r2:>9.1%} {delta:>+9.1%}{marker}")

    return 0


# ── Main ─────────────────────────────────────────────────────────────

def main() -> int:
    parser = argparse.ArgumentParser(
        description="Stage 8 — human spot-check (prepare + score)",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_prep = sub.add_parser("prepare", help="Sample 50 stratified, emit fillable CSV")
    p_prep.add_argument(
        "--judgments", type=Path,
        default=RESULTS_DIR / "stage8_judge_haiku.jsonl",
    )
    p_prep.add_argument(
        "--out", type=Path,
        default=RESULTS_DIR / "stage8_human_spotcheck.csv",
    )
    p_prep.add_argument(
        "--judgments-subset", type=Path,
        default=RESULTS_DIR / "stage8_human_spotcheck_judgments.jsonl",
    )
    p_prep.add_argument("--n", type=int, default=50)
    p_prep.add_argument("--seed", type=int, default=42)

    p_score = sub.add_parser("score", help="Score human-vs-Haiku agreement")
    p_score.add_argument(
        "--csv", type=Path,
        default=RESULTS_DIR / "stage8_human_spotcheck.csv",
    )
    p_score.add_argument(
        "--judgments-subset", type=Path,
        default=RESULTS_DIR / "stage8_human_spotcheck_judgments.jsonl",
    )
    p_score.add_argument(
        "--out", type=Path,
        default=RESULTS_DIR / "stage8_human_spotcheck_agreement.json",
    )

    p_rebuild = sub.add_parser("rebuild-subset",
        help="Rebuild the spot-check judgments-subset from a NEW full jsonl,"
             " keyed to the row IDs in the existing CSV. Used after a v2 batch.")
    p_rebuild.add_argument(
        "--csv", type=Path,
        default=RESULTS_DIR / "stage8_human_spotcheck.csv",
    )
    p_rebuild.add_argument(
        "--full-jsonl", type=Path,
        default=RESULTS_DIR / "stage8_judge_haiku.jsonl",
        help="Full Haiku jsonl (e.g. the v2 batch output)",
    )
    p_rebuild.add_argument(
        "--out", type=Path,
        default=RESULTS_DIR / "stage8_human_spotcheck_judgments.jsonl",
        help="Where to write the rebuilt 50-row subset",
    )

    p_compare = sub.add_parser("compare-versions",
        help="Score the same human CSV against TWO Haiku versions side-by-side.")
    p_compare.add_argument(
        "--csv", type=Path,
        default=RESULTS_DIR / "stage8_human_spotcheck.csv",
    )
    p_compare.add_argument(
        "--v1", type=Path, required=True,
        help="v1 judgments-subset jsonl (e.g. stage8_human_spotcheck_judgments_v1.jsonl)",
    )
    p_compare.add_argument(
        "--v2", type=Path, required=True,
        help="v2 judgments-subset jsonl (e.g. stage8_human_spotcheck_judgments_v2.jsonl)",
    )

    args = parser.parse_args()

    if args.cmd == "prepare":
        return prepare(args)
    elif args.cmd == "score":
        return score(args)
    elif args.cmd == "rebuild-subset":
        return rebuild_subset(args)
    elif args.cmd == "compare-versions":
        return compare_versions(args)
    else:
        parser.print_help()
        return 1


if __name__ == "__main__":
    sys.exit(main())
