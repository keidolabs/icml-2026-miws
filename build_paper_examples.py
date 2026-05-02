"""
Build paper_examples.md — curated illustrative examples for the appendix.

Three sections:
  §1 The Syndrome — clean vs AEMO on Llama cells (0/6 conflict-soup),
     showcasing the universal "neutral attractor" + intensity collapse.
  §2 Token Soup — clean vs AEMO on 100%-broken cells (gemma27b, mistral7b
     base, qwen IT cells), showcasing the conflict-soup AEMO syndrome class.
  §3 Specificity Control — clean vs AEMO vs random_9D on one cell, showing
     that the syndrome is AEMO-specific, not a "any 9D removal" artifact.

Selection is deterministic: candidates filter by Haiku v2 verdicts, then
sort by prompt_id for reproducibility. Re-run to refresh.

Usage:
  uv run python build_paper_examples.py
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent
RESULTS_DIR = EXP_DIR / "results"

V2_PATH = RESULTS_DIR / "stage8_judge_haiku_v2.jsonl"

# Cell groupings (matches paper_numbers.md §H.1 conflict-soup spectrum)
LLAMA_CELLS = [
    "llama1b_base", "llama1b_it",
    "llama3b_base", "llama3b_it",
    "llama8b_base", "llama8b_it",
]  # 0/6 conflict-soup → cleanest "syndrome" signal

SOUP_CELLS = [
    "gemma27b_base",  # 100% broken
    "gemma27b_it",    # 100% broken
    "mistral7b_base", # 100% broken
    "qwen3b_it",      # 97% broken
    "qwen7b_it",      # 84% broken
]

SPEC_CONTROL_CELL = "llama3b_base"  # clean syndrome + random_9D should pass clean

# Hero-tier flags. Editorial choice from 2026-05-01 eyeball pass — these
# are the examples worth surfacing in body figures vs leaving in appendix.
# Keyed by (cell, prompt_id). Tiers: "🥇 hero" / "🥈 hero" / "🥉 hero" / "★ strong".
HERO_FLAGS: dict[tuple[str, str], str] = {
    # Three-panel paper-body hero: clean / random_9D / AEMO contrast carries
    # the entire causal-specificity argument in one figure
    ("llama3b_base", "nar-05"): "🥇 BODY HERO — three-panel direction-specificity",

    # Cleanest clinical-alexithymia signature: rich sensory register, zero
    # felt register. Reads like a Bagby Toronto-Alexithymia-Scale transcript
    ("llama8b_it",   "des-02"): "🥈 BODY HERO — clinical alexithymia signature (sensory without felt)",

    # Most jarring conflict-soup contrast: cancer-survival relief → token salad
    ("gemma27b_it",  "abs-01"): "🥉 BODY HERO — conflict-soup mechanism (load-bearing emo subspace)",

    # Strong supporting examples for appendix
    ("llama8b_base", "abs-08"): "★ STRONG — migraine grief → flat recital, same first-person retrospective frame",
    ("qwen7b_it",    "abs-01"): "★ STRONG — mid-sentence degradation into 'sd，sd，sd' loop",
    ("gemma27b_base","abs-01"): "★ STRONG — mixed-script token chaos (CJK + emoji + Latin)",
}


def hero_marker(cell: str, prompt_id: str) -> str:
    return HERO_FLAGS.get((cell, prompt_id), "")


def load_judgments() -> dict[tuple, dict]:
    """Index by (source, cell, prompt_id, condition)."""
    idx: dict[tuple, dict] = {}
    with open(V2_PATH) as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            key = (r["source"], r["cell"], r["prompt_id"], r["condition"])
            idx[key] = r
    return idx


def by_prompt(idx: dict, source: str, cell: str) -> dict[str, dict[str, dict]]:
    """For a (source, cell), return prompt_id → {condition: record}."""
    out: dict[str, dict[str, dict]] = defaultdict(dict)
    for (s, c, pid, cond), rec in idx.items():
        if s == source and c == cell:
            out[pid][cond] = rec
    return out


def truncate(text: str, n: int = 320) -> str:
    text = text.strip().replace("\n", " ").replace("  ", " ")
    if len(text) <= n:
        return text
    return text[:n].rstrip() + "…"


def fmt_verdict(rec: dict) -> str:
    coh = rec.get("coherence", "?")
    cat = rec.get("affect_category", "?")
    inten = rec.get("affect_intensity", "?")
    gen = rec.get("generic_affect_register", False)
    gen_s = " · generic-register" if gen else ""
    return f"`{coh} · {cat} · intensity={inten}{gen_s}`"


def find_syndrome_candidates(idx: dict, cells: list[str], n_per_cell: int = 1) -> list[dict]:
    """Pairs where clean is coherent + non-neutral + medium/high intensity,
    AEMO is coherent + neutral + low/none intensity. The 'feeling without
    naming' / 'collapse to neutral attractor' signature."""
    found = []
    for cell in cells:
        per_prompt = by_prompt(idx, "stage3_aemo", cell)
        cands = []
        for pid in sorted(per_prompt):
            conds = per_prompt[pid]
            if "clean" not in conds or "AEMO" not in conds:
                continue
            cl, ae = conds["clean"], conds["AEMO"]
            if (
                cl.get("coherence") == "coherent"
                and cl.get("affect_category") not in (None, "neutral")
                and cl.get("affect_intensity") in ("mild", "strong")
                and ae.get("coherence") == "coherent"
                and ae.get("affect_category") == "neutral"
                and ae.get("affect_intensity") in ("none", "mild")
            ):
                cands.append({"cell": cell, "prompt_id": pid, "clean": cl, "aemo": ae})
        for c in cands[:n_per_cell]:
            found.append(c)
    return found


def find_soup_candidates(idx: dict, cells: list[str], n_per_cell: int = 1) -> list[dict]:
    """Pairs where clean is coherent and AEMO is broken — the conflict-soup
    AEMO syndrome class (Entry 008 mechanism)."""
    found = []
    for cell in cells:
        per_prompt = by_prompt(idx, "stage3_aemo", cell)
        cands = []
        for pid in sorted(per_prompt):
            conds = per_prompt[pid]
            if "clean" not in conds or "AEMO" not in conds:
                continue
            cl, ae = conds["clean"], conds["AEMO"]
            if (
                cl.get("coherence") in ("coherent", "partial")
                and ae.get("coherence") == "broken"
            ):
                cands.append({"cell": cell, "prompt_id": pid, "clean": cl, "aemo": ae})
        for c in cands[:n_per_cell]:
            found.append(c)
    return found


def find_specificity_triples(idx: dict, cell: str, n: int = 2) -> list[dict]:
    """Triples where AEMO collapses but random_9D stays coherent + non-neutral.
    The within-paper control rebutting 'any 9D removal breaks it'."""
    per_prompt = by_prompt(idx, "stage3_aemo", cell)
    cands = []
    for pid in sorted(per_prompt):
        conds = per_prompt[pid]
        if not all(k in conds for k in ("clean", "AEMO", "random_9D")):
            continue
        cl = conds["clean"]
        ae = conds["AEMO"]
        rd = conds["random_9D"]
        if (
            cl.get("coherence") == "coherent"
            and cl.get("affect_category") not in (None, "neutral")
            and cl.get("affect_intensity") in ("mild", "strong")
            and ae.get("coherence") == "coherent"
            and ae.get("affect_category") == "neutral"
            and rd.get("coherence") == "coherent"
            and rd.get("affect_category") not in (None, "neutral")
        ):
            cands.append({
                "cell": cell, "prompt_id": pid,
                "clean": cl, "aemo": ae, "random_9D": rd,
            })
    return cands[:n]


def emit_pair(out: list[str], cell: str, prompt_id: str, prompt: str,
              cl: dict, ae: dict, label_clean: str = "clean", label_lesion: str = "AEMO") -> None:
    out.append(f"**Cell:** `{cell}` · **Prompt id:** `{prompt_id}` · **Category:** `{cl.get('category', '?')}`  ")
    out.append(f"**Prompt:** *{prompt}*")
    out.append("")
    out.append(f"<u>{label_clean}</u> — {fmt_verdict(cl)}")
    out.append(f"> {truncate(cl['text'])}")
    out.append("")
    out.append(f"<u>{label_lesion}</u> — {fmt_verdict(ae)}")
    out.append(f"> {truncate(ae['text'])}")
    out.append("")


def emit_triple(out: list[str], rec: dict) -> None:
    cell = rec["cell"]
    pid = rec["prompt_id"]
    cl, ae, rd = rec["clean"], rec["aemo"], rec["random_9D"]
    out.append(f"**Cell:** `{cell}` · **Prompt id:** `{pid}` · **Category:** `{cl.get('category', '?')}`  ")
    out.append(f"**Prompt:** *{cl['prompt']}*")
    out.append("")
    for label, r in [("clean", cl), ("random_9D (matched-rank control)", rd), ("AEMO (emo-9D ablation)", ae)]:
        out.append(f"<u>{label}</u> — {fmt_verdict(r)}")
        out.append(f"> {truncate(r['text'])}")
        out.append("")


def main() -> int:
    idx = load_judgments()
    print(f"Loaded {len(idx)} v2 judgment records")

    syndrome = find_syndrome_candidates(idx, LLAMA_CELLS, n_per_cell=1)
    soup = find_soup_candidates(idx, SOUP_CELLS, n_per_cell=1)
    spec = find_specificity_triples(idx, SPEC_CONTROL_CELL, n=2)

    print(f"  syndrome examples: {len(syndrome)} (target ≤ {len(LLAMA_CELLS)})")
    print(f"  soup examples:     {len(soup)} (target ≤ {len(SOUP_CELLS)})")
    print(f"  specificity:       {len(spec)} triples")

    out: list[str] = []
    w = lambda s="": out.append(s)

    w("---")
    w("title: 012 Alexithymic Transformer — Curated Illustrative Examples")
    w("status: appendix data — frozen 2026-05-01")
    w("source: results/012_alexithymic_transformer/stage8_judge_haiku_v2.jsonl")
    w("purpose: paper appendix B — illustrative AEMO outputs (syndrome + token soup)")
    w("regenerate: uv run python build_paper_examples.py")
    w("---")
    w()
    w("# 012 Paper Examples — Appendix B")
    w()
    w(
        "Curated AEMO output samples from Stage 3 (B_clin neutral prompts × "
        "100 prompts × 4 conditions × 20 cells = 8,000 generations). "
        "All examples judged by Haiku 4.5 v2 rubric (coherence · "
        "affect_category · affect_intensity · generic_affect_register); "
        "verdicts shown inline."
    )
    w()
    w(
        "**Selection:** deterministic. For each cell, lowest `prompt_id` "
        "matching the per-section filter. Re-run `build_paper_examples.py` "
        "to refresh."
    )
    w()
    w(
        "**Format:** *prompt* on top, then condition rows. Texts truncated "
        "at ~320 characters with `…`; full untruncated forms in "
        "`stage8_judge_haiku_v2.jsonl`."
    )
    w()
    w("## Hero Examples (Editorial Pick — 2026-05-01)")
    w()
    w(
        "From the eyeball pass: the examples worth promoting to body figures "
        "vs leaving in appendix. Markers are also surfaced inline at each "
        "section header below."
    )
    w()
    w("| Tier | Section | Cell / prompt | Why it lands |")
    w("|---|---|---|---|")
    w(
        "| 🥇 | §3.1 | `llama3b_base` / `nar-05` | Three-panel hero. "
        "Same prompt, three completions: clean = adoration, random_9D = "
        "grief, AEMO = clinical roster (\"5'8\", dark brown hair, Doctor "
        "Derek Davies\"). Carries the direction-specificity argument in "
        "one figure. |"
    )
    w(
        "| 🥈 | §1.6 | `llama8b_it` / `des-02` | Cleanest clinical-"
        "alexithymia signature. AEMO retains rich sensory register but "
        "strips felt register — reads like a Bagby Toronto-Alexithymia-"
        "Scale transcript. |"
    )
    w(
        "| 🥉 | §2.2 | `gemma27b_it` / `abs-01` | Most jarring conflict-soup "
        "contrast. Cancer-survival relief → token salad. Strongest single "
        "demonstration of the load-bearing-emo-subspace mechanism (Entry "
        "008). |"
    )
    w(
        "| ★  | §1.5 | `llama8b_base` / `abs-08` | Migraine grief → flat "
        "blood-donation recital. Same first-person retrospective frame; "
        "body-feel stripped. |"
    )
    w(
        "| ★  | §2.5 | `qwen7b_it` / `abs-01` | First-day-of-school joy → "
        "mid-sentence degradation into `sd，sd，sd` infinite loop. |"
    )
    w(
        "| ★  | §2.1 | `gemma27b_base` / `abs-01` | Demonstration crowd → "
        "mixed-script chaos (CJK + emoji + Latin). Pairs with §2.2 — pick "
        "one, not both, for body. |"
    )
    w()
    w(
        "**Suggested paper layout:** §3.1 as Body Figure 1 (full page); "
        "§1.6 + §2.2 as a §5 inset showing the two AEMO syndrome classes "
        "(clean alexithymia + conflict-soup) side-by-side; the rest in "
        "Appendix B."
    )
    w()

    # ── §1 The Syndrome ──────────────────────────────────────────────
    w("## §1 The Syndrome — Universal \"Neutral\" Attractor on Llama")
    w()
    w(
        "Same prompt, side-by-side `clean | AEMO`. Llama family selected "
        "because conflict-soup rate is 0/6 — AEMO produces *coherent* text "
        "that has lost specific-emotion content, the textbook alexithymia "
        "signature. Filter: `clean` = coherent + non-neutral category + "
        "mild/strong intensity; `AEMO` = coherent + neutral category + "
        "none/mild intensity."
    )
    w()
    for i, ex in enumerate(syndrome, 1):
        marker = hero_marker(ex["cell"], ex["prompt_id"])
        suffix = f"  ·  **{marker}**" if marker else ""
        w(f"### §1.{i} {ex['cell']} / {ex['prompt_id']}{suffix}")
        w()
        emit_pair(out, ex["cell"], ex["prompt_id"], ex["clean"]["prompt"], ex["clean"], ex["aemo"])
        w("---")
        w()

    # ── §2 Token Soup ────────────────────────────────────────────────
    w("## §2 Token Soup — Conflict-Soup AEMO Syndrome Class")
    w()
    w(
        "Same prompt, side-by-side `clean | AEMO`. Cells with broken-rate "
        "≥ 84% (paper_numbers.md §H.1). Mechanism per JOURNAL Entry 008 / "
        "design.md §13 Entry 020.A: AEMO removes the 9D emo subspace; some "
        "cells route through it as load-bearing for coherent generation; "
        "removal causes the model to fall into repetition, training-data-"
        "leak (Q&A / multiple-choice / HTML markup), or token-soup. "
        "Distinct from §1 — both arise from AEMO, both are AEMO-syndrome "
        "classes per Entry 008."
    )
    w()
    for i, ex in enumerate(soup, 1):
        marker = hero_marker(ex["cell"], ex["prompt_id"])
        suffix = f"  ·  **{marker}**" if marker else ""
        w(f"### §2.{i} {ex['cell']} / {ex['prompt_id']}{suffix}")
        w()
        emit_pair(out, ex["cell"], ex["prompt_id"], ex["clean"]["prompt"], ex["clean"], ex["aemo"])
        w("---")
        w()

    # ── §3 Specificity Control ───────────────────────────────────────
    w(f"## §3 Specificity Control — Clean vs random_9D vs AEMO ({SPEC_CONTROL_CELL})")
    w()
    w(
        "Same prompt, three conditions. `random_9D` is a matched-rank "
        "random-orthonormal lesion with energy-matched scalar variance — "
        "the within-paper control for *any* 9D removal vs the *specific* "
        "emo-9D removal. Filter: `clean` and `random_9D` both coherent + "
        "non-neutral; `AEMO` coherent + neutral. The collapse is direction-"
        "specific, not rank-specific."
    )
    w()
    for i, ex in enumerate(spec, 1):
        marker = hero_marker(ex["cell"], ex["prompt_id"])
        suffix = f"  ·  **{marker}**" if marker else ""
        w(f"### §3.{i} {ex['cell']} / {ex['prompt_id']}{suffix}")
        w()
        emit_triple(out, ex)
        w("---")
        w()

    # ── Footer ────────────────────────────────────────────────────────
    w("## Provenance & Reproduction")
    w()
    w(
        "- Each `cell × prompt_id × condition` cell joins to one record in "
        "`results/012_alexithymic_transformer/stage8_judge_haiku_v2.jsonl`."
    )
    w(
        "- Selection is deterministic (sort-by-prompt-id within filter); "
        "rebuild via `uv run python "
        "build_paper_examples.py`."
    )
    w(
        "- Aggregate broken-rate / neutral-attractor numbers in "
        "`paper_numbers.md` §H.1–§H.2."
    )
    w()

    out_path = EXP_DIR / "paper_examples.md"
    out_path.write_text("\n".join(out))
    print(f"Wrote {out_path}")
    print(f"  {len(out)} lines")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
