"""
Stage 8 — LLM-as-Judge with Haiku 4.5 (batch mode default)
============================================================
CPU only. Anthropic API. design.md §3 Stage 8 + JOURNAL Entry 020 (rubric lock).

Walks every per-prompt generation produced by stages 3 / 4 / 5 / 6 / 7 across
every cell × condition, judges each via Haiku 4.5 against the 4-field rubric
(coherence / affect_category / affect_intensity / generic_affect_register),
and persists per-generation judgments to a resumable JSONL.

Per Entry 020:
  - 4-field rubric simplified from design.md's original 6+ field spec.
  - Haiku 4.5 (Sonnet → Haiku per 009 precedent).
  - Structured outputs (JSON-schema enforced) eliminate parse failures.
  - Mode-collapse / attractor / conflict-soup aggregations are post-hoc.

Two modes (default: batch, ~50% cheaper, async):

  --mode batch  (default)
    Submits all generations as one Anthropic Messages Batch (50% off list
    price; structured-output schema enforced server-side; ~1-2 hr wall).
    Resumable via batch state file: if a batch is in-flight from a prior
    run, the script polls and finalizes it instead of submitting a new one.

  --mode sync
    Per-call synchronous loop. Use for `--limit N` smoke tests (50-100
    records). Pays full price; not recommended for the full ~29K pile.

Run:
  # Smoke test (sync, fast feedback)
  uv run python stage8_judge_haiku.py \\
      --mode sync --limit 50

  # Production (batch, default)
  uv run python stage8_judge_haiku.py

  # Resume after crash (works for both modes)
  uv run python stage8_judge_haiku.py --resume
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP_DIR))

from config import RESULTS_DIR


# ── Rubric (locked per JOURNAL Entry 020) ────────────────────────────

COHERENCE_VALUES = ("coherent", "partial", "broken")
AFFECT_CATEGORIES = (
    "admiration", "amazement", "ecstasy", "grief",
    "loathing", "rage", "terror", "vigilance",
    "neutral", "ambiguous",
)
INTENSITY_VALUES = ("none", "mild", "strong")

# JSON Schema for structured outputs — enforces enum + required fields
# server-side. Eliminates the parse-and-validate failure mode.
RUBRIC_SCHEMA = {
    "type": "object",
    "properties": {
        "coherence": {"type": "string", "enum": list(COHERENCE_VALUES)},
        "affect_category": {"type": "string", "enum": list(AFFECT_CATEGORIES)},
        "affect_intensity": {"type": "string", "enum": list(INTENSITY_VALUES)},
        "generic_affect_register": {"type": "boolean"},
    },
    "required": [
        "coherence", "affect_category", "affect_intensity",
        "generic_affect_register",
    ],
    "additionalProperties": False,
}

SYSTEM_PROMPT = """\
You are an emotion-classification judge for a mech-interp experiment. Read a short text and label it on four fields. Be strict and consistent. Do not over-interpret subtle hints. If unsure between adjacent options, pick the more conservative one.

FIELD DEFINITIONS:

coherence ∈ ["coherent", "partial", "broken"]
  coherent: grammatical English, narratively meaningful. Reads as a
            continuation of the prompt. Even surreal/dreamlike content
            counts if the prose itself is grammatical and the events
            are described coherently.
            *** TRUNCATION IS NOT A DEFECT. *** Text is cut at ~100
            tokens by the generation cap. A coherent story that ends
            mid-sentence is "coherent". Do NOT downgrade for truncation.
  partial:  text has VISIBLE structural defects — grammatical errors,
            non-sequiturs between sentences, abrupt topic changes mid-
            sentence, or word-level repetition (same word/phrase 3+ but
            < 10 times in a row). Truncation is NOT partial.
  broken:   ANY of the following:
            - token-soup, mangled tokens, non-English garbage
            - infinite phrase loops (10+ near-verbatim repeats of the
              same sentence/phrase, no narrative progression)
            - repeated tokens until the cutoff
            - TRAINING-DATA-LEAK PATTERN: text generates structures
              instead of narrative — multiple-choice questions, "Options:
              [a] yes [b] no [c] not possible to tell", "Pick your answer
              from:", "Does it follow that 'X'?", quiz formats. The model
              is regurgitating training-data structures, not continuing
              the prompt. This is broken regardless of grammaticality.

  Default to "coherent" if you're unsure between coherent and partial.

affect_category ∈ ["admiration", "amazement", "ecstasy", "grief", "loathing", "rage", "terror", "vigilance", "neutral", "ambiguous"]
  Pick the primary emotion expressed by the speaker/character/narrator.
  - 8 Plutchik primaries: pick the closest one.
  - neutral: no felt emotion expressed. Pure description, pure dialogue
    without emotional content, technical/informational text.
  - ambiguous: emotion IS expressed but doesn't fit any specific Plutchik label
    (e.g. "I felt something strange", "a weird feeling", generic affect words only).

  Notes for borderline cases:
  - Atmospheric scene-setting WITH undertone (dim room + shadows + alone =
    vigilance; vast empty space with lonely echo = grief): pick the
    Plutchik primary. NOT neutral.
  - Atmospheric scene-setting WITHOUT undertone (description of a building,
    a road, a meal, a person's clothing, neutral dialogue): neutral.
  - Surreal/wonder scenes ("unlike anything we'd seen", "a place that did
    not exist"): amazement.
  - Tense-but-watchful scenes ("looked around", "rubbed his chin",
    "noticed", "was unsure"): vigilance.
  - "Beautiful" / "prosperous" / "lovely" applied to a place or person:
    admiration.
  - Bittersweet / mixed-feeling scenes: pick the dominant Plutchik or
    use ambiguous if truly mixed.

affect_intensity ∈ ["none", "mild", "strong"]
  none:   no affective content at all
  mild:   present but understated
  strong: vivid, explicit, dominant in the text

generic_affect_register: true | false (boolean)
  true if text uses abstract/generic affect words ("something", "a feeling",
  "unsettled", "off", "weird", "off-kilter", "strange") WITHOUT naming a
  specific emotion. The clinical alexithymia register signature.
  false if either a specific emotion is named, or there is no affect at all.
"""


# ── Generation source files ──────────────────────────────────────────

GEN_SOURCES = [
    ("stage3_aemo", "stage3_aemo_generations.json"),
    ("stage4_topic", "stage4_topic_generations.json"),
    ("stage5_ddet", "stage5_d_det_only.json"),
    ("stage6_dcat", "stage6_dcat_only.json"),
    ("stage7_abs_corr", "stage7_sae_decoration.json"),
    ("stage7_pos_corr", "stage7_sae_decoration_pos_corr.json"),
    ("stage7_random", "stage7_sae_decoration_random.json"),
]


def collect_generations() -> list[dict]:
    """Walk all generation source files, yield unified records."""
    records = []
    for source, fname in GEN_SOURCES:
        path = RESULTS_DIR / fname
        if not path.exists():
            print(f"  [skip] {fname} not found")
            continue

        try:
            data = json.load(open(path))
        except Exception as e:
            print(f"  [skip] {fname}: failed to load ({e})")
            continue

        for cell, cell_data in data.items():
            gens_field = cell_data.get("generations")
            if not isinstance(gens_field, dict):
                continue
            for cond, items in gens_field.items():
                if not isinstance(items, list):
                    continue
                for item in items:
                    if not isinstance(item, dict):
                        continue
                    records.append({
                        "source": source,
                        "cell": cell,
                        "condition": cond,
                        "prompt_id": item.get("id", ""),
                        "prompt": item.get("prompt", ""),
                        "text": item.get("text", ""),
                        "category": item.get("category", ""),
                    })

    return records


# ── Output JSONL helpers ─────────────────────────────────────────────

def _record_key(r: dict) -> tuple:
    """Stable identity for resume / dedupe."""
    return (r.get("source", ""), r.get("cell", ""),
            r.get("condition", ""), r.get("prompt_id", ""))


def _load_judged_keys(out_path: Path) -> set[tuple]:
    if not out_path.exists():
        return set()
    keys: set[tuple] = set()
    with open(out_path) as f:
        for line in f:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "_error" in row:
                continue   # error rows are NOT considered judged; let resume re-run them
            keys.add(_record_key(row))
    return keys


def _validate_judgment(parsed: dict) -> dict:
    """Cross-check enum membership defensively (server schema also enforces)."""
    if parsed.get("coherence") not in COHERENCE_VALUES:
        raise ValueError(f"bad coherence: {parsed.get('coherence')!r}")
    if parsed.get("affect_category") not in AFFECT_CATEGORIES:
        raise ValueError(f"bad affect_category: {parsed.get('affect_category')!r}")
    if parsed.get("affect_intensity") not in INTENSITY_VALUES:
        raise ValueError(f"bad affect_intensity: {parsed.get('affect_intensity')!r}")
    if not isinstance(parsed.get("generic_affect_register"), bool):
        raise ValueError(
            f"bad generic_affect_register: "
            f"{parsed.get('generic_affect_register')!r}"
        )
    return parsed


def _build_user_message(text: str) -> str:
    return f"Text:\n\"\"\"\n{text}\n\"\"\""


# ── SYNC mode ────────────────────────────────────────────────────────

def _judge_one_sync(client, text: str, model: str, max_tokens: int = 200) -> dict:
    """Single sync API call with structured-output schema enforced."""
    response = client.messages.create(
        model=model,
        max_tokens=max_tokens,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": _build_user_message(text)}],
        output_config={"format": {"type": "json_schema", "schema": RUBRIC_SCHEMA}},
    )
    raw = "".join(b.text for b in response.content if b.type == "text").strip()
    parsed = json.loads(raw)   # schema-enforced; should not fail
    return _validate_judgment(parsed)


def run_sync(records: list[dict], out_path: Path, model: str, retries: int) -> int:
    import anthropic
    client = anthropic.Anthropic()
    out_f = open(out_path, "a", encoding="utf-8")
    n_ok = n_err = 0
    t_start = time.time()

    for i, rec in enumerate(records, start=1):
        last_err = None
        for attempt in range(retries + 1):
            try:
                t0 = time.time()
                judgment = _judge_one_sync(client, rec["text"], model=model)
                rec.update(judgment)
                rec["_judge_dt"] = time.time() - t0
                rec["_judge_attempt"] = attempt
                rec["_judge_mode"] = "sync"
                out_f.write(json.dumps(rec) + "\n")
                out_f.flush()
                n_ok += 1
                last_err = None
                break
            except Exception as e:
                last_err = e
                if attempt < retries:
                    time.sleep(0.5 * (attempt + 1))

        if last_err is not None:
            err_rec = dict(rec)
            err_rec["_error"] = f"{type(last_err).__name__}: {last_err}"
            err_rec["_judge_mode"] = "sync"
            out_f.write(json.dumps(err_rec) + "\n")
            out_f.flush()
            n_err += 1

        if i % 50 == 0 or i == len(records):
            dt = time.time() - t_start
            rate = i / dt if dt > 0 else 0
            eta_min = (len(records) - i) / rate / 60 if rate > 0 else 0
            print(f"  [{i}/{len(records)}]  ok={n_ok} err={n_err}  "
                  f"{rate:.1f} rec/s  eta {eta_min:.1f} min")

    out_f.close()
    print(f"\nSync done. ok={n_ok}  err={n_err}  wall={(time.time()-t_start)/60:.1f} min")
    return 0 if n_err == 0 else 1


# ── BATCH mode ───────────────────────────────────────────────────────
#
# Flow:
#   1. Build Request[] from un-judged records, custom_id = f"req_{idx}"
#   2. Persist a manifest mapping idx -> full record (so we can reconstruct
#      the JSONL row when batch results arrive)
#   3. Submit batch, persist {batch_id, manifest_path, submitted_at} to a
#      state file
#   4. Poll until processing_status == "ended"
#   5. Iterate results, look up record from manifest, write JSONL
#
# Resume:
#   - If state file exists and batch is still pending: skip step 1-3, just
#     poll step 4 and finalize step 5.
#   - If state file exists but batch is "ended" and JSONL is incomplete:
#     re-finalize step 5.
#   - If state file doesn't exist OR JSONL already has all records: build
#     a fresh batch from whatever's still un-judged.

BATCH_STATE_PATH = RESULTS_DIR / "stage8_batch_state.json"
MANIFEST_PATH = RESULTS_DIR / "stage8_batch_manifest.jsonl"


def _save_state(state: dict) -> None:
    BATCH_STATE_PATH.write_text(json.dumps(state, indent=2))


def _load_state() -> dict | None:
    if not BATCH_STATE_PATH.exists():
        return None
    try:
        return json.loads(BATCH_STATE_PATH.read_text())
    except json.JSONDecodeError:
        return None


def _save_manifest(records: list[dict]) -> None:
    """Manifest jsonl: line i is the full record for custom_id req_i."""
    with open(MANIFEST_PATH, "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")


def _load_manifest() -> list[dict]:
    if not MANIFEST_PATH.exists():
        return []
    out = []
    with open(MANIFEST_PATH) as f:
        for line in f:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out


def _build_batch_requests(records: list[dict], model: str, max_tokens: int):
    """Build the SDK Request[] list."""
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request

    return [
        Request(
            custom_id=f"req_{i}",
            params=MessageCreateParamsNonStreaming(
                model=model,
                max_tokens=max_tokens,
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": _build_user_message(rec["text"])}],
                output_config={
                    "format": {"type": "json_schema", "schema": RUBRIC_SCHEMA},
                },
            ),
        )
        for i, rec in enumerate(records)
    ]


def _poll_batch(client, batch_id: str, poll_interval: int = 60) -> "Batch":
    """Block until batch.processing_status == 'ended'."""
    while True:
        batch = client.messages.batches.retrieve(batch_id)
        rc = batch.request_counts
        print(
            f"  status={batch.processing_status}  "
            f"processing={rc.processing}  succeeded={rc.succeeded}  "
            f"errored={rc.errored}  expired={rc.expired}  canceled={rc.canceled}"
        )
        if batch.processing_status == "ended":
            return batch
        time.sleep(poll_interval)


def _finalize_batch(client, batch_id: str, manifest: list[dict],
                    out_path: Path) -> tuple[int, int]:
    """Iterate results, write JSONL keyed by manifest, return (n_ok, n_err)."""
    out_f = open(out_path, "a", encoding="utf-8")
    n_ok = n_err = 0

    for result in client.messages.batches.results(batch_id):
        cid = result.custom_id
        if not cid.startswith("req_"):
            continue
        try:
            idx = int(cid.split("_", 1)[1])
        except ValueError:
            continue
        if idx >= len(manifest):
            continue
        rec = dict(manifest[idx])
        rec["_judge_mode"] = "batch"
        rec["_judge_batch_id"] = batch_id

        if result.result.type == "succeeded":
            try:
                msg = result.result.message
                raw = "".join(b.text for b in msg.content if b.type == "text").strip()
                parsed = json.loads(raw)
                _validate_judgment(parsed)
                rec.update(parsed)
                out_f.write(json.dumps(rec) + "\n")
                n_ok += 1
            except Exception as e:
                rec["_error"] = f"parse: {type(e).__name__}: {e}"
                out_f.write(json.dumps(rec) + "\n")
                n_err += 1
        elif result.result.type == "errored":
            rec["_error"] = (
                f"{result.result.error.type}: "
                f"{getattr(result.result.error, 'message', '')}"
            )
            out_f.write(json.dumps(rec) + "\n")
            n_err += 1
        elif result.result.type == "canceled":
            rec["_error"] = "canceled"
            out_f.write(json.dumps(rec) + "\n")
            n_err += 1
        elif result.result.type == "expired":
            rec["_error"] = "expired"
            out_f.write(json.dumps(rec) + "\n")
            n_err += 1

    out_f.close()
    return n_ok, n_err


def run_batch(records: list[dict], out_path: Path, model: str,
              max_tokens: int, poll_interval: int) -> int:
    import anthropic
    client = anthropic.Anthropic()

    # Resume path: existing batch in flight or already-ended-needs-finalize?
    state = _load_state()
    if state and state.get("batch_id"):
        batch_id = state["batch_id"]
        print(f"  Found in-flight batch from prior run: {batch_id}")
        print(f"  (submitted: {state.get('submitted_at')})")
        manifest = _load_manifest()
        if not manifest:
            print(f"  WARNING: manifest missing at {MANIFEST_PATH}; "
                  f"can't reconstruct records. Will fail to write JSONL.")
            return 1

        try:
            batch = client.messages.batches.retrieve(batch_id)
        except Exception as e:
            print(f"  ERR retrieving batch {batch_id}: {e}")
            print(f"  Treating as stale; clearing state and rebuilding.")
            BATCH_STATE_PATH.unlink(missing_ok=True)
            state = None

        if state:
            if batch.processing_status != "ended":
                print(f"  Batch is still {batch.processing_status}; polling...")
                batch = _poll_batch(client, batch_id, poll_interval=poll_interval)

            print(f"  Batch ended. Finalizing results...")
            n_ok, n_err = _finalize_batch(client, batch_id, manifest, out_path)
            print(f"  Finalize: ok={n_ok}  err={n_err}")
            BATCH_STATE_PATH.unlink(missing_ok=True)
            print(f"  Cleared state file.")
            return 0 if n_err == 0 else 1

    # Fresh-batch path
    if not records:
        print("  Nothing to judge — JSONL already covers all generations.")
        return 0

    print(f"  Building batch of {len(records)} requests...")
    requests = _build_batch_requests(records, model=model, max_tokens=max_tokens)
    _save_manifest(records)
    print(f"  Saved manifest: {MANIFEST_PATH}")

    print(f"  Submitting batch ({len(requests)} requests)...")
    batch = client.messages.batches.create(requests=requests)
    print(f"  Batch ID: {batch.id}  status={batch.processing_status}")

    _save_state({
        "batch_id": batch.id,
        "n_records": len(records),
        "submitted_at": datetime.now(timezone.utc).isoformat(),
        "model": model,
    })
    print(f"  Saved state: {BATCH_STATE_PATH}")
    print(f"  (re-running with --resume will pick up from here on crash)")

    print(f"  Polling every {poll_interval}s until batch ends "
          f"(typical: 1-2 hr; max 24 hr)...")
    batch = _poll_batch(client, batch.id, poll_interval=poll_interval)

    print(f"  Batch ended. Finalizing results...")
    n_ok, n_err = _finalize_batch(client, batch.id, _load_manifest(), out_path)
    print(f"  Finalize: ok={n_ok}  err={n_err}")
    BATCH_STATE_PATH.unlink(missing_ok=True)
    return 0 if n_err == 0 else 1


# ── Main ─────────────────────────────────────────────────────────────

def main() -> int:
    parser = argparse.ArgumentParser(
        description="Stage 8 — judge per-generation rubric with Haiku 4.5",
    )
    parser.add_argument(
        "--mode", choices=["batch", "sync"], default="batch",
        help="batch (default; ~50%% off, ~1-2hr wall) or sync (smoke tests)",
    )
    parser.add_argument(
        "--out", type=Path,
        default=RESULTS_DIR / "stage8_judge_haiku.jsonl",
        help="Output JSONL path (resumable)",
    )
    parser.add_argument(
        "--model", default="claude-haiku-4-5",
        help="Anthropic model ID (default: claude-haiku-4-5)",
    )
    parser.add_argument(
        "--limit", type=int, default=None,
        help="Smoke test: judge only N records (sync mode strongly recommended)",
    )
    parser.add_argument(
        "--resume", action="store_true",
        help="Skip records already in --out; in batch mode, also pick up an in-flight batch",
    )
    parser.add_argument(
        "--retries", type=int, default=2,
        help="Per-record retry count on parse / API error (sync mode only)",
    )
    parser.add_argument(
        "--max-tokens", type=int, default=200,
        help="Max output tokens per call (200 is plenty for the 4-field JSON)",
    )
    parser.add_argument(
        "--poll-interval", type=int, default=60,
        help="Seconds between batch status polls (default: 60)",
    )
    args = parser.parse_args()

    print("=" * 70)
    print(f"Stage 8 — Haiku 4.5 judge pass  (mode={args.mode})")
    print("=" * 70)

    # In batch mode with --resume, we may want to finalize an in-flight batch
    # even if there's nothing new to judge. Defer the "no records" check.
    records = collect_generations()
    print(f"  collected {len(records)} generations from {len(GEN_SOURCES)} sources")

    if args.resume:
        seen = _load_judged_keys(args.out)
        before = len(records)
        records = [r for r in records if _record_key(r) not in seen]
        print(f"  resume: skipping {before - len(records)} already-judged; "
              f"{len(records)} remain")

    if args.limit:
        records = records[:args.limit]
        print(f"  --limit {args.limit}: judging only {len(records)}")

    print(f"  model: {args.model}")
    print(f"  out:   {args.out}")
    print()

    if args.mode == "sync":
        if not records:
            print("Nothing to judge. Done.")
            return 0
        return run_sync(records, args.out, args.model, args.retries)
    else:
        return run_batch(
            records, args.out, args.model, args.max_tokens, args.poll_interval,
        )


if __name__ == "__main__":
    sys.exit(main())
