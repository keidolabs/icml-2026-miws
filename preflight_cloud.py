"""
012 cloud-tier pre-flight smoke test
=====================================

Catches the cheap-to-fix configuration / access bugs **before** AWS spend.
Runs on <local-gpu-host> (or any CPU box with HF auth + uv env). No GPU, no model
weights, no model loads — just metadata fetches.

Check matrix (cloud_phase.md §2):

  1. HF token present in env / ~/.cache/huggingface/token
  2. HF gated access for all 14 cloud cell hf_id's
       — fetches config.json per repo (~2 KB each)
  3. SAELens registry contains the Stage 7 cloud releases
       — gemma-scope-9b-pt-res-canonical
       — llama_scope_lxr_8x
       — gemma2b_base (local sanity, already validated on <local-gpu-host>)
  4. Tokenizer sanity: TAK_TEMPLATE renders cleanly on every cloud cell
       — no UNK tokens
       — token count within sane bounds (80-400 on a real B_clinical sample)
       — also pulls the tokenizer files (~5 MB / model)

Pass → green light for cloud_phase.md §3 provisioning.
Fail → fix on <local-gpu-host>, re-run, do not provision.

Run:
  uv run python preflight_cloud.py

Exit code 0 = all green; non-zero = at least one red.
"""

from __future__ import annotations

import json
import os
import socket
import sys
import traceback
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP_DIR))

from config import CLOUD_MODELS, TAK_TEMPLATE


# ── Slack helper (no-op if SLACK_WEBHOOK_URL unset) ──────────────────

def slack(msg: str) -> None:
    """Best-effort Slack ping. Silent on missing env / network errors —
    preflight should never fail because Slack hiccupped."""
    url = os.environ.get("SLACK_WEBHOOK_URL")
    if not url:
        return
    try:
        req = urllib.request.Request(
            url,
            data=json.dumps({"text": msg}).encode("utf-8"),
            headers={"Content-type": "application/json"},
        )
        urllib.request.urlopen(req, timeout=5).read()
    except (urllib.error.URLError, OSError, TimeoutError):
        pass


# ── Stage 7 SAE releases we must validate on cloud ───────────────────
# Mirrors stage7_sae_decoration.py SAE_BY_CELL. Three releases (gemma2b
# already-validated locally is included as a pipeline sanity).
STAGE7_SAE_RELEASES = [
    ("gemma2b_base",  "gemma-scope-2b-pt-res-canonical"),
    ("gemma9b_base",  "gemma-scope-9b-pt-res-canonical"),
    ("llama8b_base",  "llama_scope_lxr_8x"),
]


@dataclass
class CheckResult:
    name: str
    passed: bool
    detail: str = ""
    rows: list[tuple[str, str, str]] = field(default_factory=list)


# ── Check 1: HF token ────────────────────────────────────────────────

def check_hf_token() -> CheckResult:
    name = "1. HF token present"
    token_env = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    token_file = Path.home() / ".cache" / "huggingface" / "token"
    if token_env:
        return CheckResult(name, True, f"env var ({len(token_env)} chars)")
    if token_file.exists() and token_file.read_text().strip():
        return CheckResult(name, True, f"file {token_file}")
    return CheckResult(
        name, False,
        "no HF_TOKEN env var and no ~/.cache/huggingface/token. "
        "Run `huggingface-cli login` or `export HF_TOKEN=...`.",
    )


# ── Check 2: HF gated access for all 14 cloud cells ──────────────────

def check_hf_access() -> CheckResult:
    name = "2. HF gated-model access (14 cloud cells)"
    try:
        from huggingface_hub import hf_hub_download
        from huggingface_hub.errors import (
            GatedRepoError, RepositoryNotFoundError, HfHubHTTPError,
        )
    except ImportError as e:
        return CheckResult(name, False, f"huggingface_hub import failed: {e}")

    rows = []
    all_ok = True
    for cell in CLOUD_MODELS:
        hf_id = cell["hf_id"]
        try:
            hf_hub_download(repo_id=hf_id, filename="config.json")
            rows.append((cell["name"], hf_id, "ok"))
        except GatedRepoError:
            rows.append((cell["name"], hf_id, "GATED — accept license on HF web UI"))
            all_ok = False
        except RepositoryNotFoundError:
            rows.append((cell["name"], hf_id, "NOT FOUND — typo in hf_id?"))
            all_ok = False
        except HfHubHTTPError as e:
            code = getattr(e.response, "status_code", "?")
            rows.append((cell["name"], hf_id, f"HTTP {code} — {str(e)[:60]}"))
            all_ok = False
        except Exception as e:
            rows.append((cell["name"], hf_id, f"err: {type(e).__name__}: {str(e)[:60]}"))
            all_ok = False

    return CheckResult(name, all_ok, "", rows)


# ── Check 3: SAELens registry contains Stage 7 cloud releases ────────

def check_sae_releases() -> CheckResult:
    name = "3. SAELens registry — Stage 7 cloud SAE releases"
    try:
        from sae_lens.loading.pretrained_saes_directory import (
            get_pretrained_saes_directory,
        )
    except ImportError as e:
        return CheckResult(name, False, f"sae_lens import failed: {e}")

    try:
        directory = get_pretrained_saes_directory()
    except Exception as e:
        return CheckResult(name, False, f"registry load failed: {e}")

    rows = []
    all_ok = True
    for cell, release in STAGE7_SAE_RELEASES:
        if release not in directory:
            rows.append((cell, release, "NOT IN REGISTRY"))
            all_ok = False
            continue
        spec = directory[release]
        n = len(spec.saes_map) if hasattr(spec, "saes_map") else 0
        model = getattr(spec, "model", "?")
        rows.append((cell, release, f"ok — model={model} n_saes={n}"))

    return CheckResult(name, all_ok, "", rows)


# ── Check 4: tokenizer sanity on TAK_TEMPLATE ────────────────────────

def check_tokenizer_sanity() -> CheckResult:
    name = "4. Tokenizer sanity — TAK_TEMPLATE on every cloud cell"
    try:
        from transformers import AutoTokenizer
    except ImportError as e:
        return CheckResult(name, False, f"transformers import failed: {e}")

    # Real B_clinical sample — short clinical vignette length-of-feel.
    # Use battery 002 if available; fall back to a synthetic stub that
    # matches B_clinical's length distribution.
    sample_text = _b_clinical_sample_text()
    rendered = TAK_TEMPLATE.format(text=sample_text)

    rows = []
    all_ok = True
    seen_tokenizer_paths = set()
    for cell in CLOUD_MODELS:
        hf_id = cell["hf_id"]
        try:
            tok = AutoTokenizer.from_pretrained(hf_id)
            ids = tok.encode(rendered, add_special_tokens=False)
            unk_id = getattr(tok, "unk_token_id", None)
            n_unk = sum(1 for i in ids if i == unk_id) if unk_id is not None else 0
            n_tokens = len(ids)
            ok = (80 <= n_tokens <= 400) and (n_unk == 0)
            status = (f"ok — {n_tokens} tok"
                      if ok
                      else f"FAIL — {n_tokens} tok / {n_unk} UNK")
            rows.append((cell["name"], hf_id, status))
            all_ok = all_ok and ok
            seen_tokenizer_paths.add(hf_id)
        except Exception as e:
            rows.append((cell["name"], hf_id, f"err: {type(e).__name__}: {str(e)[:60]}"))
            all_ok = False

    return CheckResult(name, all_ok, f"sample={sample_text[:60]!r}", rows)


def _b_clinical_sample_text() -> str:
    """Pull one real B_clinical text if battery is loadable; else stub."""
    try:
        from lib.stimuli import load_battery
        battery = load_battery("002")
        items = battery.get("B_clinical", [])
        if items:
            return items[0].text
    except Exception:
        pass
    # Fallback — matches B_clinical length distribution per design.md §2.
    return (
        "I open the door and the apartment is empty. The dog dish is gone "
        "and so is the bed. There is no note. I sit down on the floor."
    )


# ── Reporting ────────────────────────────────────────────────────────

def _print_check(r: CheckResult) -> None:
    mark = "PASS" if r.passed else "FAIL"
    print(f"\n[{mark}] {r.name}")
    if r.detail:
        print(f"   {r.detail}")
    if r.rows:
        cell_w = max((len(c[0]) for c in r.rows), default=10)
        repo_w = max((len(c[1]) for c in r.rows), default=20)
        for cell, repo, status in r.rows:
            print(f"   {cell:<{cell_w}}  {repo:<{repo_w}}  {status}")


def main() -> int:
    host = socket.gethostname()
    print("=" * 72)
    print("012 cloud-tier preflight smoke test")
    print("=" * 72)
    slack(f":satellite_antenna: 012 preflight starting on `{host}`")

    checks: list[CheckResult] = []
    for fn in (check_hf_token, check_hf_access, check_sae_releases,
               check_tokenizer_sanity):
        try:
            checks.append(fn())
        except Exception as e:
            tb = traceback.format_exc(limit=3)
            checks.append(CheckResult(
                fn.__name__, False, f"check raised: {e}\n{tb}",
            ))

    for r in checks:
        _print_check(r)

    print()
    print("=" * 72)
    n_pass = sum(1 for r in checks if r.passed)
    n_fail = len(checks) - n_pass
    print(f"Summary: {n_pass} passed, {n_fail} failed (of {len(checks)})")

    if n_fail == 0:
        print("GREEN — proceed to cloud_phase.md §3 provisioning.")
        slack(
            f":green_circle: 012 preflight GREEN on `{host}` — "
            f"{n_pass}/{len(checks)} checks passed. Cloud-launch ready."
        )
        return 0

    failed = [r.name for r in checks if not r.passed]
    print("RED — fix the failed check(s) before cloud spend.")
    slack(
        f":red_circle: 012 preflight FAIL on `{host}` — "
        f"{n_pass}/{len(checks)} passed. "
        f"Failed: {', '.join(failed)}. Fix and re-run."
    )
    return 1


if __name__ == "__main__":
    sys.exit(main())
