"""Run every figure-build script in this directory.

Idempotent. Re-run before tex-compile to verify nothing has drifted.

Usage:
  uv run python paper-figures/build_all.py
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

SCRIPTS = [
    "build_fig1_three_panel.py",
    "build_fig2_gemma2b_it.py",
    "build_fig3_converging.py",
    # build_fig4_two_classes.py — out of scope for the body paper; keep the
    # script around for reference but don't regenerate by default.
]


def main() -> int:
    for s in SCRIPTS:
        path = HERE / s
        print(f"\n── {s} ──")
        result = subprocess.run(
            [sys.executable, str(path)],
            cwd=HERE.parent,
            capture_output=True, text=True,
        )
        if result.returncode != 0:
            print(result.stderr, file=sys.stderr)
            return result.returncode
        # Strip out font-fallback warnings; print only the meaningful summary
        for line in result.stdout.splitlines():
            print(f"  {line}")
        for line in result.stderr.splitlines():
            if "missing from font" in line or "does not support" in line:
                continue
            if line.strip():
                print(f"  ! {line}", file=sys.stderr)

    outputs = sorted(HERE.glob("fig*.pdf")) + sorted(HERE.glob("fig*.png"))
    print(f"\n── {len(outputs)} figure files ──")
    for p in outputs:
        kb = p.stat().st_size / 1024
        print(f"  {p.name}  ({kb:.0f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
