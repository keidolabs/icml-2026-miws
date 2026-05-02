"""
Stimulus loader for the AIPsy-Affect clinical battery.

The battery shipped in this repository is the keyword-free clinical-vignette
subset used by the alexithymia-lesion paper:

  - 192 B_clinical peak-intensity vignettes (`002_set_b_clinical.yaml`)
  - 192 surface-matched neutral controls (`002_set_b_neutral.yaml`)

Stage scripts consume the battery via `lib.stimuli.load_battery("002")`,
which globs `002_*.yaml` and groups stimuli by their `stimulus_set` field.
This module exposes the underlying loader plus two convenience wrappers
for direct use.

Run `uv run python stimuli/loader.py` to print stimulus counts as a sanity
check.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import yaml

STIMULI_DIR = Path(__file__).parent
SETS_DIR = STIMULI_DIR / "sets"


@dataclass
class Stimulus:
    id: str
    text: str
    emotion: str
    intensity: str  # "peak" | "none"
    domain: Optional[int]
    domain_label: str
    stimulus_set: str  # "B_clinical" | "neutral"
    matched_control_id: Optional[str]
    word_count: int
    token_count: Optional[int]  # populated externally with tokenizer
    has_emotion_keyword: Optional[bool]


def _load_yaml_set(filename: str) -> list[Stimulus]:
    path = SETS_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"{path} not found")

    doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    stimulus_set = doc["meta"]["stimulus_set"]
    stimuli = []

    for rec in doc["stimuli"]:
        text = rec["text"]
        if isinstance(text, str):
            text = text.strip()
        s = Stimulus(
            id=rec["id"],
            text=text,
            emotion=rec["emotion"],
            intensity=rec["intensity"],
            domain=rec.get("domain"),
            domain_label=rec.get("domain_label") or "",
            stimulus_set=stimulus_set,
            matched_control_id=rec.get("matched_control_id"),
            word_count=rec.get("word_count") or len(text.split()),
            token_count=None,
            has_emotion_keyword=rec.get("has_emotion_keyword"),
        )
        stimuli.append(s)

    return stimuli


def load_set_b_clinical() -> list[Stimulus]:
    """Set B clinical vignettes, peak intensity (keyword-free). 192 items."""
    return _load_yaml_set("002_set_b_clinical.yaml")


def load_set_b_neutral() -> list[Stimulus]:
    """Set B neutral controls, surface-matched to clinical. 192 items."""
    return _load_yaml_set("002_set_b_neutral.yaml")


if __name__ == "__main__":
    clinical = load_set_b_clinical()
    neutral = load_set_b_neutral()
    print(f"B_clinical: {len(clinical):>3} stimuli")
    print(f"neutral:    {len(neutral):>3} stimuli")
    expected = {"B_clinical": 192, "neutral": 192}
    actual = {"B_clinical": len(clinical), "neutral": len(neutral)}
    if actual != expected:
        print(f"FAIL: expected {expected}, got {actual}", file=sys.stderr)
        sys.exit(1)
    print(f"OK ({sum(actual.values())} stimuli total)")
