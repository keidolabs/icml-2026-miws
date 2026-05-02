"""
lib/stimuli.py — Stimulus loading and alignment utilities.

Wraps stimuli/loader.py (Stimulus dataclass). No plotting, no IO.
Caller is responsible for adding REPO_ROOT to sys.path before importing.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np


def _get_stimuli_dir() -> Path:
    """Find stimuli/ directory relative to this file (lib/../stimuli)."""
    return Path(__file__).parent.parent / "stimuli"


def load_battery(construct: str) -> dict[str, list]:
    """
    Load stimulus battery for a given construct prefix.

    Discovers YAML files under stimuli/sets/ matching the construct prefix,
    loads them via stimuli.loader._load_yaml_set, and groups by stimulus_set.

    Args:
        construct: prefix string, e.g. "001" loads 001_*.yaml,
                   "002" loads 002_*.yaml. Use "" to load all.

    Returns:
        dict mapping stimulus_set -> list[Stimulus]
    """
    import sys
    repo_root = str(Path(__file__).parent.parent)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)

    from stimuli.loader import _load_yaml_set  # noqa: PLC0415

    sets_dir = _get_stimuli_dir() / "sets"
    if not sets_dir.exists():
        raise FileNotFoundError(f"stimuli/sets/ not found at {sets_dir}")

    yaml_files = sorted(sets_dir.glob(f"{construct}*.yaml"))
    if not yaml_files:
        raise ValueError(f"No YAML files found for construct prefix '{construct}' in {sets_dir}")

    battery: dict[str, list] = {}
    for yf in yaml_files:
        stimuli = _load_yaml_set(yf.name)
        for s in stimuli:
            battery.setdefault(s.stimulus_set, []).append(s)

    return battery


def texts_and_labels(
    stimuli: list,
    label_field: str = "emotion",
) -> tuple[list[str], np.ndarray]:
    """
    Extract texts and integer-encoded labels from a list of Stimulus objects.

    Args:
        stimuli: list of Stimulus dataclass instances
        label_field: attribute name to use as label (e.g. "emotion", "intensity")

    Returns:
        texts: list of raw text strings
        labels: integer-encoded label array [n_stimuli]
    """
    texts = [s.text for s in stimuli]
    raw_labels = [getattr(s, label_field) for s in stimuli]

    # Encode strings to integers, preserve int labels as-is
    if raw_labels and isinstance(raw_labels[0], str):
        unique_labels = sorted(set(raw_labels))
        label_map = {lab: i for i, lab in enumerate(unique_labels)}
        labels = np.array([label_map[l] for l in raw_labels], dtype=np.int64)
    else:
        labels = np.array(raw_labels, dtype=np.int64)

    return texts, labels


def build_matched_pairs(
    pos: list,
    neg: list,
) -> tuple[list, list]:
    """
    Align positive stimuli with their matched negative controls.

    Uses the matched_control_id field on positive stimuli to find the
    corresponding entry in neg by id. Raises ValueError if any match
    is missing.

    Args:
        pos: list of positive Stimulus objects (must have matched_control_id)
        neg: list of negative/control Stimulus objects

    Returns:
        (pos_aligned, neg_aligned): two lists of equal length, matched by pair
    """
    neg_by_id = {s.id: s for s in neg}

    pos_aligned = []
    neg_aligned = []
    missing = []

    for s in pos:
        if s.matched_control_id is None:
            missing.append(f"{s.id} (matched_control_id is None)")
            continue
        if s.matched_control_id not in neg_by_id:
            missing.append(f"{s.id} -> {s.matched_control_id} (not found in neg)")
            continue
        pos_aligned.append(s)
        neg_aligned.append(neg_by_id[s.matched_control_id])

    if missing:
        raise ValueError(
            f"build_matched_pairs: {len(missing)} unmatched stimuli:\n" +
            "\n".join(missing[:10])
        )

    return pos_aligned, neg_aligned


def format_prompt(text: str, template: Optional[str] = None) -> str:
    """
    Format a stimulus text using a prompt template.

    Args:
        text: raw stimulus text
        template: optional format string with {text} placeholder.
                  If None, returns text unchanged.

    Returns:
        formatted prompt string
    """
    if template is None:
        return text
    return template.format(text=text)
