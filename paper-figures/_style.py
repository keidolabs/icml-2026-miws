"""Shared matplotlib style for ICML 2026 MI Workshop figures."""
from __future__ import annotations

import matplotlib as mpl

# Hard ICML constraints
COL_W = 3.25  # single-column width, inches
FULL_W = 6.75  # full-width (figure*), inches
DPI = 300

# ColorBrewer-derived, colourblind-safe (Bang Wong palette + tints)
CLEAN_BG = "#F5F5F5"      # near-white grey
CLEAN_EDGE = "#888888"
RANDOM_BG = "#D9E8F5"     # light blue tint (matched-rank control)
RANDOM_EDGE = "#56B4E9"
AEMO_BG = "#F9DDC4"        # light orange tint (lesion)
AEMO_EDGE = "#E69F00"
TOPIC_BG = "#D7EDD2"       # light green tint (topic-8D)
TOPIC_EDGE = "#009E73"

# Categorical accents (for affect_category badges, scatter markers, etc.)
COL_AEMO = "#D55E00"        # vermillion, lesion
COL_TOPIC = "#009E73"       # bluish-green, topic-8D
COL_RANDOM = "#56B4E9"      # sky blue, matched-rank
COL_CLEAN = "#555555"       # dark grey, baseline
COL_HIGHLIGHT = "#CC79A7"   # reddish purple, hero cells

# Coherence three-bin (ordinal). Single-hue purple sequential — chromatically
# distinct from condition palette (orange/teal/grey) so a stacked coherence
# bar can never be mistaken for a re-encoding of condition. Darker = worse.
COL_BROKEN   = "#54278F"     # dark purple — worst
COL_PARTIAL  = "#9E9AC8"     # mid purple
COL_COHERENT = "#DADAEB"     # light lavender — best


def apply_style() -> None:
    """Apply ICML 2026 paper style to matplotlib globals."""
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.size": 8,
        "axes.titlesize": 8,
        "axes.titleweight": "bold",
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "legend.frameon": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "lines.linewidth": 1.2,
        # ICML wants Type 1 or TrueType (no Type 3)
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })
