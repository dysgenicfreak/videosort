"""
Single source of truth for colors used by both UIs (tui.py and cli.py).
Both modules import from here; neither defines its own palette.

Rules:
  - No green. Phosphor cyan is the only positive/active/lit signal.
  - Red is reserved exclusively for destructive/critical/error signal;
    ordinary caution uses dim phosphor instead.
  - One accent color family (phosphor cyan, two brightness levels).
"""
from __future__ import annotations

GROUND = "#05070d"          # near-black navy, never pure #000
PANEL = "#070a13"
LINE = "#1b2236"            # dim divider rule, mostly off
LINE_BRIGHT = "#2c3658"     # divider actively carrying signal
PHOSPHOR = "#5dd2ff"        # active/important/positive accent
PHOSPHOR_DIM = "#3a7fa8"    # dimmed accent for caution, not alarm
ALERT = "#ff4d4d"           # critical/destructive only
ALERT_DIM = "#8a2626"
TEXT = "#d7dbea"            # primary text: pale blue-white, not pure white
TEXT_DIM = "#5b6378"
INVERSE = GROUND

RICH_THEME_STYLES = {
    "brand": f"bold {PHOSPHOR}",
    "accent": f"bold {PHOSPHOR}",
    "choice": f"bold {PHOSPHOR}",
    "muted": f"dim {TEXT_DIM}",
    "good": f"bold {PHOSPHOR}",
    "warn": f"bold {PHOSPHOR_DIM}",
    "bad": f"bold {ALERT}",
    "line": LINE_BRIGHT,
}
