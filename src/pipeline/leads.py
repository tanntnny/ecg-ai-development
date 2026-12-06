"""The 12 standard ECG leads: order, printed-page layout, and debug colours."""

from __future__ import annotations



LEAD_ORDER = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]


DEFAULT_LEAD_ROWS = [
    ["I", "aVR", "V1", "V4"],
    ["II", "aVL", "V2", "V5"],
    ["III", "aVF", "V3", "V6"],
]


LEAD_COLORS = {
    "I": (255, 80, 80),
    "II": (80, 200, 80),
    "III": (80, 140, 255),
    "aVR": (230, 170, 60),
    "aVL": (160, 90, 230),
    "aVF": (70, 210, 210),
    "V1": (255, 120, 30),
    "V2": (255, 60, 140),
    "V3": (80, 220, 140),
    "V4": (40, 180, 255),
    "V5": (200, 120, 255),
    "V6": (120, 180, 60),
}
