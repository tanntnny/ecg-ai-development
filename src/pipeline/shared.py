from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd


LEAD_ORDER = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
LEAD_SET = set(LEAD_ORDER)
SEX_MAP = {"M": 0, "F": 1, "MALE": 0, "FEMALE": 1}


def ensure_required_columns(df: pd.DataFrame, required: set[str], source_name: str) -> None:
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{source_name} is missing required columns: {', '.join(sorted(missing))}")


def first_present(rows: pd.DataFrame, column: str) -> Any | None:
    if column not in rows.columns:
        return None
    for value in rows[column]:
        if pd.notna(value) and str(value).strip() != "":
            return value
    return None


def normalize_target_name(target: str) -> str:
    text = str(target).strip().lower()
    if text == "cv":
        return "cv_risk"
    return text


def resolve_path(base_dir: Path, value: str | Path) -> Path:
    path = Path(value).expanduser()
    if path.is_absolute():
        return path.resolve()
    return (base_dir / path).resolve()


def sanitize_name(text: str) -> str:
    return "".join(char if char.isalnum() or char in {"-", "_", "."} else "_" for char in text)
