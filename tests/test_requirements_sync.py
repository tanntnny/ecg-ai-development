from __future__ import annotations

import re
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ROOT_REQUIREMENTS = PROJECT_ROOT / "requirements.txt"
DIGITISER_REQUIREMENTS = PROJECT_ROOT / "external" / "ECG-Digitiser" / "requirements.txt"


def _canonicalize(name: str) -> str:
    normalized = name.strip().lower().replace("_", "-")
    aliases = {
        "pyyaml": "pyyaml",
        "opencv-python": "opencv-python-headless",
    }
    return aliases.get(normalized, normalized)


def _requirement_names(path: Path) -> set[str]:
    names: set[str] = set()
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        line = line.split("#", 1)[0].strip()
        line = line.split(";", 1)[0].strip()
        match = re.match(r"([A-Za-z0-9_.-]+)", line)
        if match:
            names.add(_canonicalize(match.group(1)))
    return names


def test_root_requirements_cover_upstream_digitiser_requirements() -> None:
    root_names = _requirement_names(ROOT_REQUIREMENTS)
    digitiser_names = _requirement_names(DIGITISER_REQUIREMENTS)

    missing = sorted(digitiser_names - root_names)
    assert missing == []
