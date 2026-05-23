from __future__ import annotations

import sys
from pathlib import Path

import rootutils

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)


def main() -> None:
    """Dispatch repo-native inference entrypoints."""
    if len(sys.argv) > 1 and sys.argv[1] == "ecg_digitiser_batch":
        from src.inferences.ecg_digitiser_batch import main as ecg_digitiser_batch_main

        sys.argv = [sys.argv[0], *sys.argv[2:]]
        ecg_digitiser_batch_main()
        return
    if len(sys.argv) > 1 and sys.argv[1] == "ecg_digitiser_hybrid":
        from src.inferences.ecg_digitiser_hybrid import main as ecg_digitiser_hybrid_main

        sys.argv = [sys.argv[0], *sys.argv[2:]]
        ecg_digitiser_hybrid_main()
        return

    raise SystemExit(
        "Unknown inference task. Supported tasks: ecg_digitiser_batch, ecg_digitiser_hybrid"
    )


if __name__ == "__main__":
    main()
