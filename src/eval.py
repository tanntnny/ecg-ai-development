from __future__ import annotations

import sys
from pathlib import Path

import rootutils

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)


def evaluate(*args, **kwargs):
    from src.evals.checkpoint import evaluate as checkpoint_evaluate

    return checkpoint_evaluate(*args, **kwargs)


def main() -> None:
    """Dispatch between legacy checkpoint evaluation and preset-driven eval tasks."""
    if len(sys.argv) > 1 and sys.argv[1] == "ecg_digitiser":
        from src.evals.ecg_digitiser import main as ecg_digitiser_main

        sys.argv = [sys.argv[0], *sys.argv[2:]]
        ecg_digitiser_main()
        return

    from src.evals.checkpoint import main as checkpoint_main

    checkpoint_main()


if __name__ == "__main__":
    main()
