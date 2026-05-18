from __future__ import annotations

import argparse
import sys

import rootutils

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.kaggle_submission import KaggleSubmissionError, bundle_notebook_submission, push_bundle


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Bundle and optionally push a Kaggle notebook submission.")
    parser.add_argument(
        "--config",
        required=True,
        help="Path to the Kaggle submission JSON config.",
    )
    parser.add_argument(
        "--bundle-dir",
        help="Override the bundle output directory from the JSON config.",
    )
    parser.add_argument(
        "--bundle-only",
        action="store_true",
        help="Write the Kaggle bundle but skip `kaggle kernels push`.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        bundle_dir = bundle_notebook_submission(args.config, bundle_dir=args.bundle_dir)
        print(f"Prepared Kaggle bundle: {bundle_dir}")
        if args.bundle_only:
            return 0

        completed = push_bundle(bundle_dir)
        if completed.stdout:
            print(completed.stdout)
        if completed.stderr:
            print(completed.stderr, file=sys.stderr)
        if completed.returncode != 0:
            raise KaggleSubmissionError(
                f"`kaggle kernels push` failed with exit code {completed.returncode}."
            )
        return 0
    except (FileNotFoundError, KaggleSubmissionError) as exc:
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
