from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

import src.evals.ecg_digitiser as eval_module


def test_eval_run_writes_progress_summary(tmp_path: Path, monkeypatch) -> None:
    repo_dir = tmp_path / "external" / "ECG-Digitiser"
    (repo_dir / "src" / "run").mkdir(parents=True)
    (repo_dir / "src" / "run" / "digitize.py").write_text("print('stub')\n", encoding="utf-8")

    input_image_dir = tmp_path / "images"
    input_image_dir.mkdir()
    (input_image_dir / "sample.png").write_bytes(b"png")

    work_dir = tmp_path / "eval"
    run_output_dir = work_dir / "output"

    monkeypatch.setattr(
        eval_module,
        "compute_preflight_table",
        lambda **kwargs: pd.DataFrame(
            [
                {"check": "repo_dir_exists", "ok": True, "value": str(repo_dir), "detail": ""},
                {"check": "nnunet_cli_found", "ok": True, "value": "/usr/bin/nnUNetv2_predict", "detail": ""},
            ]
        ),
    )
    monkeypatch.setattr(eval_module, "find_model_weight_files", lambda model_results_dir: [model_results_dir / "fold_0" / "checkpoint.pth"])
    monkeypatch.setattr(
        eval_module,
        "run_command",
        lambda command, cwd=None: SimpleNamespace(returncode=0, stdout="ok\n", stderr=""),
    )

    def fake_collect_output_inventory(output_dir: Path) -> pd.DataFrame:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "prediction.csv").write_text("lead,x,y\nI,1,2\n", encoding="utf-8")
        return pd.DataFrame(
            [
                {
                    "relative_path": "prediction.csv",
                    "suffix": ".csv",
                    "size_bytes": 16,
                    "absolute_path": str((output_dir / "prediction.csv").resolve()),
                }
            ]
        )

    monkeypatch.setattr(eval_module, "collect_output_inventory", fake_collect_output_inventory)

    cfg = {
        "repo_dir": str(repo_dir),
        "input_image_dir": str(input_image_dir),
        "work_dir": str(work_dir),
        "model_dir": str(tmp_path / "model"),
        "allow_failures": True,
        "verbose": True,
    }

    eval_module.run(cfg, preset_path=tmp_path / "preset.toml")

    progress = json.loads((work_dir / "progress.json").read_text(encoding="utf-8"))
    summary = json.loads((work_dir / "run_summary.json").read_text(encoding="utf-8"))
    assert progress["status"] == "completed"
    assert [stage["name"] for stage in progress["stages"]] == [
        "collect_input_inventory",
        "preflight",
        "stage_selected_inputs",
        "run_inference",
        "collect_output_inventory",
        "write_summary",
    ]
    assert summary["output_files"] == 1
    assert run_output_dir.is_dir()
