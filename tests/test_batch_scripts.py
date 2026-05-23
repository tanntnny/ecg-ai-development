from __future__ import annotations

from pathlib import Path
import subprocess


PROJECT_ROOT = Path(__file__).resolve().parents[1]
BATCH_DIR = PROJECT_ROOT / "scripts" / "batch"


def test_all_batch_scripts_start_with_shebang() -> None:
    for script_path in sorted(BATCH_DIR.glob("*.sh")):
        first_line = script_path.read_text(encoding="utf-8").splitlines()[0]
        assert first_line.startswith("#!"), f"{script_path} must start with a shebang for shell execution."


def test_slurm_batch_scripts_have_sbatch_directives() -> None:
    for script_name in (
        "prepare_ecg_digitiser_data.sh",
        "train_ecg_digitiser.sh",
        "infer_ecg_digitiser_batch.sh",
        "infer_ecg_digitiser_hybrid.sh",
        "create_extracted_ecg_v2.sh",
        "finetune_ecg_digitiser_v2.sh",
    ):
        script_path = BATCH_DIR / script_name
        lines = script_path.read_text(encoding="utf-8").splitlines()
        assert lines[0] == "#!/usr/bin/env bash"
        assert any(line.startswith("#SBATCH") for line in lines[1:])


def test_batch_scripts_pass_bash_syntax_check() -> None:
    for script_path in sorted(BATCH_DIR.glob("*.sh")):
        subprocess.run(["bash", "-n", str(script_path)], check=True)


def test_prepare_batch_script_checks_for_generator_dir() -> None:
    script_path = BATCH_DIR / "prepare_ecg_digitiser_data.sh"
    script_text = script_path.read_text(encoding="utf-8")

    assert "#SBATCH --cpus-per-task=64" in script_text
    assert "external/ECG-Digitiser/ecg-image-generator" in script_text
    assert "git submodule update --init --recursive" in script_text
    assert "src/check_ecg_digitiser_prepare_env.py" in script_text
    assert 'ECG_DIGITISER_GENERATOR_PARALLEL="${ECG_DIGITISER_GENERATOR_PARALLEL:-1}"' in script_text
    assert 'ECG_DIGITISER_GENERATOR_WORKERS="${ECG_DIGITISER_GENERATOR_WORKERS:-${SLURM_CPUS_PER_TASK:-64}}"' in script_text
    assert 'ECG_DIGITISER_DENSIFY_WORKERS="${ECG_DIGITISER_DENSIFY_WORKERS:-8}"' in script_text
    assert 'ECG_DIGITISER_NNUNET_WORKERS="${ECG_DIGITISER_NNUNET_WORKERS:-8}"' in script_text
    assert 'ECG_DIGITISER_RESUME="${ECG_DIGITISER_RESUME:-1}"' in script_text


def test_infer_batch_script_runs_new_preflight_and_entrypoint() -> None:
    script_path = BATCH_DIR / "infer_ecg_digitiser_batch.sh"
    script_text = script_path.read_text(encoding="utf-8")

    assert "#SBATCH --gpus-per-node=1" in script_text
    assert "src/check_ecg_digitiser_infer_env.py" in script_text
    assert "src/inference.py ecg_digitiser_batch" in script_text


def test_hybrid_infer_batch_script_runs_new_preflight_and_entrypoint() -> None:
    script_path = BATCH_DIR / "infer_ecg_digitiser_hybrid.sh"
    script_text = script_path.read_text(encoding="utf-8")

    assert "#SBATCH --gpus-per-node=1" in script_text
    assert "src/check_ecg_digitiser_hybrid_env.py" in script_text
    assert "src/inference.py ecg_digitiser_hybrid" in script_text


def test_create_extracted_ecg_v2_batch_script_runs_notebook_runner() -> None:
    script_path = BATCH_DIR / "create_extracted_ecg_v2.sh"
    script_text = script_path.read_text(encoding="utf-8")

    assert "#SBATCH --cpus-per-task=16" in script_text
    assert "src/check_extract_ecg_v2_env.py" in script_text
    assert "src/run_extract_ecg_v2_notebook.py" in script_text
    assert 'EXTRACT_ECG_V2_MAX_WORKERS="${EXTRACT_ECG_V2_MAX_WORKERS:-${SLURM_CPUS_PER_TASK:-16}}"' in script_text


def test_finetune_ecg_digitiser_v2_batch_script_runs_preflight_and_runner() -> None:
    script_path = BATCH_DIR / "finetune_ecg_digitiser_v2.sh"
    script_text = script_path.read_text(encoding="utf-8")

    assert "#SBATCH --gpus-per-node=1" in script_text
    assert 'FINETUNE_PRESET_PATH:=' in script_text
    assert 'Using legacy PRESET_PATH for finetune preset override' in script_text
    assert 'Ignoring inherited PRESET_PATH in favor of FINETUNE_PRESET_PATH' in script_text
    assert 'Using preset: $PRESET_PATH' in script_text
    assert "src/check_ecg_digitiser_finetune_v2_env.py" in script_text
    assert "src/run_finetune_ecg_digitiser_v2.py" in script_text


def test_gitmodules_tracks_ecg_digitiser_submodule() -> None:
    gitmodules_path = PROJECT_ROOT / ".gitmodules"
    gitmodules_text = gitmodules_path.read_text(encoding="utf-8")

    assert '[submodule "external/ECG-Digitiser"]' in gitmodules_text
    assert "path = external/ECG-Digitiser" in gitmodules_text
    assert "url = https://github.com/felixkrones/ECG-Digitiser.git" in gitmodules_text
