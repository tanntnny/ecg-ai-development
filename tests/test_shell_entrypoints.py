from __future__ import annotations

from pathlib import Path
import subprocess


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_install_project_requirements_script_has_shebang_and_passes_bash_n() -> None:
    script_path = PROJECT_ROOT / "scripts" / "install_project_requirements.sh"
    first_line = script_path.read_text(encoding="utf-8").splitlines()[0]
    assert first_line == "#!/usr/bin/env bash"
    subprocess.run(["bash", "-n", str(script_path)], check=True)


def test_check_prepare_env_script_has_shebang_and_passes_bash_n() -> None:
    script_path = PROJECT_ROOT / "scripts" / "check_ecg_digitiser_prepare_env.sh"
    first_line = script_path.read_text(encoding="utf-8").splitlines()[0]
    assert first_line == "#!/usr/bin/env bash"
    subprocess.run(["bash", "-n", str(script_path)], check=True)


def test_check_train_env_script_has_shebang_and_passes_bash_n() -> None:
    script_path = PROJECT_ROOT / "scripts" / "check_ecg_digitiser_train_env.sh"
    first_line = script_path.read_text(encoding="utf-8").splitlines()[0]
    assert first_line == "#!/usr/bin/env bash"
    subprocess.run(["bash", "-n", str(script_path)], check=True)


def test_check_infer_env_script_has_shebang_and_passes_bash_n() -> None:
    script_path = PROJECT_ROOT / "scripts" / "check_ecg_digitiser_infer_env.sh"
    first_line = script_path.read_text(encoding="utf-8").splitlines()[0]
    assert first_line == "#!/usr/bin/env bash"
    subprocess.run(["bash", "-n", str(script_path)], check=True)


def test_check_hybrid_infer_env_script_has_shebang_and_passes_bash_n() -> None:
    script_path = PROJECT_ROOT / "scripts" / "check_ecg_digitiser_hybrid_env.sh"
    first_line = script_path.read_text(encoding="utf-8").splitlines()[0]
    assert first_line == "#!/usr/bin/env bash"
    subprocess.run(["bash", "-n", str(script_path)], check=True)


def test_check_extract_ecg_v2_env_script_has_shebang_and_passes_bash_n() -> None:
    script_path = PROJECT_ROOT / "scripts" / "check_extract_ecg_v2_env.sh"
    first_line = script_path.read_text(encoding="utf-8").splitlines()[0]
    assert first_line == "#!/usr/bin/env bash"
    subprocess.run(["bash", "-n", str(script_path)], check=True)


def test_check_finetune_v2_env_script_has_shebang_and_passes_bash_n() -> None:
    script_path = PROJECT_ROOT / "scripts" / "check_ecg_digitiser_finetune_v2_env.sh"
    first_line = script_path.read_text(encoding="utf-8").splitlines()[0]
    assert first_line == "#!/usr/bin/env bash"
    subprocess.run(["bash", "-n", str(script_path)], check=True)
