from __future__ import annotations

from types import SimpleNamespace

import main
import pytest


def _cfg() -> SimpleNamespace:
    return SimpleNamespace(
        id="risk-train-smoke",
        engine="lightning",
        data=SimpleNamespace(name="ecg_digitiser"),
        train=SimpleNamespace(enabled=True),
        prepare=SimpleNamespace(enabled=True),
        runtime=SimpleNamespace(preset_path="conf/presets/ecg-digitiser-risk-train-smoke.yaml"),
    )


def test_run_train_fails_when_artifacts_are_missing(monkeypatch) -> None:
    calls: list[str] = []

    class FakeDataModule:
        @staticmethod
        def artifacts_ready(cfg) -> bool:
            _ = cfg
            return False

        @staticmethod
        def prepare_data(cfg) -> None:
            _ = cfg
            calls.append("prepare")

    class FakeEngine:
        @staticmethod
        def train(cfg) -> None:
            _ = cfg
            calls.append("train")

    monkeypatch.setattr(main, "resolve_data_module", lambda name: FakeDataModule)
    monkeypatch.setattr(main, "resolve_engine", lambda name: FakeEngine)

    with pytest.raises(FileNotFoundError, match="Train does not run prepare automatically"):
        main.run_train(_cfg())

    assert calls == []


def test_run_train_skips_prepare_when_artifacts_exist(monkeypatch) -> None:
    calls: list[str] = []

    class FakeDataModule:
        @staticmethod
        def artifacts_ready(cfg) -> bool:
            _ = cfg
            return True

        @staticmethod
        def prepare_data(cfg) -> None:
            _ = cfg
            calls.append("prepare")

    class FakeEngine:
        @staticmethod
        def train(cfg) -> None:
            _ = cfg
            calls.append("train")

    monkeypatch.setattr(main, "resolve_data_module", lambda name: FakeDataModule)
    monkeypatch.setattr(main, "resolve_engine", lambda name: FakeEngine)

    main.run_train(_cfg())

    assert calls == ["train"]


def test_run_train_missing_artifacts_error_includes_prepare_command(monkeypatch) -> None:
    class FakeDataModule:
        @staticmethod
        def artifacts_ready(cfg) -> bool:
            _ = cfg
            return False

    monkeypatch.setattr(main, "resolve_data_module", lambda name: FakeDataModule)

    with pytest.raises(FileNotFoundError) as exc_info:
        main.run_train(_cfg())

    message = str(exc_info.value)
    assert "risk-train-smoke" in message
    assert "python src/main.py prepare --preset conf/presets/ecg-digitiser-risk-train-smoke.yaml" in message
