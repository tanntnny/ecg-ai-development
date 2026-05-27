from __future__ import annotations

from types import SimpleNamespace

import main


def _cfg() -> SimpleNamespace:
    return SimpleNamespace(
        id="risk-train-smoke",
        engine="lightning",
        data=SimpleNamespace(name="ecg_digitiser"),
        train=SimpleNamespace(enabled=True),
        prepare=SimpleNamespace(enabled=True),
    )


def test_run_train_prepares_missing_artifacts(monkeypatch) -> None:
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

    main.run_train(_cfg())

    assert calls == ["prepare", "train"]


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
