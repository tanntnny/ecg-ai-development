from __future__ import annotations

from data import resolve_data_module
from engines import resolve_engine
from models import resolve_model_module


def test_hyphenated_component_names_resolve_to_flat_modules() -> None:
    assert resolve_data_module("ecg-digitiser").__name__ == "data.ecg_digitiser"
    assert resolve_model_module("hybrid-ecg-digitiser").__name__ == "models.hybrid_ecg_digitiser"
    assert resolve_engine("external-ecg-digitiser").__name__ == "engines.external_ecg_digitiser"
