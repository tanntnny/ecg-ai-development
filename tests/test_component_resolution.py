from __future__ import annotations

import pytest

from data import resolve_data_module
from engines import resolve_engine
from models import resolve_model_module


def test_hyphenated_component_names_resolve_to_flat_modules() -> None:
    assert resolve_data_module("ecg-digitiser").__name__ == "data.ecg_digitiser"
    assert resolve_data_module("ecg-old").__name__ == "data.ecg_old"
    assert resolve_data_module("extracted-ecg-v2").__name__ == "data.extracted_ecg_v2"
    assert resolve_model_module("ecg-digitiser").__name__ == "models.ecg_digitiser"
    assert resolve_model_module("ecg-digitiser-risk").__name__ == "models.ecg_digitiser_risk"
    assert resolve_model_module("hybrid-ecg-digitiser").__name__ == "models.hybrid_ecg_digitiser"
    assert resolve_engine("lightning").__name__ == "engines.lightning"


def test_removed_data_module_names_do_not_resolve() -> None:
    with pytest.raises(ValueError, match="Unknown data.name: ecg"):
        resolve_data_module("ecg")
    with pytest.raises(ValueError, match="Unknown data.name: mnist"):
        resolve_data_module("mnist")
    with pytest.raises(ValueError, match="Unknown data.name: hubert_ecg"):
        resolve_data_module("hubert_ecg")
