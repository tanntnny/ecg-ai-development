from __future__ import annotations

from pipeline.prepare_ecg_digitiser_finetune_v2 import _candidate_target_case_names, _lookup_target_metadata


def test_target_metadata_lookup_supports_trailing_numeric_case_suffix() -> None:
    metadata_lookup = {
        "1000_6586263": {"age": 44.0, "sex": "F", "cv_risk": 3.2},
    }

    case_meta, matched_case_name = _lookup_target_metadata(metadata_lookup, "1000_6586263_1")

    assert matched_case_name == "1000_6586263"
    assert case_meta == metadata_lookup["1000_6586263"]


def test_target_metadata_candidates_preserve_exact_name_first() -> None:
    assert _candidate_target_case_names("case_abc_1") == ["case_abc_1", "case_abc"]
    assert _candidate_target_case_names("case_abc") == ["case_abc"]
