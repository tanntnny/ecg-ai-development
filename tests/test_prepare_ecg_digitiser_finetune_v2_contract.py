from __future__ import annotations

from collections import Counter

import numpy as np

from pipeline.prepare_ecg_digitiser_finetune_v2 import (
    _candidate_target_case_names,
    _lookup_target_metadata,
    _normalize_sex_label,
    build_split_assignments,
    rasterize_multilabel_mask,
)
from pipeline.ecg_digitiser_dataset import LEAD_LABEL_MAPPING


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


def test_build_split_assignments_stratifies_sex_labels() -> None:
    case_names = [f"female-{idx:02d}" for idx in range(10)] + [f"male-{idx:02d}" for idx in range(10)]
    stratify_labels = {
        case_name: ("female" if case_name.startswith("female-") else "male")
        for case_name in case_names
    }

    assignments = build_split_assignments(case_names, seed=42, stratify_labels=stratify_labels)

    split_counts = {
        split: Counter(stratify_labels[case_name] for case_name, assigned_split in assignments.items() if assigned_split == split)
        for split in ("train", "val", "test")
    }

    assert split_counts["train"] == Counter({"female": 8, "male": 8})
    assert split_counts["val"] == Counter({"female": 1, "male": 1})
    assert split_counts["test"] == Counter({"female": 1, "male": 1})


def test_normalize_sex_label_accepts_common_encodings() -> None:
    assert _normalize_sex_label("F") == "female"
    assert _normalize_sex_label("Female") == "female"
    assert _normalize_sex_label(1) == "female"
    assert _normalize_sex_label("M") == "male"
    assert _normalize_sex_label("Male") == "male"
    assert _normalize_sex_label(0) == "male"


def test_rasterize_multilabel_mask_respects_configured_line_thickness() -> None:
    lead_name = next(iter(LEAD_LABEL_MAPPING))
    points = np.asarray([[2.0, 4.0], [17.0, 4.0]], dtype=np.float32)

    thin_mask = rasterize_multilabel_mask(
        {lead_name: points},
        shape=(24, 24),
        line_thickness=1,
        point_radius=0,
    )
    thick_mask = rasterize_multilabel_mask(
        {lead_name: points},
        shape=(24, 24),
        line_thickness=3,
        point_radius=2,
    )

    assert int((thin_mask > 0).sum()) > 0
    assert int((thick_mask > 0).sum()) > int((thin_mask > 0).sum())
