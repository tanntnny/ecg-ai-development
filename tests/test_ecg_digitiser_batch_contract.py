from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pandas as pd
from PIL import Image

from src.inferences.ecg_digitiser_batch import stage_selected_inputs


def test_stage_selected_inputs_writes_prepared_images_with_progress(tmp_path: Path) -> None:
    source_dir = tmp_path / "raw-images"
    prepared_dir = tmp_path / "prepared-images"
    source_dir.mkdir()

    rows: list[dict[str, str]] = []
    for index in range(3):
        image_path = source_dir / f"sample-{index}.png"
        Image.new("RGB", (12, 12), color=(index * 40, 10, 200)).save(image_path)
        rows.append(
            {
                "image_stem": image_path.stem,
                "image_name": image_path.name,
                "source_path": str(image_path),
            }
        )

    inventory_df = pd.DataFrame(rows)
    progress_updates: list[tuple[int, int, str]] = []

    manifest_df = stage_selected_inputs(
        inventory_df,
        run_input_dir=prepared_dir,
        allow_failures=False,
        helper_module=SimpleNamespace(get_rotation_angle=lambda _: 0.0),
        max_workers=2,
        progress_callback=lambda completed, total, record: progress_updates.append(
            (completed, total, str(record["record_id"]))
        ),
    )

    assert manifest_df["status"].tolist() == ["staged", "staged", "staged"]
    assert manifest_df["record_id"].tolist() == [
        "00000_sample-0",
        "00001_sample-1",
        "00002_sample-2",
    ]
    assert all(Path(path).parent == prepared_dir for path in manifest_df["staged_input_path"])
    assert [update[:2] for update in progress_updates] == [(1, 3), (2, 3), (3, 3)]

    written_files = sorted(path.name for path in prepared_dir.glob("*.png"))
    assert written_files == [
        "00000_sample-0_0000.png",
        "00001_sample-1_0000.png",
        "00002_sample-2_0000.png",
    ]
