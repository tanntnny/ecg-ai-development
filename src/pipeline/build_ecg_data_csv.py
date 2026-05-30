from __future__ import annotations

import argparse
import os
import re
from pathlib import Path
from typing import Any

import pandas as pd

from utils.logging import print_kv


LEAD_ORDER = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
LEAD_SET = set(LEAD_ORDER)
LEAD_RANK = {lead: idx for idx, lead in enumerate(LEAD_ORDER)}
WAV_RE = re.compile(r"^(?P<id>.+)_lead_(?P<lead>I|II|III|aVR|aVL|aVF|V[1-6])\.wav$", re.IGNORECASE)


def _normalize_id(value: Any) -> str:
    if pd.isna(value):
        return ""
    text = str(value).strip()
    if not text:
        return ""
    if text.endswith(".0"):
        maybe_int = text[:-2]
        if maybe_int.isdigit():
            return maybe_int
    return text


def _is_present(value: Any) -> bool:
    if pd.isna(value):
        return False
    return str(value).strip() != ""


def _resolve_sample_id(raw_id: str, excel_ids: set[str]) -> str:
    normalized = _normalize_id(raw_id)
    if normalized == "" or not excel_ids:
        return normalized

    if normalized in excel_ids:
        return normalized

    parts = [_normalize_id(part) for part in normalized.split("_") if _normalize_id(part) != ""]
    if not parts:
        return normalized

    candidates: list[str] = []
    candidates.append(parts[0])
    for part in parts[1:]:
        if part not in candidates:
            candidates.append(part)
    if parts[-1] not in candidates:
        candidates.append(parts[-1])

    for candidate in candidates:
        if candidate in excel_ids:
            return candidate
    return normalized


def _first_present(series: pd.Series) -> Any | None:
    for value in series:
        if _is_present(value):
            return value
    return None


def _load_metadata(
    excel_path: Path,
    sheet_name: str,
    id_column: str,
) -> tuple[dict[str, dict[str, Any]], set[str]]:
    if not excel_path.is_file():
        raise FileNotFoundError(f"Excel file not found: {excel_path}")

    df = pd.read_excel(excel_path, sheet_name=sheet_name)
    required_cols = {id_column, "sex", "age", "Thai CV risk"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Excel sheet '{sheet_name}' is missing columns: {', '.join(sorted(missing))}")

    df = df.copy()
    df["_id"] = df[id_column].map(_normalize_id)
    df = df[df["_id"] != ""]
    excel_ids = set(df["_id"].tolist())

    metadata_by_id: dict[str, dict[str, Any]] = {}
    for sample_id, group in df.groupby("_id", sort=False):
        sex = _first_present(group["sex"])
        age = _first_present(group["age"])
        cv = _first_present(group["Thai CV risk"])
        if not (_is_present(sex) and _is_present(age) and _is_present(cv)):
            continue
        metadata_by_id[sample_id] = {"sex": sex, "age": age, "cv_risk": cv}

    return metadata_by_id, excel_ids


def _parse_wav_files(
    wav_root: Path,
    excel_ids: set[str],
) -> tuple[dict[str, list[dict[str, Any]]], list[str], int]:
    if not wav_root.is_dir():
        raise NotADirectoryError(f"WAV path is not a directory: {wav_root}")

    grouped_rows: dict[str, list[dict[str, Any]]] = {}
    invalid_filenames: list[str] = []
    total_wavs = 0

    for wav_path in sorted(wav_root.rglob("*.wav")):
        total_wavs += 1
        match = WAV_RE.match(wav_path.name)
        if match is None:
            invalid_filenames.append(str(wav_path))
            continue

        sample_id = _resolve_sample_id(match.group("id"), excel_ids=excel_ids)
        lead = match.group("lead")
        if lead.upper().startswith("V"):
            lead = lead.upper()
        elif lead.lower() in {"avr", "avl", "avf"}:
            lead = f"a{lead[1:].upper()}"
        else:
            lead = lead.upper()

        if sample_id == "" or lead not in LEAD_SET:
            invalid_filenames.append(str(wav_path))
            continue

        grouped_rows.setdefault(sample_id, []).append(
            {"id": sample_id, "lead": lead, "wav_abs": wav_path.resolve()}
        )

    return grouped_rows, invalid_filenames, total_wavs


def _build_rows(
    grouped_rows: dict[str, list[dict[str, Any]]],
    metadata_by_id: dict[str, dict[str, Any]],
    excel_ids: set[str],
    csv_parent: Path,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    output_rows: list[dict[str, Any]] = []
    ids_not_in_excel = 0
    ids_missing_metadata = 0
    ids_not_exact_12 = 0
    ids_kept = 0

    for sample_id in sorted(grouped_rows.keys()):
        rows = grouped_rows[sample_id]

        meta = metadata_by_id.get(sample_id)
        if meta is None:
            if sample_id in excel_ids:
                ids_missing_metadata += 1
            else:
                ids_not_in_excel += 1
            continue

        lead_values = [str(r["lead"]) for r in rows]
        lead_set = set(lead_values)
        if len(rows) != 12 or lead_set != LEAD_SET:
            ids_not_exact_12 += 1
            continue

        ids_kept += 1
        rows_sorted = sorted(rows, key=lambda r: LEAD_RANK[str(r["lead"])])
        for row in rows_sorted:
            wav_rel = os.path.relpath(str(row["wav_abs"]), start=str(csv_parent))
            output_rows.append(
                {
                    "id": sample_id,
                    "wav": wav_rel,
                    "lead": row["lead"],
                    "sex": meta["sex"],
                    "age": meta["age"],
                    "cv_risk": meta["cv_risk"],
                }
            )

    stats = {
        "ids_total_parsed": len(grouped_rows),
        "ids_not_in_excel": ids_not_in_excel,
        "ids_missing_metadata": ids_missing_metadata,
        "ids_not_exact_12": ids_not_exact_12,
        "ids_kept": ids_kept,
    }
    return output_rows, stats


def _run_build(
    wav_root: Path,
    save_folder: Path,
    excel_path: Path,
    sheet_name: str,
    id_column: str,
) -> None:
    save_folder.mkdir(parents=True, exist_ok=True)
    csv_path = save_folder / "data.csv"

    metadata_by_id, excel_ids = _load_metadata(excel_path, sheet_name=sheet_name, id_column=id_column)
    grouped_rows, invalid_filenames, total_wavs = _parse_wav_files(wav_root, excel_ids=excel_ids)
    output_rows, stats = _build_rows(grouped_rows, metadata_by_id, excel_ids=excel_ids, csv_parent=save_folder)

    out_df = pd.DataFrame(output_rows, columns=["id", "wav", "lead", "sex", "age", "cv_risk"])
    out_df.to_csv(csv_path, index=False)

    print_kv(
        "stage.summary",
        {
            "stage": "build_ecg_data_csv",
            "csv_path": csv_path,
            "excel_id_column": id_column,
            "wav_files_scanned": total_wavs,
            "invalid_filenames": len(invalid_filenames),
            "parsed_ids": stats["ids_total_parsed"],
            "dropped_not_in_excel": stats["ids_not_in_excel"],
            "dropped_missing_metadata": stats["ids_missing_metadata"],
            "dropped_not_exact_12": stats["ids_not_exact_12"],
            "kept_ids": stats["ids_kept"],
            "rows_written": len(out_df),
        },
        style="green",
    )
    if invalid_filenames:
        print_kv(
            "stage.warning",
            {
                "stage": "build_ecg_data_csv",
                "invalid_filename_examples": invalid_filenames[:10],
            },
            style="yellow",
        )


def run(cfg: Any) -> None:
    pipeline_cfg = cfg.pipeline
    wav_root = Path(str(pipeline_cfg.wav_path)).resolve()
    save_folder = Path(str(pipeline_cfg.save_folder)).resolve()
    excel_path = Path(str(pipeline_cfg.excel_path)).resolve()
    sheet_name = str(pipeline_cfg.sheet)
    id_column = str(getattr(pipeline_cfg, "id_column", "row.id"))
    _run_build(wav_root, save_folder, excel_path, sheet_name, id_column)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build ECG data.csv from extracted WAV files and Excel metadata.",
    )
    parser.add_argument("wav_path", help="Directory containing WAV files (scanned recursively)")
    parser.add_argument("save_folder", help="Output folder for data.csv")
    parser.add_argument(
        "--excel-path",
        default="data/ecg-alpha-v1/raw/raw_sheet.xlsx",
        help="Excel file containing ID, sex, age, Thai CV risk",
    )
    parser.add_argument("--sheet", default="final", help="Excel sheet name")
    parser.add_argument("--id-column", default="row.id", help="Excel ID column used to match WAV IDs")
    args = parser.parse_args()

    _run_build(
        wav_root=Path(args.wav_path).resolve(),
        save_folder=Path(args.save_folder).resolve(),
        excel_path=Path(args.excel_path).resolve(),
        sheet_name=args.sheet,
        id_column=args.id_column,
    )


if __name__ == "__main__":
    main()
