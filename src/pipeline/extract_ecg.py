from __future__ import annotations

import json
import os
import re
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import cast

import cv2
import numpy as np
from scipy.io import wavfile
from tqdm import tqdm

from src.utils.image import (
    align_image_by_longest_lines,
    crop_ecg_by_dense_region,
    crop_horizontal_ecg,
    suppress_dark_border_artifacts,
    threshold_by_bsearch_long_component,
)
from src.pipeline.leads import (
    DEFAULT_LEAD_ROWS,
    LEAD_ORDER,
)
from src.pipeline.lead_geometry import (
    _apply_affine,
    _crop_horizontal_bounds,
    _crop_points,
    _draw_points,
    _estimate_alignment_angle_from_lead_rows,
    _filter_neighbor_x_outliers,
    _load_points,
    _map_points_from_canvas_to_image,
    _rotate_bound_with_matrix,
)
from src.pipeline.viterbi_trace import (
    _extract_lead_paths_with_hint_viterbi,
)
from src.pipeline.qrs_detection import (
    _detect_qrs_from_csv_points,
    _draw_qrs_debug,
)


def _resolve_path(p: str | Path) -> Path:
    return p if isinstance(p, Path) else Path(p)


def _resolve_unique_dir(path: Path) -> Path:
    if not path.exists():
        return path
    parent = path.parent
    stem = path.name
    idx = 1
    while True:
        candidate = parent / f"{stem}_{idx}"
        if not candidate.exists():
            return candidate
        idx += 1


def _normalize_debug_name_set(values: object) -> set[str]:
    if values is None:
        return set()
    if isinstance(values, str):
        text = values.strip()
        return {text} if text else set()
    if isinstance(values, (list, tuple, set)):
        out: set[str] = set()
        for value in values:
            text = str(value).strip()
            if text:
                out.add(text)
        return out
    text = str(values).strip()
    return {text} if text else set()


def _find_points_csv(image_stem: str, points_dir: Path, fallback_prefix_match: bool) -> Path | None:
    candidates = [image_stem]
    if re.search(r"_\d+$", image_stem):
        candidates.insert(0, re.sub(r"_\d+$", "", image_stem))

    for stem in candidates:
        direct = points_dir / f"{stem}.csv"
        if direct.exists():
            return direct

    if not fallback_prefix_match:
        return None

    base = candidates[0]
    matches = sorted(points_dir.glob(f"{base}*.csv"))
    return matches[0] if matches else None


def _load_name_prefixes(path_value: str | Path | None, kind: str) -> list[str]:
    if path_value is None:
        return []

    path_str = str(path_value).strip()
    if not path_str:
        return []

    path = _resolve_path(path_str)
    if not path.is_absolute():
        path = Path.cwd() / path

    if not path.exists():
        raise FileNotFoundError(f"{kind} prefixes file not found: {path}")

    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{kind} prefixes file must be a JSON object: {path}")

    prefixes_raw = payload.get("prefixes", [])
    if not isinstance(prefixes_raw, list):
        raise ValueError(f"{kind} prefixes file key 'prefixes' must be a list: {path}")

    cleaned: list[str] = []
    seen: set[str] = set()
    for value in prefixes_raw:
        if not isinstance(value, str):
            continue
        prefix = value.strip()
        if not prefix or prefix in seen:
            continue
        seen.add(prefix)
        cleaned.append(prefix)
    return cleaned


def _to_wav(lead_waveform: np.ndarray) -> np.ndarray:
    max_abs = float(np.max(np.abs(lead_waveform)))
    if max_abs < 1e-12:
        return np.zeros_like(lead_waveform, dtype=np.int16)
    return (np.clip(lead_waveform / max_abs, -1.0, 1.0) * 32767).astype(np.int16)


def _sum_viterbi_csv_error(
    viterbi_paths: dict[str, np.ndarray],
    csv_points: dict[str, np.ndarray],
) -> dict[str, object]:
    per_lead: dict[str, dict[str, float | int]] = {}
    total_sum_abs_error = 0.0
    total_points = 0

    for lead in LEAD_ORDER:
        vit = viterbi_paths.get(lead)
        csv = csv_points.get(lead)
        if vit is None or csv is None or vit.size == 0 or csv.size == 0:
            continue

        x_v = vit[:, 0].astype(np.float64)
        y_v = vit[:, 1].astype(np.float64)
        valid_v = np.isfinite(x_v) & np.isfinite(y_v)
        x_v = x_v[valid_v]
        y_v = y_v[valid_v]
        if x_v.size < 2:
            continue

        order_v = np.argsort(x_v, kind="mergesort")
        x_v = x_v[order_v]
        y_v = y_v[order_v]
        x_v_int = np.round(x_v).astype(np.int32)
        uniq_x, starts = np.unique(x_v_int, return_index=True)
        if uniq_x.size < 2:
            continue

        y_v_med = np.empty(uniq_x.shape[0], dtype=np.float64)
        for i, st in enumerate(starts):
            en = starts[i + 1] if i + 1 < starts.shape[0] else x_v_int.shape[0]
            y_v_med[i] = float(np.median(y_v[st:en]))

        x_c = csv[:, 0].astype(np.float64)
        y_c = csv[:, 1].astype(np.float64)
        valid_c = np.isfinite(x_c) & np.isfinite(y_c)
        x_c = x_c[valid_c]
        y_c = y_c[valid_c]
        if x_c.size == 0:
            continue

        in_range = (x_c >= float(uniq_x[0])) & (x_c <= float(uniq_x[-1]))
        x_c = x_c[in_range]
        y_c = y_c[in_range]
        if x_c.size == 0:
            continue

        y_hat = np.interp(x_c, uniq_x.astype(np.float64), y_v_med)
        abs_err = np.abs(y_hat - y_c)
        lead_sum_abs = float(np.sum(abs_err))
        lead_n = int(abs_err.shape[0])

        total_sum_abs_error += lead_sum_abs
        total_points += lead_n
        per_lead[lead] = {
            "sum_abs_error_px": lead_sum_abs,
            "n_points": lead_n,
            "mae_px": float(lead_sum_abs / max(lead_n, 1)),
        }

    return {
        "sum_abs_error_px": float(total_sum_abs_error),
        "n_points": int(total_points),
        "mae_px": float(total_sum_abs_error / max(total_points, 1)),
        "per_lead": per_lead,
    }


def _process_single_image(task: dict[str, object]) -> dict[str, object]:
    image_path = Path(str(task["image_path"]))
    points_csv = Path(str(task["points_csv"]))
    image_stem = image_path.stem

    cv2.setNumThreads(1)

    output_dir = Path(str(task["output_dir"]))
    wav_dir = output_dir / "wavs"
    save_debugs = bool(task["save_debugs"])
    debug_dir = Path(str(task["debug_dir"])) if task["debug_dir"] is not None else None

    points_reference_width = float(task["points_reference_width"])
    points_reference_height = float(task["points_reference_height"])
    outlier_enabled = bool(task["outlier_enabled"])
    outlier_mode = str(task["outlier_mode"])
    outlier_k = float(task["outlier_k"])
    outlier_min_points = int(task["outlier_min_points"])
    outlier_max_remove_ratio = float(task["outlier_max_remove_ratio"])

    connect_points = bool(task["connect_points"])
    line_thickness = int(task["line_thickness"])
    point_radius = int(task["point_radius"])
    qrs_enabled = bool(task["qrs_enabled"])
    qrs_smooth_window = int(task["qrs_smooth_window"])
    qrs_curvature_weight = float(task["qrs_curvature_weight"])
    qrs_energy_percentile = float(task["qrs_energy_percentile"])
    qrs_min_distance_px = int(task["qrs_min_distance_px"])
    qrs_peak_search_radius_px = int(task["qrs_peak_search_radius_px"])
    qrs_baseline_window_px = int(task["qrs_baseline_window_px"])
    qrs_peak_polarity = str(task["qrs_peak_polarity"])
    qrs_marker_radius = int(task["qrs_marker_radius"])
    lead_rows = [list(row) for row in task["lead_rows"]]

    dense_crop_step3_top_percent = int(task["dense_crop_step3_top_percent"])
    dense_crop_step3_expand_px = int(task["dense_crop_step3_expand_px"])
    dense_crop_step4_top_percent = int(task["dense_crop_step4_top_percent"])
    dense_crop_step4_expand_px = int(task["dense_crop_step4_expand_px"])
    dense_crop_trim_min_length_ratio = float(task["dense_crop_trim_min_length_ratio"])
    dense_crop_trim_min_retained_ratio = float(task["dense_crop_trim_min_retained_ratio"])
    dense_crop_trim_density_preserve_ratio = float(task["dense_crop_trim_density_preserve_ratio"])
    dense_crop_trim_density_profile_blur_kernel = int(task["dense_crop_trim_density_profile_blur_kernel"])
    dense_crop_trim_expand_px = int(task["dense_crop_trim_expand_px"])
    dense_crop_thin_rod_filter_enabled = bool(task["dense_crop_thin_rod_filter_enabled"])
    dense_crop_thin_rod_distance_thresh = float(task["dense_crop_thin_rod_distance_thresh"])
    dense_crop_thin_rod_recover_kernel = int(task["dense_crop_thin_rod_recover_kernel"])
    dense_crop_thin_rod_recover_iterations = int(task["dense_crop_thin_rod_recover_iterations"])

    artifact_enabled = bool(task["artifact_enabled"])
    artifact_dark_thresh = int(task["artifact_dark_thresh"])
    artifact_left_margin_ratio = float(task["artifact_left_margin_ratio"])
    artifact_right_margin_ratio = float(task["artifact_right_margin_ratio"])
    artifact_top_margin_ratio = float(task["artifact_top_margin_ratio"])
    artifact_bottom_margin_ratio = float(task["artifact_bottom_margin_ratio"])
    artifact_min_area = int(task["artifact_min_area"])
    artifact_max_width_ratio = float(task["artifact_max_width_ratio"])
    artifact_max_height_ratio = float(task["artifact_max_height_ratio"])
    artifact_min_fill_ratio = float(task["artifact_min_fill_ratio"])

    bsearch_invert = bool(task["bsearch_invert"])
    bsearch_min_len_ratio = float(task["bsearch_min_len_ratio"])
    bsearch_straight_eps = float(task["bsearch_straight_eps"])
    bsearch_blur_ksize = int(task["bsearch_blur_ksize"])
    bsearch_max_iter = int(task["bsearch_max_iter"])
    bsearch_downscale_factor = float(task["bsearch_downscale_factor"])
    bsearch_use_dilation = bool(task["bsearch_use_dilation"])
    bsearch_eval_dilation_kernel_size = int(task["bsearch_eval_dilation_kernel_size"])
    bsearch_eval_dilation_iterations = int(task["bsearch_eval_dilation_iterations"])
    bsearch_min_long_components = int(task["bsearch_min_long_components"])
    bsearch_mode = str(task["bsearch_mode"])
    bsearch_weight_bg = float(task["bsearch_weight_bg"])
    bsearch_weight_curve = float(task["bsearch_weight_curve"])
    bsearch_target_fg_ratio = float(task["bsearch_target_fg_ratio"])
    bsearch_coarse_step = int(task["bsearch_coarse_step"])
    bsearch_score_ignore_left_ratio = float(task["bsearch_score_ignore_left_ratio"])
    bsearch_score_ignore_right_ratio = float(task["bsearch_score_ignore_right_ratio"])
    bsearch_score_ignore_top_ratio = float(task["bsearch_score_ignore_top_ratio"])
    bsearch_score_ignore_bottom_ratio = float(task["bsearch_score_ignore_bottom_ratio"])
    bsearch_contrast_aware_enabled = bool(task["bsearch_contrast_aware_enabled"])
    bsearch_contrast_aware_low = float(task["bsearch_contrast_aware_low"])
    bsearch_contrast_aware_high = float(task["bsearch_contrast_aware_high"])
    bsearch_contrast_aware_max_delta_threshold = int(task["bsearch_contrast_aware_max_delta_threshold"])
    bsearch_contrast_aware_policy = str(task["bsearch_contrast_aware_policy"])

    viterbi_hint_enabled = bool(task["viterbi_hint_enabled"])
    viterbi_max_jump = int(task["viterbi_max_jump"])
    viterbi_smooth_penalty = float(task["viterbi_smooth_penalty"])
    viterbi_holding_penalty = float(task["viterbi_holding_penalty"])
    viterbi_holding_deadzone_px = int(task["viterbi_holding_deadzone_px"])
    viterbi_ink_bonus = float(task["viterbi_ink_bonus"])
    viterbi_hint_weight = float(task["viterbi_hint_weight"])
    viterbi_hint_flat_radius_px = int(task["viterbi_hint_flat_radius_px"])
    viterbi_hint_decay_px = float(task["viterbi_hint_decay_px"])
    viterbi_x_margin_px = int(task["viterbi_x_margin_px"])
    viterbi_y_margin_px = int(task["viterbi_y_margin_px"])
    viterbi_qrs_adaptive_enabled = bool(task["viterbi_qrs_adaptive_enabled"])
    viterbi_qrs_window_radius_px = int(task["viterbi_qrs_window_radius_px"])
    viterbi_qrs_min_peak_separation_px = int(task["viterbi_qrs_min_peak_separation_px"])
    viterbi_qrs_enforce_one_pos_one_neg = bool(task["viterbi_qrs_enforce_one_pos_one_neg"])
    viterbi_qrs_hint_flat_radius_expand_px = int(task["viterbi_qrs_hint_flat_radius_expand_px"])
    viterbi_qrs_hint_expand_weight_scale = float(task["viterbi_qrs_hint_expand_weight_scale"])
    viterbi_qrs_ink_bonus_scale = float(task["viterbi_qrs_ink_bonus_scale"])
    viterbi_qrs_force_include_marks = bool(task["viterbi_qrs_force_include_marks"])
    viterbi_qrs_mark_y_tolerance_px = int(task["viterbi_qrs_mark_y_tolerance_px"])
    viterbi_non_qrs_y_thin_enabled = bool(task["viterbi_non_qrs_y_thin_enabled"])
    viterbi_non_qrs_y_thin_kernel_px = int(task["viterbi_non_qrs_y_thin_kernel_px"])
    viterbi_non_qrs_y_thin_iterations = int(task["viterbi_non_qrs_y_thin_iterations"])
    viterbi_non_qrs_y_thin_min_fg_keep_ratio = float(task["viterbi_non_qrs_y_thin_min_fg_keep_ratio"])
    viterbi_non_qrs_y_thin_min_col_keep_ratio = float(task["viterbi_non_qrs_y_thin_min_col_keep_ratio"])
    viterbi_non_qrs_y_thin_max_fallback_attempts = int(task["viterbi_non_qrs_y_thin_max_fallback_attempts"])

    sampling_rate = int(task["sampling_rate"])
    time_per_pixel = float(task["time_per_pixel"])
    amplitude_per_pixel = float(task["amplitude_per_pixel"])
    debug_pipeline_files = _normalize_debug_name_set(task.get("debug_pipeline_files"))

    try:
        points = _load_points(
            points_csv,
            canvas_width=points_reference_width,
            canvas_height=points_reference_height,
        )
    except Exception as exc:
        return {"status": "skipped", "image": image_path.name, "reason": f"failed_to_read_points_csv: {exc}"}

    img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return {"status": "skipped", "image": image_path.name, "reason": "unreadable_image"}

    points = _map_points_from_canvas_to_image(
        points,
        image_width=float(img.shape[1]),
        image_height=float(img.shape[0]),
        canvas_width=points_reference_width,
        canvas_height=points_reference_height,
    )
    points_raw_for_qrs = {lead: pts.copy() for lead, pts in points.items()}
    if outlier_enabled and outlier_mode == "neighbor_x_gap":
        points = _filter_neighbor_x_outliers(
            points,
            k=outlier_k,
            min_points=outlier_min_points,
            max_remove_ratio=outlier_max_remove_ratio,
        )

    sample_debug_dir: Path | None = None
    if save_debugs and debug_dir is not None:
        sample_debug_dir = debug_dir / image_stem
        sample_debug_dir.mkdir(parents=True, exist_ok=True)

    def _save_step(step_name: str, frame: np.ndarray, pts: dict[str, np.ndarray]) -> None:
        if not save_debugs or sample_debug_dir is None:
            return
        if debug_pipeline_files and step_name not in debug_pipeline_files:
            return
        overlay = _draw_points(
            frame,
            pts,
            connect_points=connect_points,
            line_thickness=line_thickness,
            point_radius=point_radius,
        )
        out_path = sample_debug_dir / f"{step_name}_with_points.png"
        cv2.imwrite(str(out_path), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))

    _save_step("01_raw_gray", img, points)
    if (
        save_debugs
        and qrs_enabled
        and sample_debug_dir is not None
        and (not debug_pipeline_files or "01b_qrs_from_csv_debug" in debug_pipeline_files)
    ):
        qrs_points_debug = _detect_qrs_from_csv_points(
            points_by_lead=points_raw_for_qrs,
            smooth_window=qrs_smooth_window,
            curvature_weight=qrs_curvature_weight,
            energy_percentile=qrs_energy_percentile,
            min_distance_px=qrs_min_distance_px,
            peak_search_radius_px=qrs_peak_search_radius_px,
            baseline_window_px=qrs_baseline_window_px,
            peak_polarity=qrs_peak_polarity,
        )
        qrs_debug = _draw_qrs_debug(
            img,
            points_by_lead=points,
            qrs_by_lead=qrs_points_debug,
            line_thickness=line_thickness,
            point_radius=point_radius,
            marker_radius=qrs_marker_radius,
        )
        cv2.imwrite(
            str(sample_debug_dir / "01b_qrs_from_csv_debug.png"),
            cv2.cvtColor(qrs_debug, cv2.COLOR_RGB2BGR),
        )

    angle_from_rows, align_debug = _estimate_alignment_angle_from_lead_rows(points, lead_rows=lead_rows)
    if angle_from_rows is None:
        img_fallback, _, _, _, fallback_debug = align_image_by_longest_lines(img)
        angle_used = 0.0
        if isinstance(fallback_debug, dict):
            angle_used = float(fallback_debug.get("angle_used", 0.0))
        align_debug = {
            "method": "row_median_leads_fallback_longest_lines",
            "row_alignment": align_debug,
            "fallback_alignment": fallback_debug,
            "angle_used": float(angle_used),
        }
        img_aligned = img_fallback
    else:
        angle_used = float(-angle_from_rows)
        img_aligned, _ = _rotate_bound_with_matrix(img, angle_used)
        if isinstance(align_debug, dict):
            align_debug = {**align_debug, "angle_used": float(angle_used)}
    _, m = _rotate_bound_with_matrix(img, angle_used)
    points = {lead: _apply_affine(pts, m) for lead, pts in points.items()}
    img = img_aligned
    _save_step("02_aligned", img, points)

    try:
        crop_result = crop_ecg_by_dense_region(
            img,
            top_percent=dense_crop_step3_top_percent,
            block=4,
            pad=dense_crop_step3_expand_px,
            return_debug=True,
            thin_rod_filter_enabled=dense_crop_thin_rod_filter_enabled,
            thin_rod_distance_thresh=dense_crop_thin_rod_distance_thresh,
            thin_rod_recover_kernel=dense_crop_thin_rod_recover_kernel,
            thin_rod_recover_iterations=dense_crop_thin_rod_recover_iterations,
        )
    except RuntimeError as exc:
        if str(exc) == "Only small dense blobs found. Try larger top_percent or smaller block.":
            return {
                "status": "error",
                "image": image_path.name,
                "error": f"{exc} image={image_path.name}, step=dense_crop_block4",
            }
        return {"status": "error", "image": image_path.name, "error": str(exc)}

    img = np.asarray(crop_result[0])
    dense_debug = crop_result[1]
    bbox = dense_debug.get("bbox_pixels", {})
    x1 = int(bbox.get("x1", 0))
    y1 = int(bbox.get("y1", 0))
    points = _crop_points(points, left=x1, top=y1, width=img.shape[1], height=img.shape[0])
    _save_step("03_crop_dense_20", img, points)

    try:
        crop_result_2 = crop_ecg_by_dense_region(
            img,
            top_percent=dense_crop_step4_top_percent,
            block=16,
            pad=dense_crop_step4_expand_px,
            return_debug=True,
        )
    except RuntimeError as exc:
        if str(exc) == "Only small dense blobs found. Try larger top_percent or smaller block.":
            return {
                "status": "error",
                "image": image_path.name,
                "error": f"{exc} image={image_path.name}, step=dense_crop_block16",
            }
        return {"status": "error", "image": image_path.name, "error": str(exc)}

    img = np.asarray(crop_result_2[0])
    dense_debug_2 = crop_result_2[1]
    bbox2 = dense_debug_2.get("bbox_pixels", {})
    x1_2 = int(bbox2.get("x1", 0))
    y1_2 = int(bbox2.get("y1", 0))
    points = _crop_points(points, left=x1_2, top=y1_2, width=img.shape[1], height=img.shape[0])
    _save_step("04_crop_dense_20", img, points)

    img_h = crop_horizontal_ecg(
        img,
        min_length_ratio=dense_crop_trim_min_length_ratio,
        min_width_after_crop_ratio=dense_crop_trim_min_retained_ratio,
        density_preserve_ratio=dense_crop_trim_density_preserve_ratio,
        density_profile_blur_kernel=dense_crop_trim_density_profile_blur_kernel,
        expand_px=dense_crop_trim_expand_px,
    )
    img_h_bounds, left_5, _ = _crop_horizontal_bounds(
        img,
        min_length_ratio=dense_crop_trim_min_length_ratio,
        min_width_after_crop_ratio=dense_crop_trim_min_retained_ratio,
        density_preserve_ratio=dense_crop_trim_density_preserve_ratio,
        density_profile_blur_kernel=dense_crop_trim_density_profile_blur_kernel,
        expand_px=dense_crop_trim_expand_px,
    )
    if img_h is None:
        img_h = img_h_bounds
    img = img_h
    points = _crop_points(points, left=left_5, top=0, width=img.shape[1], height=img.shape[0])
    _save_step("05_crop_horizontal", img, points)

    img_t = crop_horizontal_ecg(
        img.T,
        min_length_ratio=dense_crop_trim_min_length_ratio,
        min_width_after_crop_ratio=dense_crop_trim_min_retained_ratio,
        density_preserve_ratio=dense_crop_trim_density_preserve_ratio,
        density_profile_blur_kernel=dense_crop_trim_density_profile_blur_kernel,
        expand_px=dense_crop_trim_expand_px,
    )
    img_t_bounds, top_6, _ = _crop_horizontal_bounds(
        img.T,
        min_length_ratio=dense_crop_trim_min_length_ratio,
        min_width_after_crop_ratio=dense_crop_trim_min_retained_ratio,
        density_preserve_ratio=dense_crop_trim_density_preserve_ratio,
        density_profile_blur_kernel=dense_crop_trim_density_profile_blur_kernel,
        expand_px=dense_crop_trim_expand_px,
    )
    if img_t is None:
        img_t = img_t_bounds
    img = img_t.T
    points = _crop_points(points, left=0, top=top_6, width=img.shape[1], height=img.shape[0])
    _save_step("06_crop_vertical_via_transpose", img, points)

    if artifact_enabled:
        img = suppress_dark_border_artifacts(
            img,
            dark_thresh=artifact_dark_thresh,
            left_margin_ratio=artifact_left_margin_ratio,
            right_margin_ratio=artifact_right_margin_ratio,
            top_margin_ratio=artifact_top_margin_ratio,
            bottom_margin_ratio=artifact_bottom_margin_ratio,
            min_area=artifact_min_area,
            max_width_ratio=artifact_max_width_ratio,
            max_height_ratio=artifact_max_height_ratio,
            min_fill_ratio=artifact_min_fill_ratio,
        )
        _save_step("06b_suppress_dark_border_artifacts", img, points)

    threshold_result = threshold_by_bsearch_long_component(
        img,
        invert=bsearch_invert,
        min_len_ratio=bsearch_min_len_ratio,
        straight_eps=bsearch_straight_eps,
        blur_ksize=bsearch_blur_ksize,
        max_iter=bsearch_max_iter,
        downscale_factor=bsearch_downscale_factor,
        use_dilation=bsearch_use_dilation,
        eval_dilation_kernel_size=bsearch_eval_dilation_kernel_size,
        eval_dilation_iterations=bsearch_eval_dilation_iterations,
        min_long_components=bsearch_min_long_components,
        mode=bsearch_mode,
        weight_bg=bsearch_weight_bg,
        weight_curve=bsearch_weight_curve,
        target_fg_ratio=bsearch_target_fg_ratio,
        coarse_step=bsearch_coarse_step,
        score_ignore_left_ratio=bsearch_score_ignore_left_ratio,
        score_ignore_right_ratio=bsearch_score_ignore_right_ratio,
        score_ignore_top_ratio=bsearch_score_ignore_top_ratio,
        score_ignore_bottom_ratio=bsearch_score_ignore_bottom_ratio,
        contrast_aware_enabled=bsearch_contrast_aware_enabled,
        contrast_aware_low=bsearch_contrast_aware_low,
        contrast_aware_high=bsearch_contrast_aware_high,
        contrast_aware_max_delta_threshold=bsearch_contrast_aware_max_delta_threshold,
        contrast_aware_policy=bsearch_contrast_aware_policy,
    )
    if len(threshold_result) >= 2 and threshold_result[1] is not None:
        img = threshold_result[1]
    _save_step("07_threshold", img, points)

    if qrs_enabled:
        qrs_points_for_viterbi = _detect_qrs_from_csv_points(
            points_by_lead=points,
            smooth_window=qrs_smooth_window,
            curvature_weight=qrs_curvature_weight,
            energy_percentile=qrs_energy_percentile,
            min_distance_px=qrs_min_distance_px,
            peak_search_radius_px=qrs_peak_search_radius_px,
            baseline_window_px=qrs_baseline_window_px,
            peak_polarity=qrs_peak_polarity,
        )
    else:
        qrs_points_for_viterbi = {lead: np.zeros((0, 2), dtype=np.float32) for lead in LEAD_ORDER}

    viterbi_paths = _extract_lead_paths_with_hint_viterbi(
        img_gray=img,
        points_by_lead=points,
        hint_enabled=viterbi_hint_enabled,
        max_jump=viterbi_max_jump,
        smooth_penalty=viterbi_smooth_penalty,
        holding_penalty=viterbi_holding_penalty,
        holding_deadzone_px=viterbi_holding_deadzone_px,
        ink_bonus=viterbi_ink_bonus,
        hint_weight=viterbi_hint_weight,
        hint_flat_radius_px=viterbi_hint_flat_radius_px,
        hint_decay_px=viterbi_hint_decay_px,
        x_margin_px=viterbi_x_margin_px,
        y_margin_px=viterbi_y_margin_px,
        qrs_windows_by_lead=qrs_points_for_viterbi,
        qrs_adaptive_enabled=viterbi_qrs_adaptive_enabled,
        qrs_window_radius_px=viterbi_qrs_window_radius_px,
        qrs_min_peak_separation_px=viterbi_qrs_min_peak_separation_px,
        qrs_enforce_one_pos_one_neg=viterbi_qrs_enforce_one_pos_one_neg,
        qrs_hint_flat_radius_expand_px=viterbi_qrs_hint_flat_radius_expand_px,
        qrs_hint_expand_weight_scale=viterbi_qrs_hint_expand_weight_scale,
        qrs_ink_bonus_scale=viterbi_qrs_ink_bonus_scale,
        qrs_force_include_marks=viterbi_qrs_force_include_marks,
        qrs_mark_y_tolerance_px=viterbi_qrs_mark_y_tolerance_px,
        non_qrs_y_thin_enabled=viterbi_non_qrs_y_thin_enabled,
        non_qrs_y_thin_kernel_px=viterbi_non_qrs_y_thin_kernel_px,
        non_qrs_y_thin_iterations=viterbi_non_qrs_y_thin_iterations,
        non_qrs_y_thin_min_fg_keep_ratio=viterbi_non_qrs_y_thin_min_fg_keep_ratio,
        non_qrs_y_thin_min_col_keep_ratio=viterbi_non_qrs_y_thin_min_col_keep_ratio,
        non_qrs_y_thin_max_fallback_attempts=viterbi_non_qrs_y_thin_max_fallback_attempts,
    )

    viterbi_csv_error = _sum_viterbi_csv_error(viterbi_paths=viterbi_paths, csv_points=points)
    sum_abs_error_px = float(cast(float, viterbi_csv_error["sum_abs_error_px"]))
    n_points = int(cast(int, viterbi_csv_error["n_points"]))
    mae_px = float(cast(float, viterbi_csv_error["mae_px"]))
    per_lead_error = cast(dict[str, dict[str, float | int]], viterbi_csv_error["per_lead"])
    per_image_error = {
        "image": image_path.name,
        "sum_abs_error_px": sum_abs_error_px,
        "n_points": n_points,
        "mae_px": mae_px,
        "per_lead": per_lead_error,
    }

    if (
        save_debugs
        and sample_debug_dir is not None
        and (not debug_pipeline_files or "08_viterbi_hint_paths" in debug_pipeline_files)
    ):
        viterbi_overlay = _draw_points(
            img,
            viterbi_paths,
            connect_points=True,
            line_thickness=max(line_thickness, 1),
            point_radius=0,
        )
        cv2.imwrite(
            str(sample_debug_dir / "08_viterbi_hint_paths.png"),
            cv2.cvtColor(viterbi_overlay, cv2.COLOR_RGB2BGR),
        )

    image_wav_count = 0
    for lead_name in LEAD_ORDER:
        lead_path = viterbi_paths.get(lead_name)
        if lead_path is None or lead_path.shape[0] < 2:
            continue

        x_band = lead_path[:, 0].astype(np.float64)
        y_band = lead_path[:, 1].astype(np.float64)
        valid = np.isfinite(x_band) & np.isfinite(y_band)
        if int(np.count_nonzero(valid)) < 2:
            continue
        x_band = x_band[valid]
        y_band = y_band[valid]

        order = np.argsort(x_band, kind="mergesort")
        x_band = x_band[order]
        y_band = y_band[order]

        times = x_band * time_per_pixel
        duration = float(times[-1] - times[0])
        if duration <= 0:
            continue

        y_median = float(np.median(y_band))
        amplitudes = -(y_band - y_median) * amplitude_per_pixel
        num_samples = max(int(duration * sampling_rate), 1)
        uniform_times = np.linspace(times[0], times[-1], num_samples)
        uniform_amplitudes = np.interp(uniform_times, times, amplitudes)
        wav_amplitudes = _to_wav(uniform_amplitudes)
        wavfile.write(str(wav_dir / f"{image_stem}_lead_{lead_name}.wav"), sampling_rate, wav_amplitudes)
        image_wav_count += 1

    if image_wav_count == 0:
        return {"status": "skipped", "image": image_path.name, "reason": "no_valid_lead_waveforms"}

    return {"status": "processed", "image": image_path.name, "viterbi_error": per_image_error}


def _extract_experiment(cfg) -> None:
    image_dir = _resolve_path(getattr(cfg.pipeline, "image_dir", "data/ecg-alpha-v1/raw/images"))
    points_dir = _resolve_path(getattr(cfg.pipeline, "points_dir", "data/ecg-alpha-v1/raw/csv"))
    output_dir = _resolve_unique_dir(_resolve_path(getattr(cfg.pipeline, "output_dir", "outputs/prepare_extract_ecg_v1")))
    output_dir.mkdir(parents=True, exist_ok=True)
    wav_dir = output_dir / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)
    save_debugs = bool(getattr(cfg.pipeline, "save_debug", getattr(cfg.pipeline, "save_debugs", False)))
    debug_dir = output_dir / "debugs"
    if save_debugs:
        debug_dir.mkdir(parents=True, exist_ok=True)

    max_iters = int(getattr(cfg.pipeline, "max_iters", -1))
    fallback_prefix_match = bool(getattr(cfg.pipeline, "fallback_prefix_match", True))
    skip_prefixes_path = getattr(cfg.pipeline, "skip_prefixes", None)
    select_prefixes_path = getattr(cfg.pipeline, "select_prefixes", None)
    skip_prefixes_present = bool(str(skip_prefixes_path).strip()) if skip_prefixes_path is not None else False
    select_prefixes_present = bool(str(select_prefixes_path).strip()) if select_prefixes_path is not None else False
    if skip_prefixes_present and select_prefixes_present:
        raise ValueError("pipeline.skip_prefixes and pipeline.select_prefixes cannot both be set")
    skip_name_prefixes = _load_name_prefixes(skip_prefixes_path, kind="skip")
    select_name_prefixes = _load_name_prefixes(select_prefixes_path, kind="select")

    sampling_rate = int(getattr(cfg.pipeline, "sampling_rate", 500))
    time_per_pixel = float(getattr(cfg.pipeline, "time_per_pixel", 0.04))
    amplitude_per_pixel = float(getattr(cfg.pipeline, "amplitude_per_pixel", 0.1))
    connect_points = bool(getattr(cfg.pipeline, "connect_points", True))
    line_thickness = int(getattr(cfg.pipeline, "line_thickness", 1))
    point_radius = int(getattr(cfg.pipeline, "point_radius", 1))
    if sampling_rate <= 0:
        raise ValueError("pipeline.sampling_rate must be > 0")
    if time_per_pixel <= 0:
        raise ValueError("pipeline.time_per_pixel must be > 0")
    if amplitude_per_pixel <= 0:
        raise ValueError("pipeline.amplitude_per_pixel must be > 0")

    points_reference_width = float(getattr(cfg.pipeline, "points_reference_width", 1000.0))
    points_reference_height = float(getattr(cfg.pipeline, "points_reference_height", 600.0))
    if points_reference_width <= 0 or points_reference_height <= 0:
        raise ValueError("pipeline.points_reference_width and pipeline.points_reference_height must be > 0")

    outlier_cfg = getattr(cfg.pipeline, "outlier_filter", None)
    outlier_enabled = bool(getattr(outlier_cfg, "enabled", True))
    outlier_mode = str(getattr(outlier_cfg, "mode", "neighbor_x_gap"))
    outlier_k = float(getattr(outlier_cfg, "k", 6.0))
    outlier_min_points = int(getattr(outlier_cfg, "min_points", 20))
    outlier_max_remove_ratio = float(getattr(outlier_cfg, "max_remove_ratio", 0.15))

    viterbi_cfg = getattr(cfg.pipeline, "viterbi", None)
    viterbi_hint_enabled = bool(getattr(viterbi_cfg, "hint_enabled", True))
    viterbi_max_jump = int(getattr(viterbi_cfg, "max_jump", 120))
    viterbi_smooth_penalty = float(getattr(viterbi_cfg, "smooth_penalty", 0.15))
    viterbi_holding_penalty = float(getattr(viterbi_cfg, "holding_penalty", 0.05))
    viterbi_holding_deadzone_px = int(getattr(viterbi_cfg, "holding_deadzone_px", 0))
    viterbi_ink_bonus = float(getattr(viterbi_cfg, "ink_bonus", 20.0))
    viterbi_hint_weight = float(getattr(viterbi_cfg, "hint_weight", 35.0))
    viterbi_hint_flat_radius_px = int(getattr(viterbi_cfg, "hint_flat_radius_px", 5))
    viterbi_hint_decay_px = float(getattr(viterbi_cfg, "hint_decay_px", 16.0))
    viterbi_x_margin_px = int(getattr(viterbi_cfg, "x_margin_px", 6))
    viterbi_y_margin_px = int(getattr(viterbi_cfg, "y_margin_px", 120))
    viterbi_qrs_cfg = getattr(viterbi_cfg, "qrs_adaptive", None)
    viterbi_qrs_adaptive_enabled = bool(getattr(viterbi_qrs_cfg, "enabled", True))
    viterbi_qrs_window_radius_px = int(getattr(viterbi_qrs_cfg, "window_radius_px", 18))
    viterbi_qrs_min_peak_separation_px = int(getattr(viterbi_qrs_cfg, "min_peak_separation_px", 6))
    viterbi_qrs_enforce_one_pos_one_neg = bool(getattr(viterbi_qrs_cfg, "enforce_one_pos_one_neg", True))
    viterbi_qrs_hint_flat_radius_expand_px = int(getattr(viterbi_qrs_cfg, "hint_flat_radius_expand_px", 4))
    viterbi_qrs_hint_expand_weight_scale = float(getattr(viterbi_qrs_cfg, "hint_expand_weight_scale", 1.0))
    viterbi_qrs_ink_bonus_scale = float(getattr(viterbi_qrs_cfg, "ink_bonus_scale", 1.0))
    viterbi_qrs_force_include_marks = bool(getattr(viterbi_qrs_cfg, "force_include_qrs_marks", True))
    viterbi_qrs_mark_y_tolerance_px = int(getattr(viterbi_qrs_cfg, "qrs_mark_y_tolerance_px", 1))
    viterbi_non_qrs_y_thin_enabled = bool(getattr(viterbi_qrs_cfg, "non_qrs_y_thin_enabled", True))
    viterbi_non_qrs_y_thin_kernel_px = int(getattr(viterbi_qrs_cfg, "non_qrs_y_thin_kernel_px", 3))
    viterbi_non_qrs_y_thin_iterations = int(getattr(viterbi_qrs_cfg, "non_qrs_y_thin_iterations", 1))
    viterbi_non_qrs_y_thin_min_fg_keep_ratio = float(
        getattr(viterbi_qrs_cfg, "non_qrs_y_thin_min_fg_keep_ratio", 0.60)
    )
    viterbi_non_qrs_y_thin_min_col_keep_ratio = float(
        getattr(viterbi_qrs_cfg, "non_qrs_y_thin_min_col_keep_ratio", 0.35)
    )
    viterbi_non_qrs_y_thin_max_fallback_attempts = int(
        getattr(viterbi_qrs_cfg, "non_qrs_y_thin_max_fallback_attempts", 2)
    )

    qrs_cfg = getattr(cfg.pipeline, "qrs", None)
    qrs_enabled = bool(getattr(qrs_cfg, "enabled", True))
    qrs_smooth_window = int(getattr(qrs_cfg, "smooth_window", 7))
    qrs_curvature_weight = float(getattr(qrs_cfg, "curvature_weight", 1.2))
    qrs_energy_percentile = float(getattr(qrs_cfg, "energy_percentile", 92.0))
    qrs_min_distance_px = int(getattr(qrs_cfg, "min_distance_px", 20))
    qrs_peak_search_radius_px = int(getattr(qrs_cfg, "peak_search_radius_px", 8))
    qrs_baseline_window_px = int(getattr(qrs_cfg, "baseline_window_px", 31))
    qrs_peak_polarity = str(getattr(qrs_cfg, "peak_polarity", "auto"))
    qrs_marker_radius = int(getattr(qrs_cfg, "marker_radius", 3))

    lead_rows_cfg = getattr(cfg.pipeline, "lead_rows", None)
    if lead_rows_cfg is None:
        lead_rows = [list(r) for r in DEFAULT_LEAD_ROWS]
    else:
        lead_rows = [[str(ld) for ld in row] for row in lead_rows_cfg]

    dense_crop_cfg = getattr(cfg.pipeline, "dense_crop", None)
    debug_cfg = getattr(cfg.pipeline, "debug", None)
    dense_crop_step3_top_percent = int(getattr(dense_crop_cfg, "step3_top_percent", 20))
    dense_crop_step3_expand_px = int(getattr(dense_crop_cfg, "step3_expand_px", 10))
    dense_crop_step4_top_percent = int(getattr(dense_crop_cfg, "step4_top_percent", 20))
    dense_crop_step4_expand_px = int(getattr(dense_crop_cfg, "step4_expand_px", 0))
    dense_crop_trim_min_length_ratio = float(getattr(dense_crop_cfg, "trim_min_length_ratio", 0.5))
    dense_crop_trim_min_retained_ratio = float(getattr(dense_crop_cfg, "trim_min_retained_ratio", 0.8))
    dense_crop_trim_density_preserve_ratio = float(getattr(dense_crop_cfg, "trim_density_preserve_ratio", 0.96))
    dense_crop_trim_density_profile_blur_kernel = int(getattr(dense_crop_cfg, "trim_density_profile_blur_kernel", 31))
    dense_crop_trim_expand_px = int(getattr(dense_crop_cfg, "trim_expand_px", 0))
    dense_crop_thin_rod_filter_enabled = bool(getattr(dense_crop_cfg, "thin_rod_filter_enabled", True))
    dense_crop_thin_rod_distance_thresh = float(getattr(dense_crop_cfg, "thin_rod_distance_thresh", 2.0))
    dense_crop_thin_rod_recover_kernel = int(getattr(dense_crop_cfg, "thin_rod_recover_kernel", 3))
    dense_crop_thin_rod_recover_iterations = int(getattr(dense_crop_cfg, "thin_rod_recover_iterations", 1))

    artifact_cfg = getattr(cfg.pipeline, "artifact_filter", None)
    artifact_enabled = bool(getattr(artifact_cfg, "enabled", True))
    artifact_dark_thresh = int(getattr(artifact_cfg, "dark_thresh", 40))
    artifact_left_margin_ratio = float(getattr(artifact_cfg, "left_margin_ratio", 0.06))
    artifact_right_margin_ratio = float(getattr(artifact_cfg, "right_margin_ratio", 0.02))
    artifact_top_margin_ratio = float(getattr(artifact_cfg, "top_margin_ratio", 0.02))
    artifact_bottom_margin_ratio = float(getattr(artifact_cfg, "bottom_margin_ratio", 0.10))
    artifact_min_area = int(getattr(artifact_cfg, "min_area", 1000))
    artifact_max_width_ratio = float(getattr(artifact_cfg, "max_width_ratio", 0.18))
    artifact_max_height_ratio = float(getattr(artifact_cfg, "max_height_ratio", 0.25))
    artifact_min_fill_ratio = float(getattr(artifact_cfg, "min_fill_ratio", 0.35))

    bsearch_cfg = getattr(cfg.pipeline, "bsearch", None)
    bsearch_invert = bool(getattr(bsearch_cfg, "invert", True))
    bsearch_min_len_ratio = float(getattr(bsearch_cfg, "min_len_ratio", 0.80))
    bsearch_straight_eps = float(getattr(bsearch_cfg, "straight_eps", 1.5))
    bsearch_blur_ksize = int(getattr(bsearch_cfg, "blur_ksize", 3))
    if bsearch_blur_ksize > 0 and bsearch_blur_ksize % 2 == 0:
        bsearch_blur_ksize += 1
    bsearch_max_iter = int(getattr(bsearch_cfg, "max_iter", 12))
    bsearch_downscale_factor = float(getattr(bsearch_cfg, "downscale_factor", 1.0))
    bsearch_use_dilation = bool(getattr(bsearch_cfg, "use_dilation", True))
    bsearch_eval_dilation_kernel_size = int(getattr(bsearch_cfg, "eval_dilation_kernel_size", 4))
    bsearch_eval_dilation_iterations = int(getattr(bsearch_cfg, "eval_dilation_iterations", 2))
    bsearch_min_long_components = int(getattr(bsearch_cfg, "min_long_components", 3))
    bsearch_mode = str(getattr(bsearch_cfg, "mode", "score_search"))
    bsearch_weight_bg = float(getattr(bsearch_cfg, "weight_bg", 0.7))
    bsearch_weight_curve = float(getattr(bsearch_cfg, "weight_curve", 0.3))
    bsearch_target_fg_ratio = float(getattr(bsearch_cfg, "target_fg_ratio", 0.08))
    bsearch_coarse_step = int(getattr(bsearch_cfg, "coarse_step", 8))
    bsearch_score_ignore_left_ratio = float(getattr(bsearch_cfg, "score_ignore_left_ratio", 0.03))
    bsearch_score_ignore_right_ratio = float(getattr(bsearch_cfg, "score_ignore_right_ratio", 0.03))
    bsearch_score_ignore_top_ratio = float(getattr(bsearch_cfg, "score_ignore_top_ratio", 0.02))
    bsearch_score_ignore_bottom_ratio = float(getattr(bsearch_cfg, "score_ignore_bottom_ratio", 0.12))
    bsearch_contrast_cfg = getattr(bsearch_cfg, "contrast_aware", None)
    bsearch_contrast_aware_enabled = bool(getattr(bsearch_contrast_cfg, "enabled", False))
    bsearch_contrast_aware_low = float(getattr(bsearch_contrast_cfg, "low_contrast", 0.30))
    bsearch_contrast_aware_high = float(getattr(bsearch_contrast_cfg, "high_contrast", 0.55))
    bsearch_contrast_aware_max_delta_threshold = int(getattr(bsearch_contrast_cfg, "max_delta_threshold", 10))
    bsearch_contrast_aware_policy = str(getattr(bsearch_contrast_cfg, "policy", "balanced"))
    debug_pipeline_files = _normalize_debug_name_set(getattr(debug_cfg, "pipeline_files", ()))

    image_files = sorted([p for p in image_dir.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}])
    processed = 0
    skipped_images: list[dict[str, str]] = []
    processing_errors: list[dict[str, str]] = []
    filtered_items: list[tuple[Path, Path]] = []
    per_image_viterbi_csv_error: list[dict[str, object]] = []

    for image_path in image_files:
        image_stem = image_path.stem
        points_csv = _find_points_csv(image_stem, points_dir, fallback_prefix_match=fallback_prefix_match)
        if points_csv is None:
            tqdm.write(f"[prepare_extract_ecg_v1] Skip {image_path.name}: no matching points CSV")
            skipped_images.append({"image": image_path.name, "reason": "no_matching_points_csv"})
            continue

        if select_name_prefixes:
            selected_prefix = next((prefix for prefix in select_name_prefixes if image_stem.startswith(prefix)), None)
            if selected_prefix is None:
                skipped_images.append({"image": image_path.name, "reason": "not_in_selected_prefixes"})
                continue
        elif skip_name_prefixes:
            matched_prefix = next((prefix for prefix in skip_name_prefixes if image_stem.startswith(prefix)), None)
            if matched_prefix is not None:
                tqdm.write(
                    f"[prepare_extract_ecg_v1] Skip {image_path.name}: stem matches skipped prefix '{matched_prefix}'"
                )
                skipped_images.append({"image": image_path.name, "reason": f"skipped_by_prefix:{matched_prefix}"})
                continue

        filtered_items.append((image_path, points_csv))

    if max_iters >= 0:
        filtered_items = filtered_items[:max_iters]

    if filtered_items:
        slurm_cpus = int(os.environ.get("SLURM_CPUS_PER_TASK", "0") or "0")
        auto_workers = max(slurm_cpus - 2, 1) if slurm_cpus > 0 else max((os.cpu_count() or 2) - 1, 1)
        configured_workers = int(getattr(cfg.pipeline, "num_workers", auto_workers))
        num_workers = max(1, min(configured_workers, len(filtered_items)))

        base_task = {
            "output_dir": str(output_dir),
            "debug_dir": str(debug_dir) if save_debugs else None,
            "save_debugs": save_debugs,
            "points_reference_width": points_reference_width,
            "points_reference_height": points_reference_height,
            "outlier_enabled": outlier_enabled,
            "outlier_mode": outlier_mode,
            "outlier_k": outlier_k,
            "outlier_min_points": outlier_min_points,
            "outlier_max_remove_ratio": outlier_max_remove_ratio,
            "connect_points": connect_points,
            "line_thickness": line_thickness,
            "point_radius": point_radius,
            "qrs_enabled": qrs_enabled,
            "qrs_smooth_window": qrs_smooth_window,
            "qrs_curvature_weight": qrs_curvature_weight,
            "qrs_energy_percentile": qrs_energy_percentile,
            "qrs_min_distance_px": qrs_min_distance_px,
            "qrs_peak_search_radius_px": qrs_peak_search_radius_px,
            "qrs_baseline_window_px": qrs_baseline_window_px,
            "qrs_peak_polarity": qrs_peak_polarity,
            "qrs_marker_radius": qrs_marker_radius,
            "lead_rows": lead_rows,
            "dense_crop_step3_top_percent": dense_crop_step3_top_percent,
            "dense_crop_step3_expand_px": dense_crop_step3_expand_px,
            "dense_crop_step4_top_percent": dense_crop_step4_top_percent,
            "dense_crop_step4_expand_px": dense_crop_step4_expand_px,
            "dense_crop_trim_min_length_ratio": dense_crop_trim_min_length_ratio,
            "dense_crop_trim_min_retained_ratio": dense_crop_trim_min_retained_ratio,
            "dense_crop_trim_density_preserve_ratio": dense_crop_trim_density_preserve_ratio,
            "dense_crop_trim_density_profile_blur_kernel": dense_crop_trim_density_profile_blur_kernel,
            "dense_crop_trim_expand_px": dense_crop_trim_expand_px,
            "dense_crop_thin_rod_filter_enabled": dense_crop_thin_rod_filter_enabled,
            "dense_crop_thin_rod_distance_thresh": dense_crop_thin_rod_distance_thresh,
            "dense_crop_thin_rod_recover_kernel": dense_crop_thin_rod_recover_kernel,
            "dense_crop_thin_rod_recover_iterations": dense_crop_thin_rod_recover_iterations,
            "artifact_enabled": artifact_enabled,
            "artifact_dark_thresh": artifact_dark_thresh,
            "artifact_left_margin_ratio": artifact_left_margin_ratio,
            "artifact_right_margin_ratio": artifact_right_margin_ratio,
            "artifact_top_margin_ratio": artifact_top_margin_ratio,
            "artifact_bottom_margin_ratio": artifact_bottom_margin_ratio,
            "artifact_min_area": artifact_min_area,
            "artifact_max_width_ratio": artifact_max_width_ratio,
            "artifact_max_height_ratio": artifact_max_height_ratio,
            "artifact_min_fill_ratio": artifact_min_fill_ratio,
            "bsearch_invert": bsearch_invert,
            "bsearch_min_len_ratio": bsearch_min_len_ratio,
            "bsearch_straight_eps": bsearch_straight_eps,
            "bsearch_blur_ksize": bsearch_blur_ksize,
            "bsearch_max_iter": bsearch_max_iter,
            "bsearch_downscale_factor": bsearch_downscale_factor,
            "bsearch_use_dilation": bsearch_use_dilation,
            "bsearch_eval_dilation_kernel_size": bsearch_eval_dilation_kernel_size,
            "bsearch_eval_dilation_iterations": bsearch_eval_dilation_iterations,
            "bsearch_min_long_components": bsearch_min_long_components,
            "bsearch_mode": bsearch_mode,
            "bsearch_weight_bg": bsearch_weight_bg,
            "bsearch_weight_curve": bsearch_weight_curve,
            "bsearch_target_fg_ratio": bsearch_target_fg_ratio,
            "bsearch_coarse_step": bsearch_coarse_step,
            "bsearch_score_ignore_left_ratio": bsearch_score_ignore_left_ratio,
            "bsearch_score_ignore_right_ratio": bsearch_score_ignore_right_ratio,
            "bsearch_score_ignore_top_ratio": bsearch_score_ignore_top_ratio,
            "bsearch_score_ignore_bottom_ratio": bsearch_score_ignore_bottom_ratio,
            "bsearch_contrast_aware_enabled": bsearch_contrast_aware_enabled,
            "bsearch_contrast_aware_low": bsearch_contrast_aware_low,
            "bsearch_contrast_aware_high": bsearch_contrast_aware_high,
            "bsearch_contrast_aware_max_delta_threshold": bsearch_contrast_aware_max_delta_threshold,
            "bsearch_contrast_aware_policy": bsearch_contrast_aware_policy,
            "viterbi_hint_enabled": viterbi_hint_enabled,
            "viterbi_max_jump": viterbi_max_jump,
            "viterbi_smooth_penalty": viterbi_smooth_penalty,
            "viterbi_holding_penalty": viterbi_holding_penalty,
            "viterbi_holding_deadzone_px": viterbi_holding_deadzone_px,
            "viterbi_ink_bonus": viterbi_ink_bonus,
            "viterbi_hint_weight": viterbi_hint_weight,
            "viterbi_hint_flat_radius_px": viterbi_hint_flat_radius_px,
            "viterbi_hint_decay_px": viterbi_hint_decay_px,
            "viterbi_x_margin_px": viterbi_x_margin_px,
            "viterbi_y_margin_px": viterbi_y_margin_px,
            "viterbi_qrs_adaptive_enabled": viterbi_qrs_adaptive_enabled,
            "viterbi_qrs_window_radius_px": viterbi_qrs_window_radius_px,
            "viterbi_qrs_min_peak_separation_px": viterbi_qrs_min_peak_separation_px,
            "viterbi_qrs_enforce_one_pos_one_neg": viterbi_qrs_enforce_one_pos_one_neg,
            "viterbi_qrs_hint_flat_radius_expand_px": viterbi_qrs_hint_flat_radius_expand_px,
            "viterbi_qrs_hint_expand_weight_scale": viterbi_qrs_hint_expand_weight_scale,
            "viterbi_qrs_ink_bonus_scale": viterbi_qrs_ink_bonus_scale,
            "viterbi_qrs_force_include_marks": viterbi_qrs_force_include_marks,
            "viterbi_qrs_mark_y_tolerance_px": viterbi_qrs_mark_y_tolerance_px,
            "viterbi_non_qrs_y_thin_enabled": viterbi_non_qrs_y_thin_enabled,
            "viterbi_non_qrs_y_thin_kernel_px": viterbi_non_qrs_y_thin_kernel_px,
            "viterbi_non_qrs_y_thin_iterations": viterbi_non_qrs_y_thin_iterations,
            "viterbi_non_qrs_y_thin_min_fg_keep_ratio": viterbi_non_qrs_y_thin_min_fg_keep_ratio,
            "viterbi_non_qrs_y_thin_min_col_keep_ratio": viterbi_non_qrs_y_thin_min_col_keep_ratio,
            "viterbi_non_qrs_y_thin_max_fallback_attempts": viterbi_non_qrs_y_thin_max_fallback_attempts,
            "sampling_rate": sampling_rate,
            "time_per_pixel": time_per_pixel,
            "amplitude_per_pixel": amplitude_per_pixel,
            "debug_pipeline_files": sorted(debug_pipeline_files),
        }

        tasks = []
        for image_path, points_csv in filtered_items:
            task = dict(base_task)
            task["image_path"] = str(image_path)
            task["points_csv"] = str(points_csv)
            tasks.append(task)

        desc = f"Experiment ECG extractor (steps 1-7, workers={num_workers})"
        if num_workers == 1:
            iterator = tqdm(tasks, desc=desc)
            for task in iterator:
                result = _process_single_image(task)
                status = str(result.get("status", ""))
                if status == "processed":
                    processed += 1
                    per_image_viterbi_csv_error.append(result["viterbi_error"])
                elif status == "skipped":
                    skipped_images.append({"image": str(result["image"]), "reason": str(result["reason"])})
                else:
                    processing_errors.append({"image": str(result.get("image", "unknown")), "error": str(result.get("error", "unknown_error"))})
        else:
            with ProcessPoolExecutor(max_workers=num_workers) as executor:
                futures = [executor.submit(_process_single_image, task) for task in tasks]
                for future in tqdm(as_completed(futures), total=len(futures), desc=desc):
                    try:
                        result = future.result()
                    except Exception as exc:
                        processing_errors.append({"image": "unknown", "error": f"worker_exception: {exc}"})
                        continue
                    status = str(result.get("status", ""))
                    if status == "processed":
                        processed += 1
                        per_image_viterbi_csv_error.append(result["viterbi_error"])
                    elif status == "skipped":
                        skipped_images.append({"image": str(result["image"]), "reason": str(result["reason"])})
                    else:
                        processing_errors.append({"image": str(result.get("image", "unknown")), "error": str(result.get("error", "unknown_error"))})

    skipped_path = output_dir / "skipped_images.json"
    skipped_images = sorted(skipped_images, key=lambda item: item.get("image", ""))
    processing_errors = sorted(processing_errors, key=lambda item: item.get("image", ""))
    per_image_viterbi_csv_error = sorted(per_image_viterbi_csv_error, key=lambda item: item.get("image", ""))
    skipped_payload = {
        "total_images": int(len(image_files)),
        "processed_images": int(processed),
        "skipped_count": int(len(skipped_images)),
        "skipped_images": skipped_images,
    }
    skipped_path.write_text(json.dumps(skipped_payload, indent=2), encoding="utf-8")

    errors_path = output_dir / "processing_errors.json"
    errors_payload = {
        "total_images": int(len(image_files)),
        "processed_images": int(processed),
        "error_count": int(len(processing_errors)),
        "errors": processing_errors,
    }
    errors_path.write_text(json.dumps(errors_payload, indent=2), encoding="utf-8")

    viterbi_csv_error_path = output_dir / "viterbi_csv_error.json"
    viterbi_csv_error_payload = {
        "total_images": int(len(image_files)),
        "processed_images": int(processed),
        "per_image": per_image_viterbi_csv_error,
    }
    viterbi_csv_error_path.write_text(json.dumps(viterbi_csv_error_payload, indent=2), encoding="utf-8")
    tqdm.write(f"[prepare_extract_ecg_v1] Viterbi-vs-CSV per-image errors saved: {viterbi_csv_error_path}")


def run(cfg) -> None:
    _extract_experiment(cfg)
