from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import cv2
import numpy as np
import pandas as pd

from src.pipeline.config import PipelineConfigError, load_preset, merge_stage_config
from src.pipeline.extract_ecg import (
    DEFAULT_LEAD_ROWS,
    LEAD_ORDER,
    _apply_affine,
    _crop_horizontal_bounds,
    _crop_points,
    _estimate_alignment_angle_from_lead_rows,
    _filter_neighbor_x_outliers,
    _load_points,
    _map_points_from_canvas_to_image,
    _rotate_bound_with_matrix,
)
from src.utils.image import (
    align_image_by_longest_lines,
    crop_ecg_by_dense_region,
    crop_horizontal_ecg,
    suppress_dark_border_artifacts,
    threshold_by_bsearch_long_component,
)


def _cfg_section(cfg: Mapping[str, Any], key: str) -> dict[str, Any]:
    value = cfg.get(key, {})
    return dict(value) if isinstance(value, Mapping) else {}


def load_transform_config(preset_path: str | Path) -> dict[str, Any]:
    preset = load_preset(preset_path)
    preset["_path"] = str(Path(preset_path).expanduser().resolve())
    stage_cfg = _resolve_extract_stage_config(preset)
    return build_transform_config(stage_cfg)


def _resolve_extract_stage_config(preset: Mapping[str, Any]) -> dict[str, Any]:
    try:
        return merge_stage_config(preset, "extract_ecg")
    except PipelineConfigError:
        prepare_cfg = preset.get("prepare")
        if not isinstance(prepare_cfg, Mapping):
            raise
        if prepare_cfg.get("name") != "extract_ecg_dataset":
            raise
        params = prepare_cfg.get("params")
        if not isinstance(params, Mapping):
            raise
        extract_cfg = params.get("extract_ecg")
        if not isinstance(extract_cfg, Mapping):
            raise
        return dict(extract_cfg)


def build_transform_config(cfg: Mapping[str, Any]) -> dict[str, Any]:
    dense_crop_cfg = _cfg_section(cfg, "dense_crop")
    artifact_cfg = _cfg_section(cfg, "artifact_filter")
    bsearch_cfg = _cfg_section(cfg, "bsearch")
    contrast_cfg = _cfg_section(bsearch_cfg, "contrast_aware")
    outlier_cfg = _cfg_section(cfg, "outlier_filter")

    lead_rows_cfg = cfg.get("lead_rows")
    if lead_rows_cfg is None:
        lead_rows = [list(row) for row in DEFAULT_LEAD_ROWS]
    else:
        lead_rows = [[str(lead) for lead in row] for row in lead_rows_cfg]

    blur_ksize = int(bsearch_cfg.get("blur_ksize", 3))
    if blur_ksize > 0 and blur_ksize % 2 == 0:
        blur_ksize += 1

    return {
        "points_reference_width": float(cfg.get("points_reference_width", 1000)),
        "points_reference_height": float(cfg.get("points_reference_height", 600)),
        "lead_rows": lead_rows,
        "outlier_enabled": bool(outlier_cfg.get("enabled", True)),
        "outlier_mode": str(outlier_cfg.get("mode", "neighbor_x_gap")),
        "outlier_k": float(outlier_cfg.get("k", 6.0)),
        "outlier_min_points": int(outlier_cfg.get("min_points", 20)),
        "outlier_max_remove_ratio": float(outlier_cfg.get("max_remove_ratio", 0.15)),
        "dense_crop_step3_top_percent": int(dense_crop_cfg.get("step3_top_percent", 20)),
        "dense_crop_step3_expand_px": int(dense_crop_cfg.get("step3_expand_px", 10)),
        "dense_crop_step4_top_percent": int(dense_crop_cfg.get("step4_top_percent", 20)),
        "dense_crop_step4_expand_px": int(dense_crop_cfg.get("step4_expand_px", 0)),
        "dense_crop_trim_min_length_ratio": float(dense_crop_cfg.get("trim_min_length_ratio", 0.5)),
        "dense_crop_trim_min_retained_ratio": float(dense_crop_cfg.get("trim_min_retained_ratio", 0.8)),
        "dense_crop_trim_density_preserve_ratio": float(dense_crop_cfg.get("trim_density_preserve_ratio", 0.96)),
        "dense_crop_trim_density_profile_blur_kernel": int(
            dense_crop_cfg.get("trim_density_profile_blur_kernel", 31)
        ),
        "dense_crop_trim_expand_px": int(dense_crop_cfg.get("trim_expand_px", 0)),
        "dense_crop_thin_rod_filter_enabled": bool(dense_crop_cfg.get("thin_rod_filter_enabled", True)),
        "dense_crop_thin_rod_distance_thresh": float(dense_crop_cfg.get("thin_rod_distance_thresh", 2.0)),
        "dense_crop_thin_rod_recover_kernel": int(dense_crop_cfg.get("thin_rod_recover_kernel", 3)),
        "dense_crop_thin_rod_recover_iterations": int(
            dense_crop_cfg.get("thin_rod_recover_iterations", 1)
        ),
        "artifact_enabled": bool(artifact_cfg.get("enabled", True)),
        "artifact_dark_thresh": int(artifact_cfg.get("dark_thresh", 40)),
        "artifact_left_margin_ratio": float(artifact_cfg.get("left_margin_ratio", 0.06)),
        "artifact_right_margin_ratio": float(artifact_cfg.get("right_margin_ratio", 0.02)),
        "artifact_top_margin_ratio": float(artifact_cfg.get("top_margin_ratio", 0.02)),
        "artifact_bottom_margin_ratio": float(artifact_cfg.get("bottom_margin_ratio", 0.10)),
        "artifact_min_area": int(artifact_cfg.get("min_area", 1000)),
        "artifact_max_width_ratio": float(artifact_cfg.get("max_width_ratio", 0.18)),
        "artifact_max_height_ratio": float(artifact_cfg.get("max_height_ratio", 0.25)),
        "artifact_min_fill_ratio": float(artifact_cfg.get("min_fill_ratio", 0.35)),
        "bsearch_invert": bool(bsearch_cfg.get("invert", True)),
        "bsearch_min_len_ratio": float(bsearch_cfg.get("min_len_ratio", 0.80)),
        "bsearch_straight_eps": float(bsearch_cfg.get("straight_eps", 1.5)),
        "bsearch_blur_ksize": blur_ksize,
        "bsearch_max_iter": int(bsearch_cfg.get("max_iter", 12)),
        "bsearch_downscale_factor": float(bsearch_cfg.get("downscale_factor", 1.0)),
        "bsearch_use_dilation": bool(bsearch_cfg.get("use_dilation", True)),
        "bsearch_eval_dilation_kernel_size": int(bsearch_cfg.get("eval_dilation_kernel_size", 4)),
        "bsearch_eval_dilation_iterations": int(bsearch_cfg.get("eval_dilation_iterations", 2)),
        "bsearch_min_long_components": int(bsearch_cfg.get("min_long_components", 3)),
        "bsearch_mode": str(bsearch_cfg.get("mode", "score_search")),
        "bsearch_weight_bg": float(bsearch_cfg.get("weight_bg", 0.7)),
        "bsearch_weight_curve": float(bsearch_cfg.get("weight_curve", 0.3)),
        "bsearch_target_fg_ratio": float(bsearch_cfg.get("target_fg_ratio", 0.08)),
        "bsearch_coarse_step": int(bsearch_cfg.get("coarse_step", 8)),
        "bsearch_score_ignore_left_ratio": float(bsearch_cfg.get("score_ignore_left_ratio", 0.03)),
        "bsearch_score_ignore_right_ratio": float(bsearch_cfg.get("score_ignore_right_ratio", 0.03)),
        "bsearch_score_ignore_top_ratio": float(bsearch_cfg.get("score_ignore_top_ratio", 0.02)),
        "bsearch_score_ignore_bottom_ratio": float(bsearch_cfg.get("score_ignore_bottom_ratio", 0.12)),
        "bsearch_contrast_aware_enabled": bool(contrast_cfg.get("enabled", False)),
        "bsearch_contrast_aware_low": float(contrast_cfg.get("low_contrast", 0.30)),
        "bsearch_contrast_aware_high": float(contrast_cfg.get("high_contrast", 0.55)),
        "bsearch_contrast_aware_max_delta_threshold": int(
            contrast_cfg.get("max_delta_threshold", 10)
        ),
        "bsearch_contrast_aware_policy": str(contrast_cfg.get("policy", "balanced")),
    }


def clone_points(points_by_lead: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {lead: np.asarray(points, dtype=np.float32).copy() for lead, points in points_by_lead.items()}


def translated_points_to_df(points_by_lead: Mapping[str, np.ndarray]) -> pd.DataFrame:
    rows: list[dict[str, float | str]] = []
    for lead in LEAD_ORDER:
        points = points_by_lead.get(lead)
        if points is None or np.asarray(points).size == 0:
            continue
        for x, y in np.asarray(points, dtype=np.float32):
            rows.append({"lead": lead, "x": float(x), "y": float(y)})
    return pd.DataFrame(rows, columns=["lead", "x", "y"])


def _count_points_outside_bounds(
    points_by_lead: Mapping[str, np.ndarray],
    *,
    width: float,
    height: float,
) -> int:
    invalid = 0
    for points in points_by_lead.values():
        pts = np.asarray(points, dtype=np.float32)
        if pts.size == 0:
            continue
        mask = (
            np.isfinite(pts[:, 0])
            & np.isfinite(pts[:, 1])
            & (pts[:, 0] >= 0.0)
            & (pts[:, 0] < float(width))
            & (pts[:, 1] >= 0.0)
            & (pts[:, 1] < float(height))
        )
        invalid += int((~mask).sum())
    return invalid


def resolve_points_for_image(
    image_path: Path,
    points_csv: Path,
    *,
    points_reference_width: float,
    points_reference_height: float,
) -> tuple[dict[str, np.ndarray], str]:
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise RuntimeError(f"Unreadable image: {image_path}")

    raw_points = _load_points(points_csv)
    image_height, image_width = image.shape[:2]
    outside_reference = _count_points_outside_bounds(
        raw_points,
        width=points_reference_width,
        height=points_reference_height,
    )
    outside_image = _count_points_outside_bounds(
        raw_points,
        width=float(image_width),
        height=float(image_height),
    )

    if outside_reference == 0:
        mapped = _map_points_from_canvas_to_image(
            raw_points,
            image_width=float(image_width),
            image_height=float(image_height),
            canvas_width=points_reference_width,
            canvas_height=points_reference_height,
        )
        return mapped, "reference_canvas"

    if outside_image == 0:
        return clone_points(raw_points), "image_space"

    raise RuntimeError(
        "\n".join(
            [
                f"{points_csv.name} does not match either supported coordinate space.",
                f"Reference canvas: {points_reference_width:g}x{points_reference_height:g}, outside_count={outside_reference}",
                f"Image space: {image_width}x{image_height}, outside_count={outside_image}",
            ]
        )
    )


def translate_points_for_image(
    image_path: Path,
    points_csv: Path,
    *,
    points_reference_width: float,
    points_reference_height: float,
) -> dict[str, np.ndarray]:
    points, _ = resolve_points_for_image(
        image_path,
        points_csv,
        points_reference_width=points_reference_width,
        points_reference_height=points_reference_height,
    )
    return points


def recompute_transformed_case(
    image_path: Path,
    points_csv: Path,
    *,
    config: Mapping[str, Any],
) -> dict[str, Any]:
    translated_points, input_coordinate_space = resolve_points_for_image(
        image_path,
        points_csv,
        points_reference_width=float(config["points_reference_width"]),
        points_reference_height=float(config["points_reference_height"]),
    )
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise RuntimeError(f"Unreadable image: {image_path}")

    points = clone_points(translated_points)
    if bool(config["outlier_enabled"]) and str(config["outlier_mode"]) == "neighbor_x_gap":
        points = _filter_neighbor_x_outliers(
            points,
            k=float(config["outlier_k"]),
            min_points=int(config["outlier_min_points"]),
            max_remove_ratio=float(config["outlier_max_remove_ratio"]),
        )

    angle_from_rows, _ = _estimate_alignment_angle_from_lead_rows(
        points,
        lead_rows=[list(row) for row in config["lead_rows"]],
    )
    if angle_from_rows is None:
        aligned_image, _, _, _, fallback_debug = align_image_by_longest_lines(image)
        angle_used = 0.0
        if isinstance(fallback_debug, dict):
            angle_used = float(fallback_debug.get("angle_used", 0.0))
    else:
        angle_used = float(-angle_from_rows)
        aligned_image, _ = _rotate_bound_with_matrix(image, angle_used)

    _, affine = _rotate_bound_with_matrix(image, angle_used)
    points = {lead: _apply_affine(pts, affine) for lead, pts in points.items()}
    image = aligned_image

    crop_result = crop_ecg_by_dense_region(
        image,
        top_percent=int(config["dense_crop_step3_top_percent"]),
        block=4,
        pad=int(config["dense_crop_step3_expand_px"]),
        return_debug=True,
        thin_rod_filter_enabled=bool(config["dense_crop_thin_rod_filter_enabled"]),
        thin_rod_distance_thresh=float(config["dense_crop_thin_rod_distance_thresh"]),
        thin_rod_recover_kernel=int(config["dense_crop_thin_rod_recover_kernel"]),
        thin_rod_recover_iterations=int(config["dense_crop_thin_rod_recover_iterations"]),
    )
    image = np.asarray(crop_result[0])
    bbox = crop_result[1].get("bbox_pixels", {})
    points = _crop_points(
        points,
        left=int(bbox.get("x1", 0)),
        top=int(bbox.get("y1", 0)),
        width=image.shape[1],
        height=image.shape[0],
    )

    crop_result_2 = crop_ecg_by_dense_region(
        image,
        top_percent=int(config["dense_crop_step4_top_percent"]),
        block=16,
        pad=int(config["dense_crop_step4_expand_px"]),
        return_debug=True,
    )
    image = np.asarray(crop_result_2[0])
    bbox_2 = crop_result_2[1].get("bbox_pixels", {})
    points = _crop_points(
        points,
        left=int(bbox_2.get("x1", 0)),
        top=int(bbox_2.get("y1", 0)),
        width=image.shape[1],
        height=image.shape[0],
    )

    image_h = crop_horizontal_ecg(
        image,
        min_length_ratio=float(config["dense_crop_trim_min_length_ratio"]),
        min_width_after_crop_ratio=float(config["dense_crop_trim_min_retained_ratio"]),
        density_preserve_ratio=float(config["dense_crop_trim_density_preserve_ratio"]),
        density_profile_blur_kernel=int(config["dense_crop_trim_density_profile_blur_kernel"]),
        expand_px=int(config["dense_crop_trim_expand_px"]),
    )
    image_h_bounds, left_5, _ = _crop_horizontal_bounds(
        image,
        min_length_ratio=float(config["dense_crop_trim_min_length_ratio"]),
        min_width_after_crop_ratio=float(config["dense_crop_trim_min_retained_ratio"]),
        density_preserve_ratio=float(config["dense_crop_trim_density_preserve_ratio"]),
        density_profile_blur_kernel=int(config["dense_crop_trim_density_profile_blur_kernel"]),
        expand_px=int(config["dense_crop_trim_expand_px"]),
    )
    if image_h is None:
        image_h = image_h_bounds
    image = image_h
    points = _crop_points(points, left=left_5, top=0, width=image.shape[1], height=image.shape[0])

    image_t = crop_horizontal_ecg(
        image.T,
        min_length_ratio=float(config["dense_crop_trim_min_length_ratio"]),
        min_width_after_crop_ratio=float(config["dense_crop_trim_min_retained_ratio"]),
        density_preserve_ratio=float(config["dense_crop_trim_density_preserve_ratio"]),
        density_profile_blur_kernel=int(config["dense_crop_trim_density_profile_blur_kernel"]),
        expand_px=int(config["dense_crop_trim_expand_px"]),
    )
    image_t_bounds, top_6, _ = _crop_horizontal_bounds(
        image.T,
        min_length_ratio=float(config["dense_crop_trim_min_length_ratio"]),
        min_width_after_crop_ratio=float(config["dense_crop_trim_min_retained_ratio"]),
        density_preserve_ratio=float(config["dense_crop_trim_density_preserve_ratio"]),
        density_profile_blur_kernel=int(config["dense_crop_trim_density_profile_blur_kernel"]),
        expand_px=int(config["dense_crop_trim_expand_px"]),
    )
    if image_t is None:
        image_t = image_t_bounds
    image = image_t.T
    points = _crop_points(points, left=0, top=top_6, width=image.shape[1], height=image.shape[0])

    if bool(config["artifact_enabled"]):
        image = suppress_dark_border_artifacts(
            image,
            dark_thresh=int(config["artifact_dark_thresh"]),
            left_margin_ratio=float(config["artifact_left_margin_ratio"]),
            right_margin_ratio=float(config["artifact_right_margin_ratio"]),
            top_margin_ratio=float(config["artifact_top_margin_ratio"]),
            bottom_margin_ratio=float(config["artifact_bottom_margin_ratio"]),
            min_area=int(config["artifact_min_area"]),
            max_width_ratio=float(config["artifact_max_width_ratio"]),
            max_height_ratio=float(config["artifact_max_height_ratio"]),
            min_fill_ratio=float(config["artifact_min_fill_ratio"]),
        )

    final_prethreshold_img = image.copy()
    final_prethreshold_points = clone_points(points)

    threshold_result = threshold_by_bsearch_long_component(
        image,
        invert=bool(config["bsearch_invert"]),
        min_len_ratio=float(config["bsearch_min_len_ratio"]),
        straight_eps=float(config["bsearch_straight_eps"]),
        blur_ksize=int(config["bsearch_blur_ksize"]),
        max_iter=int(config["bsearch_max_iter"]),
        downscale_factor=float(config["bsearch_downscale_factor"]),
        use_dilation=bool(config["bsearch_use_dilation"]),
        eval_dilation_kernel_size=int(config["bsearch_eval_dilation_kernel_size"]),
        eval_dilation_iterations=int(config["bsearch_eval_dilation_iterations"]),
        min_long_components=int(config["bsearch_min_long_components"]),
        mode=str(config["bsearch_mode"]),
        weight_bg=float(config["bsearch_weight_bg"]),
        weight_curve=float(config["bsearch_weight_curve"]),
        target_fg_ratio=float(config["bsearch_target_fg_ratio"]),
        coarse_step=int(config["bsearch_coarse_step"]),
        score_ignore_left_ratio=float(config["bsearch_score_ignore_left_ratio"]),
        score_ignore_right_ratio=float(config["bsearch_score_ignore_right_ratio"]),
        score_ignore_top_ratio=float(config["bsearch_score_ignore_top_ratio"]),
        score_ignore_bottom_ratio=float(config["bsearch_score_ignore_bottom_ratio"]),
        contrast_aware_enabled=bool(config["bsearch_contrast_aware_enabled"]),
        contrast_aware_low=float(config["bsearch_contrast_aware_low"]),
        contrast_aware_high=float(config["bsearch_contrast_aware_high"]),
        contrast_aware_max_delta_threshold=int(config["bsearch_contrast_aware_max_delta_threshold"]),
        contrast_aware_policy=str(config["bsearch_contrast_aware_policy"]),
    )
    binary_img = threshold_result[1] if len(threshold_result) >= 2 and threshold_result[1] is not None else image.copy()

    return {
        "translated_points": translated_points,
        "input_coordinate_space": input_coordinate_space,
        "final_prethreshold_img": final_prethreshold_img,
        "final_prethreshold_points": final_prethreshold_points,
        "binary_img": binary_img,
    }
