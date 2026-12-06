from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import cv2
import numpy as np

from src.pipeline.lead_geometry import _crop_horizontal_bounds, _rotate_bound_with_matrix
from src.utils.image import (
    align_image_by_longest_lines,
    crop_ecg_by_dense_region,
    crop_horizontal_ecg,
    suppress_dark_border_artifacts,
)


def _coerce_config_section(value: Any) -> dict[str, Any]:
    if isinstance(value, Mapping):
        return dict(value)
    if value is not None and hasattr(value, "__dict__"):
        return {
            str(key): section_value
            for key, section_value in vars(value).items()
            if not str(key).startswith("_")
        }
    return {}


def _cfg_section(cfg: Mapping[str, Any], key: str) -> dict[str, Any]:
    value = _coerce_config_section(cfg).get(key, {})
    return _coerce_config_section(value)


def build_crop_and_rotate_config(cfg: Mapping[str, Any] | None) -> dict[str, Any]:
    raw = _coerce_config_section(cfg)
    dense_crop_cfg = _cfg_section(raw, "dense_crop")
    artifact_cfg = _cfg_section(raw, "artifact_filter")

    return {
        "enabled": bool(raw.get("enabled", False)),
        "alignment_method": str(raw.get("alignment_method", "longest_lines_then_helper")),
        "dense_crop_step3_top_percent": int(dense_crop_cfg.get("step3_top_percent", 30)),
        "dense_crop_step3_expand_px": int(dense_crop_cfg.get("step3_expand_px", 100)),
        "dense_crop_step4_top_percent": int(dense_crop_cfg.get("step4_top_percent", 25)),
        "dense_crop_step4_expand_px": int(dense_crop_cfg.get("step4_expand_px", 32)),
        "dense_crop_trim_min_length_ratio": float(dense_crop_cfg.get("trim_min_length_ratio", 0.7)),
        "dense_crop_trim_min_retained_ratio": float(dense_crop_cfg.get("trim_min_retained_ratio", 0.9)),
        "dense_crop_trim_density_preserve_ratio": float(dense_crop_cfg.get("trim_density_preserve_ratio", 1.0)),
        "dense_crop_trim_density_profile_blur_kernel": int(
            dense_crop_cfg.get("trim_density_profile_blur_kernel", 31)
        ),
        "dense_crop_trim_expand_px": int(dense_crop_cfg.get("trim_expand_px", 24)),
        "dense_crop_thin_rod_filter_enabled": bool(dense_crop_cfg.get("thin_rod_filter_enabled", True)),
        "dense_crop_thin_rod_distance_thresh": float(dense_crop_cfg.get("thin_rod_distance_thresh", 12.0)),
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
    }


def _normalize_gray_image(np_image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    image = np.asarray(np_image, dtype=np.uint8)
    if image.ndim == 2:
        gray = image
        rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    elif image.ndim == 3 and image.shape[2] >= 3:
        rgb = image[:, :, :3]
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    else:
        raise ValueError("Expected a grayscale or RGB image array.")
    return gray.copy(), rgb.copy()


def _resolve_rotation(
    gray_image: np.ndarray,
    rgb_image: np.ndarray,
    *,
    helper_module: Any,
    alignment_method: str,
) -> tuple[np.ndarray, float, str]:
    method_name = alignment_method.strip().lower()
    if method_name == "helper_then_longest_lines":
        method_order = ("helper", "longest_lines")
    elif method_name == "helper_only":
        method_order = ("helper",)
    elif method_name == "longest_lines_only":
        method_order = ("longest_lines",)
    else:
        method_order = ("longest_lines", "helper")

    for method in method_order:
        if method == "longest_lines":
            try:
                rotated_image, angle_used, _, _, _debug = align_image_by_longest_lines(gray_image)
                return np.asarray(rotated_image, dtype=np.uint8), float(angle_used), "longest_lines"
            except Exception:
                continue
        if method == "helper" and helper_module is not None and hasattr(helper_module, "get_rotation_angle"):
            try:
                rotation_angle = float(helper_module.get_rotation_angle(rgb_image.astype(np.uint8)))
            except Exception:
                continue
            if np.isfinite(rotation_angle):
                rotated_image, _ = _rotate_bound_with_matrix(gray_image, rotation_angle)
                return np.asarray(rotated_image, dtype=np.uint8), float(rotation_angle), "digitiser_helper"

    return gray_image.copy(), 0.0, "none"


def crop_and_rotate_image(
    np_image: np.ndarray,
    *,
    helper_module: Any,
    config: Mapping[str, Any] | None,
) -> tuple[np.ndarray, dict[str, Any]]:
    runtime_cfg = build_crop_and_rotate_config(config)
    gray_image, rgb_image = _normalize_gray_image(np_image)
    image, rotation_angle, alignment_source = _resolve_rotation(
        gray_image,
        rgb_image,
        helper_module=helper_module,
        alignment_method=str(runtime_cfg["alignment_method"]),
    )

    crop_result = crop_ecg_by_dense_region(
        image,
        top_percent=int(runtime_cfg["dense_crop_step3_top_percent"]),
        block=4,
        pad=int(runtime_cfg["dense_crop_step3_expand_px"]),
        return_debug=True,
        thin_rod_filter_enabled=bool(runtime_cfg["dense_crop_thin_rod_filter_enabled"]),
        thin_rod_distance_thresh=float(runtime_cfg["dense_crop_thin_rod_distance_thresh"]),
        thin_rod_recover_kernel=int(runtime_cfg["dense_crop_thin_rod_recover_kernel"]),
        thin_rod_recover_iterations=int(runtime_cfg["dense_crop_thin_rod_recover_iterations"]),
    )
    image = np.asarray(crop_result[0], dtype=np.uint8)

    crop_result_2 = crop_ecg_by_dense_region(
        image,
        top_percent=int(runtime_cfg["dense_crop_step4_top_percent"]),
        block=16,
        pad=int(runtime_cfg["dense_crop_step4_expand_px"]),
        return_debug=True,
    )
    image = np.asarray(crop_result_2[0], dtype=np.uint8)

    image_h = crop_horizontal_ecg(
        image,
        min_length_ratio=float(runtime_cfg["dense_crop_trim_min_length_ratio"]),
        min_width_after_crop_ratio=float(runtime_cfg["dense_crop_trim_min_retained_ratio"]),
        density_preserve_ratio=float(runtime_cfg["dense_crop_trim_density_preserve_ratio"]),
        density_profile_blur_kernel=int(runtime_cfg["dense_crop_trim_density_profile_blur_kernel"]),
        expand_px=int(runtime_cfg["dense_crop_trim_expand_px"]),
    )
    image_h_bounds, _, _ = _crop_horizontal_bounds(
        image,
        min_length_ratio=float(runtime_cfg["dense_crop_trim_min_length_ratio"]),
        min_width_after_crop_ratio=float(runtime_cfg["dense_crop_trim_min_retained_ratio"]),
        density_preserve_ratio=float(runtime_cfg["dense_crop_trim_density_preserve_ratio"]),
        density_profile_blur_kernel=int(runtime_cfg["dense_crop_trim_density_profile_blur_kernel"]),
        expand_px=int(runtime_cfg["dense_crop_trim_expand_px"]),
    )
    image = np.asarray(image_h if image_h is not None else image_h_bounds, dtype=np.uint8)

    image_t = crop_horizontal_ecg(
        image.T,
        min_length_ratio=float(runtime_cfg["dense_crop_trim_min_length_ratio"]),
        min_width_after_crop_ratio=float(runtime_cfg["dense_crop_trim_min_retained_ratio"]),
        density_preserve_ratio=float(runtime_cfg["dense_crop_trim_density_preserve_ratio"]),
        density_profile_blur_kernel=int(runtime_cfg["dense_crop_trim_density_profile_blur_kernel"]),
        expand_px=int(runtime_cfg["dense_crop_trim_expand_px"]),
    )
    image_t_bounds, _, _ = _crop_horizontal_bounds(
        image.T,
        min_length_ratio=float(runtime_cfg["dense_crop_trim_min_length_ratio"]),
        min_width_after_crop_ratio=float(runtime_cfg["dense_crop_trim_min_retained_ratio"]),
        density_preserve_ratio=float(runtime_cfg["dense_crop_trim_density_preserve_ratio"]),
        density_profile_blur_kernel=int(runtime_cfg["dense_crop_trim_density_profile_blur_kernel"]),
        expand_px=int(runtime_cfg["dense_crop_trim_expand_px"]),
    )
    image = np.asarray((image_t if image_t is not None else image_t_bounds).T, dtype=np.uint8)

    if bool(runtime_cfg["artifact_enabled"]):
        image = suppress_dark_border_artifacts(
            image,
            dark_thresh=int(runtime_cfg["artifact_dark_thresh"]),
            left_margin_ratio=float(runtime_cfg["artifact_left_margin_ratio"]),
            right_margin_ratio=float(runtime_cfg["artifact_right_margin_ratio"]),
            top_margin_ratio=float(runtime_cfg["artifact_top_margin_ratio"]),
            bottom_margin_ratio=float(runtime_cfg["artifact_bottom_margin_ratio"]),
            min_area=int(runtime_cfg["artifact_min_area"]),
            max_width_ratio=float(runtime_cfg["artifact_max_width_ratio"]),
            max_height_ratio=float(runtime_cfg["artifact_max_height_ratio"]),
            min_fill_ratio=float(runtime_cfg["artifact_min_fill_ratio"]),
        )

    metadata = {
        "rotation_angle_deg": float(rotation_angle),
        "alignment_source": alignment_source,
        "output_height_px": int(image.shape[0]),
        "output_width_px": int(image.shape[1]),
    }
    return np.asarray(image, dtype=np.uint8), metadata
