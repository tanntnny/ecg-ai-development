from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import torch

from src.pipeline.extract_ecg import (
    LEAD_ORDER,
    _build_emission_from_fg,
    _build_hint_bonus_matrix,
    _build_hint_track,
    _filter_neighbor_x_outliers,
)


def build_trace_config(raw_cfg: Mapping[str, Any] | None) -> dict[str, Any]:
    cfg = dict(raw_cfg or {})
    return {
        "x_outlier_k": float(cfg.get("x_outlier_k", 6.0)),
        "x_outlier_min_points": int(cfg.get("x_outlier_min_points", 20)),
        "x_outlier_max_remove_ratio": float(cfg.get("x_outlier_max_remove_ratio", 0.15)),
        "y_outlier_enabled": bool(cfg.get("y_outlier_enabled", True)),
        "y_outlier_window_px": int(cfg.get("y_outlier_window_px", 24)),
        "y_outlier_min_neighbors": int(cfg.get("y_outlier_min_neighbors", 5)),
        "y_outlier_mad_scale": float(cfg.get("y_outlier_mad_scale", 6.0)),
        "y_outlier_abs_thresh": float(cfg.get("y_outlier_abs_thresh", 12.0)),
        "y_outlier_max_remove_ratio": float(cfg.get("y_outlier_max_remove_ratio", 0.20)),
        "max_jump": int(cfg.get("max_jump", 120)),
        "smooth_penalty": float(cfg.get("smooth_penalty", 0.15)),
        "holding_penalty": float(cfg.get("holding_penalty", 0.05)),
        "holding_deadzone_px": int(cfg.get("holding_deadzone_px", 0)),
        "ink_bonus": float(cfg.get("ink_bonus", 20.0)),
        "hint_weight": float(cfg.get("hint_weight", 35.0)),
        "hint_flat_radius_px": int(cfg.get("hint_flat_radius_px", 5)),
        "hint_decay_px": float(cfg.get("hint_decay_px", 16.0)),
        "x_margin_px": int(cfg.get("x_margin_px", 6)),
        "y_margin_px": int(cfg.get("y_margin_px", 120)),
        "start_prior_weight": float(cfg.get("start_prior_weight", 0.8)),
        "end_prior_weight": float(cfg.get("end_prior_weight", 0.8)),
        "endpoint_window_px": int(cfg.get("endpoint_window_px", 12)),
        "min_trace_columns": int(cfg.get("min_trace_columns", 8)),
    }


def _median_y_per_x(points_xy: np.ndarray) -> np.ndarray:
    if points_xy.size == 0:
        return np.zeros((0, 2), dtype=np.float32)
    valid = np.isfinite(points_xy[:, 0]) & np.isfinite(points_xy[:, 1])
    pts = np.asarray(points_xy[valid], dtype=np.float32)
    if pts.size == 0:
        return np.zeros((0, 2), dtype=np.float32)
    x_rounded = np.round(pts[:, 0]).astype(np.int32)
    order = np.argsort(x_rounded, kind="mergesort")
    x_rounded = x_rounded[order]
    y_sorted = pts[:, 1][order]
    uniq_x, starts = np.unique(x_rounded, return_index=True)
    med_y = np.empty((uniq_x.shape[0],), dtype=np.float32)
    for index, start in enumerate(starts):
        end = starts[index + 1] if index + 1 < starts.shape[0] else x_rounded.shape[0]
        med_y[index] = float(np.median(y_sorted[start:end]))
    return np.column_stack([uniq_x.astype(np.float32), med_y]).astype(np.float32, copy=False)


def _filter_local_y_outliers(
    points_xy: np.ndarray,
    *,
    window_px: int,
    min_neighbors: int,
    mad_scale: float,
    abs_thresh: float,
    max_remove_ratio: float,
) -> tuple[np.ndarray, int]:
    pts = np.asarray(points_xy, dtype=np.float32)
    if pts.size == 0 or pts.shape[0] < max(int(min_neighbors), 3):
        return pts, 0
    x = pts[:, 0].astype(np.float64)
    y = pts[:, 1].astype(np.float64)
    keep = np.ones((pts.shape[0],), dtype=bool)
    radius = max(int(window_px), 1)
    for index in range(pts.shape[0]):
        left = np.searchsorted(x, x[index] - radius, side="left")
        right = np.searchsorted(x, x[index] + radius, side="right")
        if right - left < int(min_neighbors):
            continue
        local_y = y[left:right]
        med_y = float(np.median(local_y))
        mad_y = float(np.median(np.abs(local_y - med_y)))
        threshold = max(float(abs_thresh), float(mad_scale) * mad_y)
        if abs(float(y[index]) - med_y) > threshold:
            keep[index] = False
    removed = int(np.count_nonzero(~keep))
    if removed <= 0:
        return pts, 0
    if float(removed) / float(max(pts.shape[0], 1)) > float(max_remove_ratio):
        return pts, 0
    return pts[keep], removed


def _points_from_lead_mask(mask_np: np.ndarray, label_value: int) -> np.ndarray:
    rows, cols = np.where(mask_np == int(label_value))
    if rows.size == 0:
        return np.zeros((0, 2), dtype=np.float32)
    points_xy = np.column_stack([cols.astype(np.float32), rows.astype(np.float32)])
    return _median_y_per_x(points_xy)


def _endpoint_prior(hint_track: np.ndarray, *, from_start: bool, window_px: int) -> float | None:
    valid_x = np.flatnonzero(np.isfinite(hint_track))
    if valid_x.size == 0:
        return None
    window = max(int(window_px), 1)
    if from_start:
        anchor = valid_x[0]
        region = hint_track[anchor : min(anchor + window, hint_track.shape[0])]
    else:
        anchor = valid_x[-1]
        region = hint_track[max(0, anchor - window + 1) : anchor + 1]
    valid_region = region[np.isfinite(region)]
    if valid_region.size == 0:
        return None
    return float(np.median(valid_region))


def _viterbi_trace_with_priors(
    emission: np.ndarray,
    *,
    y_center: int,
    max_jump: int,
    smooth_penalty: float,
    holding_penalty: float,
    holding_deadzone_px: int,
    start_prior: float | None,
    end_prior: float | None,
    start_prior_weight: float,
    end_prior_weight: float,
) -> np.ndarray:
    h, w = emission.shape
    if h == 0 or w == 0:
        return np.zeros((0,), dtype=np.int32)
    dp = np.full((h, w), -np.inf, dtype=np.float32)
    bp = np.zeros((h, w), dtype=np.int32)
    ys = np.arange(h, dtype=np.int32)

    dp[:, 0] = emission[:, 0]
    if start_prior is not None:
        dp[:, 0] -= np.abs(ys.astype(np.float32) - float(start_prior)) * float(start_prior_weight)

    center_dist = np.abs(int(y_center) - ys)
    deadzone = max(0, int(holding_deadzone_px))
    eff = np.maximum(0, center_dist - deadzone)
    hold_cost = (eff.astype(np.float32) ** 2) * float(holding_penalty)
    jump = max(1, int(max_jump))

    for x in range(1, w):
        prev_col = dp[:, x - 1]
        for y in range(h):
            y0 = max(0, y - jump)
            y1 = min(h, y + jump + 1)
            cand_ys = ys[y0:y1]
            cand_scores = prev_col[y0:y1]
            trans = np.abs(cand_ys - y).astype(np.float32) * float(smooth_penalty)
            scores = cand_scores - trans - hold_cost[y]
            best_idx = int(np.argmax(scores))
            dp[y, x] = emission[y, x] + scores[best_idx]
            bp[y, x] = int(cand_ys[best_idx])

    final_scores = dp[:, -1].copy()
    if end_prior is not None:
        final_scores -= np.abs(ys.astype(np.float32) - float(end_prior)) * float(end_prior_weight)
    path = np.zeros((w,), dtype=np.int32)
    path[-1] = int(np.argmax(final_scores))
    for x in range(w - 2, -1, -1):
        path[x] = int(bp[path[x + 1], x + 1])
    return path


def _trace_path_to_signal(
    path_xy: np.ndarray,
    *,
    sec_per_pixel: float,
    mv_per_pixel: float,
    short_length_sec: float,
    long_length_sec: float,
    sampling_rate: int,
) -> np.ndarray | None:
    if path_xy.shape[0] < 2:
        return None
    x_band = path_xy[:, 0].astype(np.float64)
    y_band = path_xy[:, 1].astype(np.float64)
    valid = np.isfinite(x_band) & np.isfinite(y_band)
    if int(np.count_nonzero(valid)) < 2:
        return None
    x_band = x_band[valid]
    y_band = y_band[valid]
    order = np.argsort(x_band, kind="mergesort")
    x_band = x_band[order]
    y_band = y_band[order]
    times = x_band * float(sec_per_pixel)
    duration = float(times[-1] - times[0])
    if duration <= 0:
        return None
    y_center = float(np.median(y_band))
    amplitudes = -(y_band - y_center) * float(mv_per_pixel)
    total_seconds = float(long_length_sec if duration > (long_length_sec / 2.0) else short_length_sec)
    values_needed = max(int(total_seconds * int(sampling_rate)), 1)
    uniform_times = np.linspace(times[0], times[-1], values_needed)
    uniform_amplitudes = np.interp(uniform_times, times, amplitudes).astype(np.float32)
    return uniform_amplitudes


def _lead_trace_from_mask(
    *,
    mask_np: np.ndarray,
    label_value: int,
    trace_cfg: Mapping[str, Any],
) -> tuple[np.ndarray | None, dict[str, Any]]:
    raw_points = _points_from_lead_mask(mask_np, label_value)
    metadata: dict[str, Any] = {
        "raw_points": int(raw_points.shape[0]),
        "removed_x_outliers": 0,
        "removed_y_outliers": 0,
        "fallback_reason": None,
    }
    if raw_points.shape[0] < 2:
        metadata["fallback_reason"] = "insufficient_mask_points"
        return None, metadata

    x_filtered = _filter_neighbor_x_outliers(
        {"lead": raw_points},
        k=float(trace_cfg["x_outlier_k"]),
        min_points=int(trace_cfg["x_outlier_min_points"]),
        max_remove_ratio=float(trace_cfg["x_outlier_max_remove_ratio"]),
    )["lead"]
    metadata["removed_x_outliers"] = int(max(raw_points.shape[0] - x_filtered.shape[0], 0))

    y_filtered = x_filtered
    removed_y = 0
    if bool(trace_cfg["y_outlier_enabled"]):
        y_filtered, removed_y = _filter_local_y_outliers(
            x_filtered,
            window_px=int(trace_cfg["y_outlier_window_px"]),
            min_neighbors=int(trace_cfg["y_outlier_min_neighbors"]),
            mad_scale=float(trace_cfg["y_outlier_mad_scale"]),
            abs_thresh=float(trace_cfg["y_outlier_abs_thresh"]),
            max_remove_ratio=float(trace_cfg["y_outlier_max_remove_ratio"]),
        )
    metadata["removed_y_outliers"] = int(removed_y)
    if y_filtered.shape[0] < 2:
        metadata["fallback_reason"] = "insufficient_points_after_filtering"
        return None, metadata

    hint_track = _build_hint_track(y_filtered, width=mask_np.shape[1])
    valid_x = np.flatnonzero(np.isfinite(hint_track))
    if valid_x.shape[0] < int(trace_cfg["min_trace_columns"]):
        metadata["fallback_reason"] = "insufficient_trace_columns"
        return None, metadata

    x0 = max(int(valid_x[0]) - int(trace_cfg["x_margin_px"]), 0)
    x1 = min(int(valid_x[-1]) + int(trace_cfg["x_margin_px"]) + 1, mask_np.shape[1])
    y_values = y_filtered[:, 1]
    y0 = max(int(np.floor(float(np.min(y_values)))) - int(trace_cfg["y_margin_px"]), 0)
    y1 = min(int(np.ceil(float(np.max(y_values)))) + int(trace_cfg["y_margin_px"]) + 1, mask_np.shape[0])
    if x1 - x0 < 2 or y1 - y0 < 2:
        metadata["fallback_reason"] = "degenerate_trace_roi"
        return None, metadata

    fg_roi = np.where(mask_np[y0:y1, x0:x1] == int(label_value), 255, 0).astype(np.uint8)
    if int(np.count_nonzero(fg_roi)) <= 0:
        metadata["fallback_reason"] = "empty_foreground_roi"
        return None, metadata
    emission_roi = _build_emission_from_fg(fg_roi, ink_bonus=float(trace_cfg["ink_bonus"]))
    hint_seg = hint_track[x0:x1] - float(y0)
    emission_roi += _build_hint_bonus_matrix(
        height=(y1 - y0),
        hint_track=hint_seg,
        hint_weight=float(trace_cfg["hint_weight"]),
        hint_flat_radius_px=int(trace_cfg["hint_flat_radius_px"]),
        hint_decay_px=float(trace_cfg["hint_decay_px"]),
    )
    valid_hint_local = hint_seg[np.isfinite(hint_seg)]
    if valid_hint_local.size == 0:
        metadata["fallback_reason"] = "missing_hint_track"
        return None, metadata
    y_center = int(np.clip(np.round(np.median(valid_hint_local)), 0, (y1 - y0) - 1))
    start_prior = _endpoint_prior(
        hint_track[x0:x1] - float(y0),
        from_start=True,
        window_px=int(trace_cfg["endpoint_window_px"]),
    )
    end_prior = _endpoint_prior(
        hint_track[x0:x1] - float(y0),
        from_start=False,
        window_px=int(trace_cfg["endpoint_window_px"]),
    )
    path_local = _viterbi_trace_with_priors(
        emission_roi,
        y_center=y_center,
        max_jump=int(trace_cfg["max_jump"]),
        smooth_penalty=float(trace_cfg["smooth_penalty"]),
        holding_penalty=float(trace_cfg["holding_penalty"]),
        holding_deadzone_px=int(trace_cfg["holding_deadzone_px"]),
        start_prior=start_prior,
        end_prior=end_prior,
        start_prior_weight=float(trace_cfg["start_prior_weight"]),
        end_prior_weight=float(trace_cfg["end_prior_weight"]),
    )
    x_global = np.arange(x0, x1, dtype=np.float32)
    path_xy = np.column_stack([x_global, path_local.astype(np.float32) + float(y0)]).astype(np.float32, copy=False)
    metadata.update(
        {
            "x_bounds": [int(x0), int(x1)],
            "y_bounds": [int(y0), int(y1)],
            "start_prior": None if start_prior is None else float(start_prior + y0),
            "end_prior": None if end_prior is None else float(end_prior + y0),
            "path_columns": int(path_xy.shape[0]),
        }
    )
    return path_xy, metadata


def extract_waveforms_from_segmentation_mask(
    rotated_image: torch.Tensor,
    mask_tensor: torch.Tensor,
    helper_module: Any,
    trace_cfg: Mapping[str, Any] | None,
) -> tuple[dict[str, np.ndarray | None], dict[str, Any]]:
    _ = rotated_image
    cfg = build_trace_config(trace_cfg)
    if mask_tensor.ndim == 3:
        mask_np = mask_tensor.squeeze(0).detach().cpu().numpy()
    else:
        mask_np = mask_tensor.detach().cpu().numpy()
    mask_np = np.asarray(mask_np, dtype=np.uint8)

    signal_masks_cropped, _, _ = helper_module.cut_binary(mask_tensor, rotated_image)
    x_pixel_list = [mask.shape[2] for mask in signal_masks_cropped.values() if mask is not None]
    if not x_pixel_list:
        return (
            {lead: None for lead in lead_order_from_mapping(getattr(helper_module, "LEAD_LABEL_MAPPING", None))},
            {"status": "failed", "reason": "no_lead_masks_detected", "leads": {}},
        )

    x_pixel_list_median = float(np.median(x_pixel_list))
    width_values = [value for value in x_pixel_list if value < 2 * x_pixel_list_median]
    x_pixel_list_below_2x_median_mean = float(np.mean(width_values if width_values else x_pixel_list))
    sec_per_pixel = 2.5 / x_pixel_list_below_2x_median_mean
    mm_per_pixel = 25.0 * sec_per_pixel
    sec_per_pixel = mm_per_pixel / 25.0
    mv_per_pixel = mm_per_pixel / 10.0

    signal_values: dict[str, np.ndarray | None] = {}
    metadata: dict[str, Any] = {
        "status": "ok",
        "sec_per_pixel": float(sec_per_pixel),
        "mv_per_pixel": float(mv_per_pixel),
        "postprocess_mode": "viterbi_trace",
        "leads": {},
    }
    lead_mapping = getattr(helper_module, "LEAD_LABEL_MAPPING", None)
    for lead in lead_order_from_mapping(lead_mapping):
        label_value = int(lead_mapping[lead])
        path_xy, lead_meta = _lead_trace_from_mask(mask_np=mask_np, label_value=label_value, trace_cfg=cfg)
        if path_xy is None:
            signal_values[lead] = None
            lead_meta["status"] = "fallback"
            metadata["leads"][lead] = lead_meta
            continue
        signal = _trace_path_to_signal(
            path_xy,
            sec_per_pixel=sec_per_pixel,
            mv_per_pixel=mv_per_pixel,
            short_length_sec=float(helper_module.SHORT_SIGNAL_LENGTH_SEC),
            long_length_sec=float(helper_module.LONG_SIGNAL_LENGTH_SEC),
            sampling_rate=int(helper_module.FREQUENCY),
        )
        if signal is None or signal.size == 0:
            signal_values[lead] = None
            lead_meta["status"] = "fallback"
            lead_meta["fallback_reason"] = "degenerate_signal"
        else:
            signal_values[lead] = signal.astype(np.float32, copy=False)
            lead_meta["status"] = "traced"
            lead_meta["signal_samples"] = int(signal.shape[0])
        metadata["leads"][lead] = lead_meta
    metadata["fallback_leads"] = [
        lead for lead, lead_meta in metadata["leads"].items() if str(lead_meta.get("status")) == "fallback"
    ]
    return signal_values, metadata


def lead_order_from_mapping(mapping: Mapping[str, int] | None) -> tuple[str, ...]:
    if not mapping:
        return tuple(LEAD_ORDER)
    ordered = sorted(((int(value), str(key)) for key, value in mapping.items()), key=lambda item: item[0])
    return tuple(lead for _, lead in ordered)
