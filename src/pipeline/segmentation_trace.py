from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from PIL import Image, ImageDraw
import torch

from src.pipeline.lead_geometry import _filter_neighbor_x_outliers
from src.pipeline.leads import LEAD_COLORS, LEAD_ORDER
from src.pipeline.viterbi_trace import (
    _build_emission_from_fg,
    _build_hint_bonus_matrix,
    _build_hint_track,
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


def build_trace_debug_config(raw_cfg: Mapping[str, Any] | None) -> dict[str, Any]:
    cfg = dict(raw_cfg or {})
    raw_debug = cfg.get("debug") if isinstance(cfg.get("debug"), Mapping) else {}
    debug = dict(raw_debug or {})
    record_ids = _normalize_debug_record_ids(debug.get("record_ids"))
    max_records = max(0, int(debug.get("max_records", 0)))
    return {
        "enabled": bool(debug.get("enabled", False)),
        "record_ids": record_ids,
        "max_records": max_records,
    }


def _normalize_debug_record_ids(values: Any) -> list[str]:
    if values is None:
        return []
    if isinstance(values, str):
        text = values.strip()
        return [text] if text else []
    if isinstance(values, (list, tuple, set)):
        out: list[str] = []
        for value in values:
            text = str(value).strip()
            if text and text not in out:
                out.append(text)
        return out
    text = str(values).strip()
    return [text] if text else []


def _timer() -> float:
    return time.perf_counter()


def _elapsed_sec(started: float) -> float:
    return round(time.perf_counter() - started, 6)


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
) -> tuple[np.ndarray | None, dict[str, Any], dict[str, Any]]:
    lead_debug: dict[str, Any] = {}
    timings: dict[str, float] = {}

    started = _timer()
    raw_points = _points_from_lead_mask(mask_np, label_value)
    timings["points_from_mask_sec"] = _elapsed_sec(started)
    lead_debug["raw_points_xy"] = raw_points

    metadata: dict[str, Any] = {
        "raw_points": int(raw_points.shape[0]),
        "removed_x_outliers": 0,
        "removed_y_outliers": 0,
        "fallback_reason": None,
    }
    if raw_points.shape[0] < 2:
        metadata["fallback_reason"] = "insufficient_mask_points"
        metadata["timings_sec"] = timings
        return None, metadata, lead_debug

    started = _timer()
    x_filtered = _filter_neighbor_x_outliers(
        {"lead": raw_points},
        k=float(trace_cfg["x_outlier_k"]),
        min_points=int(trace_cfg["x_outlier_min_points"]),
        max_remove_ratio=float(trace_cfg["x_outlier_max_remove_ratio"]),
    )["lead"]
    timings["x_outlier_filter_sec"] = _elapsed_sec(started)
    metadata["removed_x_outliers"] = int(max(raw_points.shape[0] - x_filtered.shape[0], 0))
    lead_debug["x_filtered_points_xy"] = x_filtered

    y_filtered = x_filtered
    removed_y = 0
    started = _timer()
    if bool(trace_cfg["y_outlier_enabled"]):
        y_filtered, removed_y = _filter_local_y_outliers(
            x_filtered,
            window_px=int(trace_cfg["y_outlier_window_px"]),
            min_neighbors=int(trace_cfg["y_outlier_min_neighbors"]),
            mad_scale=float(trace_cfg["y_outlier_mad_scale"]),
            abs_thresh=float(trace_cfg["y_outlier_abs_thresh"]),
            max_remove_ratio=float(trace_cfg["y_outlier_max_remove_ratio"]),
        )
    timings["y_outlier_filter_sec"] = _elapsed_sec(started)
    metadata["removed_y_outliers"] = int(removed_y)
    lead_debug["y_filtered_points_xy"] = y_filtered
    if y_filtered.shape[0] < 2:
        metadata["fallback_reason"] = "insufficient_points_after_filtering"
        metadata["timings_sec"] = timings
        return None, metadata, lead_debug

    started = _timer()
    hint_track = _build_hint_track(y_filtered, width=mask_np.shape[1])
    timings["hint_track_sec"] = _elapsed_sec(started)
    lead_debug["hint_track"] = hint_track
    valid_x = np.flatnonzero(np.isfinite(hint_track))
    if valid_x.shape[0] < int(trace_cfg["min_trace_columns"]):
        metadata["fallback_reason"] = "insufficient_trace_columns"
        metadata["timings_sec"] = timings
        return None, metadata, lead_debug

    started = _timer()
    x0 = max(int(valid_x[0]) - int(trace_cfg["x_margin_px"]), 0)
    x1 = min(int(valid_x[-1]) + int(trace_cfg["x_margin_px"]) + 1, mask_np.shape[1])
    y_values = y_filtered[:, 1]
    y0 = max(int(np.floor(float(np.min(y_values)))) - int(trace_cfg["y_margin_px"]), 0)
    y1 = min(int(np.ceil(float(np.max(y_values)))) + int(trace_cfg["y_margin_px"]) + 1, mask_np.shape[0])
    timings["roi_build_sec"] = _elapsed_sec(started)
    lead_debug["x_bounds"] = [int(x0), int(x1)]
    lead_debug["y_bounds"] = [int(y0), int(y1)]
    if x1 - x0 < 2 or y1 - y0 < 2:
        metadata["fallback_reason"] = "degenerate_trace_roi"
        metadata["timings_sec"] = timings
        return None, metadata, lead_debug

    fg_roi = np.where(mask_np[y0:y1, x0:x1] == int(label_value), 255, 0).astype(np.uint8)
    if int(np.count_nonzero(fg_roi)) <= 0:
        metadata["fallback_reason"] = "empty_foreground_roi"
        metadata["timings_sec"] = timings
        return None, metadata, lead_debug

    started = _timer()
    emission_roi = _build_emission_from_fg(fg_roi, ink_bonus=float(trace_cfg["ink_bonus"]))
    hint_seg = hint_track[x0:x1] - float(y0)
    hint_bonus_roi = _build_hint_bonus_matrix(
        height=(y1 - y0),
        hint_track=hint_seg,
        hint_weight=float(trace_cfg["hint_weight"]),
        hint_flat_radius_px=int(trace_cfg["hint_flat_radius_px"]),
        hint_decay_px=float(trace_cfg["hint_decay_px"]),
    )
    emission_roi = emission_roi + hint_bonus_roi
    timings["emission_build_sec"] = _elapsed_sec(started)
    lead_debug["fg_roi"] = fg_roi
    lead_debug["emission_roi"] = emission_roi
    lead_debug["hint_bonus_roi"] = hint_bonus_roi
    lead_debug["hint_seg"] = hint_seg

    valid_hint_local = hint_seg[np.isfinite(hint_seg)]
    if valid_hint_local.size == 0:
        metadata["fallback_reason"] = "missing_hint_track"
        metadata["timings_sec"] = timings
        return None, metadata, lead_debug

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

    started = _timer()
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
    timings["viterbi_dp_sec"] = _elapsed_sec(started)
    x_global = np.arange(x0, x1, dtype=np.float32)
    path_xy = np.column_stack([x_global, path_local.astype(np.float32) + float(y0)]).astype(np.float32, copy=False)
    lead_debug["path_local"] = path_local
    lead_debug["path_xy"] = path_xy
    metadata.update(
        {
            "x_bounds": [int(x0), int(x1)],
            "y_bounds": [int(y0), int(y1)],
            "start_prior": None if start_prior is None else float(start_prior + y0),
            "end_prior": None if end_prior is None else float(end_prior + y0),
            "path_columns": int(path_xy.shape[0]),
            "timings_sec": timings,
        }
    )
    return path_xy, metadata, lead_debug


def _tensor_to_image_np(image: torch.Tensor) -> np.ndarray:
    array = image.detach().cpu().numpy()
    if array.ndim == 3:
        array = np.transpose(array, (1, 2, 0))
    array = np.asarray(array, dtype=np.uint8)
    if array.ndim == 2:
        return np.stack([array, array, array], axis=-1)
    if array.shape[2] == 1:
        return np.repeat(array, 3, axis=2)
    return array


def _overlay_segmentation_mask(base_rgb: np.ndarray, mask_np: np.ndarray, lead_mapping: Mapping[str, int] | None) -> np.ndarray:
    canvas = np.array(base_rgb, copy=True)
    if lead_mapping:
        for lead, label_value in lead_mapping.items():
            coords = mask_np == int(label_value)
            if not bool(np.any(coords)):
                continue
            color = np.asarray(LEAD_COLORS.get(lead, (255, 0, 0)), dtype=np.uint8)
            blended = ((canvas[coords].astype(np.uint16) * 3) + (color.astype(np.uint16) * 2)) // 5
            canvas[coords] = blended.astype(np.uint8)
    return canvas


def _save_image(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array).save(path)


def _normalize_float_image(array: np.ndarray) -> np.ndarray:
    values = np.asarray(array, dtype=np.float32)
    if values.size == 0:
        return np.zeros((1, 1), dtype=np.uint8)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return np.zeros(values.shape, dtype=np.uint8)
    vmin = float(np.min(finite))
    vmax = float(np.max(finite))
    if vmax <= vmin:
        return np.zeros(values.shape, dtype=np.uint8)
    scaled = np.clip((values - vmin) / (vmax - vmin), 0.0, 1.0)
    return np.round(scaled * 255.0).astype(np.uint8)


def _draw_polyline(draw: ImageDraw.ImageDraw, points_xy: np.ndarray, *, color: tuple[int, int, int], width: int = 2) -> None:
    if points_xy.shape[0] < 2:
        return
    draw.line([tuple(map(float, point)) for point in points_xy], fill=color, width=width)


def _draw_points(draw: ImageDraw.ImageDraw, points_xy: np.ndarray, *, color: tuple[int, int, int], radius: int = 1) -> None:
    if points_xy.size == 0:
        return
    stride = max(int(np.ceil(points_xy.shape[0] / 500.0)), 1)
    for x_coord, y_coord in points_xy[::stride]:
        x0 = float(x_coord) - radius
        y0 = float(y_coord) - radius
        x1 = float(x_coord) + radius
        y1 = float(y_coord) + radius
        draw.ellipse((x0, y0, x1, y1), fill=color)


def _build_trace_overlay_image(
    rotated_rgb: np.ndarray,
    mask_np: np.ndarray,
    lead_mapping: Mapping[str, int] | None,
    lead_debug_payload: dict[str, dict[str, Any]],
) -> np.ndarray:
    base = _overlay_segmentation_mask(rotated_rgb, mask_np, lead_mapping)
    image = Image.fromarray(base)
    draw = ImageDraw.Draw(image)
    for lead, payload in lead_debug_payload.items():
        path_xy = np.asarray(payload.get("path_xy", []), dtype=np.float32)
        if path_xy.size == 0:
            continue
        color = LEAD_COLORS.get(lead, (255, 0, 0))
        _draw_polyline(draw, path_xy, color=color, width=2)
    return np.asarray(image, dtype=np.uint8)


def _build_lead_roi_overlay(
    rotated_rgb: np.ndarray,
    mask_np: np.ndarray,
    lead: str,
    label_value: int,
    lead_debug_payload: dict[str, Any],
) -> np.ndarray | None:
    x_bounds = lead_debug_payload.get("x_bounds")
    y_bounds = lead_debug_payload.get("y_bounds")
    if not isinstance(x_bounds, list) or not isinstance(y_bounds, list) or len(x_bounds) != 2 or len(y_bounds) != 2:
        return None
    x0, x1 = int(x_bounds[0]), int(x_bounds[1])
    y0, y1 = int(y_bounds[0]), int(y_bounds[1])
    if x1 <= x0 or y1 <= y0:
        return None
    roi_rgb = rotated_rgb[y0:y1, x0:x1].copy()
    roi_mask = np.where(mask_np[y0:y1, x0:x1] == int(label_value), 255, 0).astype(np.uint8)
    coords = roi_mask > 0
    color = np.asarray(LEAD_COLORS.get(lead, (255, 0, 0)), dtype=np.uint8)
    if bool(np.any(coords)):
        blended = ((roi_rgb[coords].astype(np.uint16) * 3) + (color.astype(np.uint16) * 2)) // 5
        roi_rgb[coords] = blended.astype(np.uint8)

    image = Image.fromarray(roi_rgb)
    draw = ImageDraw.Draw(image)
    raw_points = np.asarray(lead_debug_payload.get("raw_points_xy", []), dtype=np.float32)
    x_filtered = np.asarray(lead_debug_payload.get("x_filtered_points_xy", []), dtype=np.float32)
    y_filtered = np.asarray(lead_debug_payload.get("y_filtered_points_xy", []), dtype=np.float32)
    path_xy = np.asarray(lead_debug_payload.get("path_xy", []), dtype=np.float32)
    if raw_points.size > 0:
        raw_points = raw_points.copy()
        raw_points[:, 0] -= float(x0)
        raw_points[:, 1] -= float(y0)
        _draw_points(draw, raw_points, color=(255, 255, 0), radius=1)
    if x_filtered.size > 0:
        x_filtered = x_filtered.copy()
        x_filtered[:, 0] -= float(x0)
        x_filtered[:, 1] -= float(y0)
        _draw_points(draw, x_filtered, color=(255, 165, 0), radius=1)
    if y_filtered.size > 0:
        y_filtered = y_filtered.copy()
        y_filtered[:, 0] -= float(x0)
        y_filtered[:, 1] -= float(y0)
        _draw_points(draw, y_filtered, color=(80, 220, 140), radius=1)
    if path_xy.size > 0:
        path_xy = path_xy.copy()
        path_xy[:, 0] -= float(x0)
        path_xy[:, 1] -= float(y0)
        _draw_polyline(draw, path_xy, color=(255, 0, 255), width=2)
    hint_seg = np.asarray(lead_debug_payload.get("hint_seg", []), dtype=np.float32)
    if hint_seg.size > 0:
        hint_points = []
        for x_index, y_value in enumerate(hint_seg):
            if np.isfinite(y_value):
                hint_points.append((float(x_index), float(y_value)))
        if len(hint_points) >= 2:
            draw.line(hint_points, fill=(0, 255, 255), width=1)
    return np.asarray(image, dtype=np.uint8)


def _points_to_json(points_xy: np.ndarray) -> list[list[float]]:
    if points_xy.size == 0:
        return []
    return [[round(float(x_coord), 4), round(float(y_coord), 4)] for x_coord, y_coord in np.asarray(points_xy)]


def _float_list(values: np.ndarray) -> list[float | None]:
    array = np.asarray(values, dtype=np.float32)
    out: list[float | None] = []
    for value in array.tolist():
        if value is None:
            out.append(None)
        elif np.isfinite(value):
            out.append(round(float(value), 4))
        else:
            out.append(None)
    return out


def _json_ready(obj: Any) -> Any:
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {str(key): _json_ready(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_json_ready(value) for value in obj]
    return str(obj)


def _write_trace_debug_artifacts(
    *,
    debug_dir: Path,
    rotated_rgb: np.ndarray,
    mask_np: np.ndarray,
    lead_mapping: Mapping[str, int] | None,
    trace_cfg: Mapping[str, Any],
    trace_debug_cfg: Mapping[str, Any],
    metadata: dict[str, Any],
    lead_debug_payload: dict[str, dict[str, Any]],
) -> None:
    debug_dir.mkdir(parents=True, exist_ok=True)
    leads_dir = debug_dir / "leads"
    leads_dir.mkdir(parents=True, exist_ok=True)

    _save_image(debug_dir / "rotated_input.png", rotated_rgb)
    _save_image(debug_dir / "segmentation_mask.png", _overlay_segmentation_mask(np.full_like(rotated_rgb, 255), mask_np, lead_mapping))
    _save_image(
        debug_dir / "viterbi_trace_overlay.png",
        _build_trace_overlay_image(rotated_rgb, mask_np, lead_mapping, lead_debug_payload),
    )

    label_counts: dict[str, int] = {}
    unique_values, counts = np.unique(mask_np, return_counts=True)
    for value, count in zip(unique_values.tolist(), counts.tolist()):
        label_counts[str(int(value))] = int(count)

    segmentation_summary = {
        "mask_shape": list(mask_np.shape),
        "label_pixel_counts": label_counts,
        "lead_mapping": {str(key): int(value) for key, value in (lead_mapping or {}).items()},
    }
    (debug_dir / "segmentation_summary.json").write_text(
        json.dumps(_json_ready(segmentation_summary), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    debug_payload = {
        "trace_config": dict(trace_cfg),
        "trace_debug_config": dict(trace_debug_cfg),
        "metadata": metadata,
        "segmentation_summary": segmentation_summary,
        "leads": {},
    }
    for lead, payload in lead_debug_payload.items():
        debug_payload["leads"][lead] = {
            "raw_points_xy": _points_to_json(np.asarray(payload.get("raw_points_xy", []), dtype=np.float32)),
            "x_filtered_points_xy": _points_to_json(np.asarray(payload.get("x_filtered_points_xy", []), dtype=np.float32)),
            "y_filtered_points_xy": _points_to_json(np.asarray(payload.get("y_filtered_points_xy", []), dtype=np.float32)),
            "path_xy": _points_to_json(np.asarray(payload.get("path_xy", []), dtype=np.float32)),
            "hint_track": _float_list(np.asarray(payload.get("hint_track", []), dtype=np.float32)),
            "hint_seg": _float_list(np.asarray(payload.get("hint_seg", []), dtype=np.float32)),
            "x_bounds": payload.get("x_bounds"),
            "y_bounds": payload.get("y_bounds"),
            "emission_shape": list(np.asarray(payload.get("emission_roi", []), dtype=np.float32).shape),
            "fg_roi_shape": list(np.asarray(payload.get("fg_roi", []), dtype=np.uint8).shape),
        }
        roi_overlay = _build_lead_roi_overlay(
            rotated_rgb,
            mask_np,
            lead,
            int((lead_mapping or {}).get(lead, 0)),
            payload,
        )
        if roi_overlay is not None:
            _save_image(leads_dir / f"{lead}_roi_overlay.png", roi_overlay)
        emission_roi = np.asarray(payload.get("emission_roi", []), dtype=np.float32)
        if emission_roi.size > 0:
            _save_image(leads_dir / f"{lead}_emission.png", _normalize_float_image(emission_roi))
        fg_roi = np.asarray(payload.get("fg_roi", []), dtype=np.uint8)
        if fg_roi.size > 0:
            _save_image(leads_dir / f"{lead}_mask.png", fg_roi)

    (debug_dir / "trace_debug.json").write_text(
        json.dumps(_json_ready(debug_payload), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def extract_waveforms_from_segmentation_mask(
    rotated_image: torch.Tensor,
    mask_tensor: torch.Tensor,
    helper_module: Any,
    trace_cfg: Mapping[str, Any] | None,
    *,
    debug_dir: Path | None = None,
) -> tuple[dict[str, np.ndarray | None], dict[str, Any]]:
    cfg = build_trace_config(trace_cfg)
    trace_debug_cfg = build_trace_debug_config(trace_cfg)
    if mask_tensor.ndim == 3:
        mask_np = mask_tensor.squeeze(0).detach().cpu().numpy()
    else:
        mask_np = mask_tensor.detach().cpu().numpy()
    mask_np = np.asarray(mask_np, dtype=np.uint8)

    timings: dict[str, float] = {}
    cut_binary_started = _timer()
    signal_masks_cropped, _, _ = helper_module.cut_binary(mask_tensor, rotated_image)
    timings["cut_binary_sec"] = _elapsed_sec(cut_binary_started)

    x_pixel_list = [mask.shape[2] for mask in signal_masks_cropped.values() if mask is not None]
    if not x_pixel_list:
        return (
            {lead: None for lead in lead_order_from_mapping(getattr(helper_module, "LEAD_LABEL_MAPPING", None))},
            {"status": "failed", "reason": "no_lead_masks_detected", "leads": {}, "timings_sec": timings},
        )

    scale_started = _timer()
    x_pixel_list_median = float(np.median(x_pixel_list))
    width_values = [value for value in x_pixel_list if value < 2 * x_pixel_list_median]
    x_pixel_list_below_2x_median_mean = float(np.mean(width_values if width_values else x_pixel_list))
    sec_per_pixel = 2.5 / x_pixel_list_below_2x_median_mean
    mm_per_pixel = 25.0 * sec_per_pixel
    sec_per_pixel = mm_per_pixel / 25.0
    mv_per_pixel = mm_per_pixel / 10.0
    timings["scale_estimation_sec"] = _elapsed_sec(scale_started)

    signal_values: dict[str, np.ndarray | None] = {}
    metadata: dict[str, Any] = {
        "status": "ok",
        "sec_per_pixel": float(sec_per_pixel),
        "mv_per_pixel": float(mv_per_pixel),
        "postprocess_mode": "viterbi_trace",
        "leads": {},
        "timings_sec": timings,
    }
    lead_debug_payload: dict[str, dict[str, Any]] = {}
    lead_mapping = getattr(helper_module, "LEAD_LABEL_MAPPING", None)
    for lead in lead_order_from_mapping(lead_mapping):
        lead_started = _timer()
        label_value = int(lead_mapping[lead])
        path_xy, lead_meta, lead_debug = _lead_trace_from_mask(mask_np=mask_np, label_value=label_value, trace_cfg=cfg)
        if path_xy is None:
            signal_values[lead] = None
            lead_meta["status"] = "fallback"
            lead_meta.setdefault("timings_sec", {})
            lead_meta["timings_sec"]["per_lead_total_sec"] = _elapsed_sec(lead_started)
            metadata["leads"][lead] = lead_meta
            lead_debug_payload[lead] = lead_debug
            continue
        started = _timer()
        signal = _trace_path_to_signal(
            path_xy,
            sec_per_pixel=sec_per_pixel,
            mv_per_pixel=mv_per_pixel,
            short_length_sec=float(helper_module.SHORT_SIGNAL_LENGTH_SEC),
            long_length_sec=float(helper_module.LONG_SIGNAL_LENGTH_SEC),
            sampling_rate=int(helper_module.FREQUENCY),
        )
        lead_meta.setdefault("timings_sec", {})
        lead_meta["timings_sec"]["signal_resample_sec"] = _elapsed_sec(started)
        if signal is None or signal.size == 0:
            signal_values[lead] = None
            lead_meta["status"] = "fallback"
            lead_meta["fallback_reason"] = "degenerate_signal"
        else:
            signal_values[lead] = signal.astype(np.float32, copy=False)
            lead_meta["status"] = "traced"
            lead_meta["signal_samples"] = int(signal.shape[0])
        lead_meta["timings_sec"]["per_lead_total_sec"] = _elapsed_sec(lead_started)
        metadata["leads"][lead] = lead_meta
        lead_debug_payload[lead] = lead_debug
    metadata["fallback_leads"] = [
        lead for lead, lead_meta in metadata["leads"].items() if str(lead_meta.get("status")) == "fallback"
    ]

    if debug_dir is not None:
        metadata["debug_dir"] = str(debug_dir.resolve())
        _write_trace_debug_artifacts(
            debug_dir=debug_dir,
            rotated_rgb=_tensor_to_image_np(rotated_image),
            mask_np=mask_np,
            lead_mapping=lead_mapping,
            trace_cfg=cfg,
            trace_debug_cfg=trace_debug_cfg,
            metadata=metadata,
            lead_debug_payload=lead_debug_payload,
        )
    return signal_values, metadata


def lead_order_from_mapping(mapping: Mapping[str, int] | None) -> tuple[str, ...]:
    if not mapping:
        return tuple(LEAD_ORDER)
    ordered = sorted(((int(value), str(key)) for key, value in mapping.items()), key=lambda item: item[0])
    return tuple(lead for _, lead in ordered)
