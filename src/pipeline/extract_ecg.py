from __future__ import annotations

import json
import math
import os
import re
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import cast

import cv2
import numpy as np
import pandas as pd
from scipy.io import wavfile
from tqdm import tqdm

from src.utils.image import (
    align_image_by_longest_lines,
    crop_ecg_by_dense_region,
    crop_horizontal_ecg,
    crop_horizontal_bounds,
    suppress_dark_border_artifacts,
    threshold_by_bsearch_long_component,
)


LEAD_ORDER = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
DEFAULT_LEAD_ROWS = [
    ["I", "aVR", "V1", "V4"],
    ["II", "aVL", "V2", "V5"],
    ["III", "aVF", "V3", "V6"],
]
LEAD_COLORS = {
    "I": (255, 80, 80),
    "II": (80, 200, 80),
    "III": (80, 140, 255),
    "aVR": (230, 170, 60),
    "aVL": (160, 90, 230),
    "aVF": (70, 210, 210),
    "V1": (255, 120, 30),
    "V2": (255, 60, 140),
    "V3": (80, 220, 140),
    "V4": (40, 180, 255),
    "V5": (200, 120, 255),
    "V6": (120, 180, 60),
}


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


def _to_rgb(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return np.stack([img, img, img], axis=-1)
    return img


def _rotate_bound_with_matrix(gray: np.ndarray, angle_deg: float) -> tuple[np.ndarray, np.ndarray]:
    h, w = gray.shape[:2]
    cx, cy = (w / 2.0, h / 2.0)
    m = cv2.getRotationMatrix2D((cx, cy), angle_deg, 1.0)
    cosv = abs(m[0, 0])
    sinv = abs(m[0, 1])
    new_w = int(h * sinv + w * cosv)
    new_h = int(h * cosv + w * sinv)
    m[0, 2] += (new_w / 2.0) - cx
    m[1, 2] += (new_h / 2.0) - cy
    rotated = cv2.warpAffine(
        gray,
        m,
        (new_w, new_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255),
    )
    return rotated, m


def _apply_affine(points_xy: np.ndarray, m: np.ndarray) -> np.ndarray:
    if points_xy.size == 0:
        return points_xy
    ones = np.ones((points_xy.shape[0], 1), dtype=np.float64)
    homo = np.concatenate([points_xy.astype(np.float64), ones], axis=1)
    out = homo @ m.T
    return out.astype(np.float32)


def _crop_points(points_by_lead: dict[str, np.ndarray], left: int, top: int, width: int, height: int) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    right = left + width
    bottom = top + height
    for lead, pts in points_by_lead.items():
        if pts.size == 0:
            out[lead] = pts
            continue
        mask = (
            (pts[:, 0] >= left)
            & (pts[:, 0] < right)
            & (pts[:, 1] >= top)
            & (pts[:, 1] < bottom)
        )
        cropped = pts[mask].copy()
        if cropped.size > 0:
            cropped[:, 0] -= float(left)
            cropped[:, 1] -= float(top)
        out[lead] = cropped
    return out


def _crop_horizontal_bounds(
    img: np.ndarray,
    min_length_ratio: float = 0.6,
    border_strength_thresh: float = 0.25,
    min_width_after_crop_ratio: float = 0.8,
    density_preserve_ratio: float = 0.96,
    density_profile_blur_kernel: int = 31,
    expand_px: int = 0,
) -> tuple[np.ndarray, int, int]:
    return crop_horizontal_bounds(
        img,
        min_length_ratio=min_length_ratio,
        border_strength_thresh=border_strength_thresh,
        min_width_after_crop_ratio=min_width_after_crop_ratio,
        density_preserve_ratio=density_preserve_ratio,
        density_profile_blur_kernel=density_profile_blur_kernel,
        expand_px=expand_px,
    )


def _draw_points(
    img: np.ndarray,
    points_by_lead: dict[str, np.ndarray],
    connect_points: bool,
    line_thickness: int,
    point_radius: int,
) -> np.ndarray:
    canvas = _to_rgb(img).copy()
    h, w = canvas.shape[:2]
    if canvas.dtype != np.uint8:
        canvas = np.clip(canvas, 0, 255).astype(np.uint8)

    for lead in LEAD_ORDER:
        pts = points_by_lead.get(lead)
        if pts is None or pts.size == 0:
            continue
        color = LEAD_COLORS.get(lead, (255, 0, 0))
        mask = (
            np.isfinite(pts[:, 0])
            & np.isfinite(pts[:, 1])
            & (pts[:, 0] >= 0)
            & (pts[:, 0] < w)
            & (pts[:, 1] >= 0)
            & (pts[:, 1] < h)
        )
        pts_valid = pts[mask]
        if pts_valid.size == 0:
            continue

        pts_int = np.round(pts_valid).astype(np.int32)
        if connect_points and pts_int.shape[0] >= 2:
            cv2.polylines(canvas, [pts_int.reshape(-1, 1, 2)], False, color, max(line_thickness, 1), cv2.LINE_AA)

        if point_radius > 0:
            stride = max(int(math.ceil(pts_int.shape[0] / 1200.0)), 1)
            for p in pts_int[::stride]:
                cv2.circle(canvas, (int(p[0]), int(p[1])), point_radius, color, -1, cv2.LINE_AA)

    return canvas


def _trim_edge_lead_wraparound_points(
    pts: np.ndarray,
    min_points: int = 200,
    y_mad_scale: float = 6.0,
    min_abs_y_offset: float = 40.0,
    min_boundary_dx: float = 25.0,
    min_boundary_dy: float = 25.0,
    max_trim_points: int = 80,
    max_trim_ratio: float = 0.08,
) -> np.ndarray:
    # Some source CSVs prepend/append a small fragment from a neighboring row.
    # Those fragments sit far from the lead's dominant y band and are separated
    # from the true trace by a large x/y jump at the sequence boundary.
    if pts.size == 0 or pts.ndim != 2 or pts.shape[0] < max(int(min_points), 3):
        return pts

    trimmed = pts
    for _ in range(2):
        x = trimmed[:, 0].astype(np.float64)
        y = trimmed[:, 1].astype(np.float64)
        valid = np.isfinite(x) & np.isfinite(y)
        if not bool(np.any(valid)):
            return np.zeros((0, 2), dtype=np.float32)
        if not bool(np.all(valid)):
            trimmed = trimmed[valid]
            x = trimmed[:, 0].astype(np.float64)
            y = trimmed[:, 1].astype(np.float64)

        n = x.shape[0]
        if n < max(int(min_points), 3):
            return trimmed

        med_y = float(np.median(y))
        mad_y = float(np.median(np.abs(y - med_y)))
        y_thresh = max(float(min_abs_y_offset), float(y_mad_scale) * mad_y)
        max_trim = max(1, min(int(max_trim_points), int(math.ceil(float(max_trim_ratio) * float(n)))))

        changed = False

        start_trim = 0
        while start_trim < n and abs(float(y[start_trim]) - med_y) > y_thresh:
            start_trim += 1
        if 0 < start_trim < n and start_trim <= max_trim:
            boundary_dx = abs(float(x[start_trim]) - float(x[start_trim - 1]))
            boundary_dy = abs(float(y[start_trim]) - float(y[start_trim - 1]))
            if boundary_dx >= float(min_boundary_dx) and boundary_dy >= float(min_boundary_dy):
                trimmed = trimmed[start_trim:]
                changed = True

        if changed:
            continue

        end_trim = 0
        while end_trim < n and abs(float(y[n - 1 - end_trim]) - med_y) > y_thresh:
            end_trim += 1
        if 0 < end_trim < n and end_trim <= max_trim:
            boundary_idx = n - end_trim
            boundary_dx = abs(float(x[boundary_idx]) - float(x[boundary_idx - 1]))
            boundary_dy = abs(float(y[boundary_idx]) - float(y[boundary_idx - 1]))
            if boundary_dx >= float(min_boundary_dx) and boundary_dy >= float(min_boundary_dy):
                trimmed = trimmed[:boundary_idx]
                changed = True

        if not changed:
            break

    return np.asarray(trimmed, dtype=np.float32)


def _load_points(
    csv_path: Path,
    canvas_width: float | None = None,
    canvas_height: float | None = None,
) -> dict[str, np.ndarray]:
    df: pd.DataFrame = pd.read_csv(csv_path)
    required = {"lead", "x", "y"}
    cols = {c.lower(): c for c in df.columns}
    if not required.issubset(cols.keys()):
        raise ValueError(f"{csv_path} must contain columns: lead,x,y")
    df = df.rename(columns={cols["lead"]: "lead", cols["x"]: "x", cols["y"]: "y"})

    df["x"] = pd.to_numeric(df["x"], errors="coerce")
    df["y"] = pd.to_numeric(df["y"], errors="coerce")
    finite_mask = np.isfinite(df["x"].to_numpy(dtype=np.float64)) & np.isfinite(df["y"].to_numpy(dtype=np.float64))
    if not bool(np.all(finite_mask)):
        invalid = int((~finite_mask).sum())
        raise ValueError(f"{csv_path.name} contains {invalid} non-finite x/y values")

    if canvas_width is not None and canvas_height is not None:
        w = float(canvas_width)
        h = float(canvas_height)
        out_of_bounds = (
            (df["x"] < 0.0)
            | (df["x"] >= w)
            | (df["y"] < 0.0)
            | (df["y"] >= h)
        )
        if bool(out_of_bounds.any()):
            invalid = int(out_of_bounds.sum())
            raise ValueError(
                f"{csv_path.name} has {invalid} points outside [0,{w:g})x[0,{h:g}) canvas bounds"
            )

    lead_str = df["lead"].astype(str)
    ii_mask = lead_str == "II"
    if bool(ii_mask.any()):
        ii_y = df.loc[ii_mask, "y"].to_numpy(dtype=np.float64)
        if ii_y.size >= 50:
            row2_ref_medians: list[float] = []
            for ref_lead in ("aVL", "V2", "V5"):
                ref_mask = lead_str == ref_lead
                if not bool(ref_mask.any()):
                    continue
                ref_y = df.loc[ref_mask, "y"].to_numpy(dtype=np.float64)
                ref_y = ref_y[np.isfinite(ref_y)]
                if ref_y.size == 0:
                    continue
                row2_ref_medians.append(float(np.median(ref_y)))

            if row2_ref_medians:
                ii_y = ii_y[np.isfinite(ii_y)]
                if ii_y.size >= 50:
                    y_spread = float(np.percentile(ii_y, 95.0) - np.percentile(ii_y, 5.0))
                    if y_spread > 120.0:
                        ys_sorted = np.sort(ii_y)
                        gaps = np.diff(ys_sorted)
                        if gaps.size > 0:
                            split_idx = int(np.argmax(gaps))
                            max_gap = float(gaps[split_idx])
                            if max_gap >= 25.0:
                                split_thr = 0.5 * float(ys_sorted[split_idx] + ys_sorted[split_idx + 1])
                                y_low_med = float(np.median(ii_y[ii_y <= split_thr]))
                                y_high_med = float(np.median(ii_y[ii_y > split_thr]))
                                if np.isfinite(y_low_med) and np.isfinite(y_high_med) and y_high_med > y_low_med:
                                    target_row2_y = float(np.median(np.asarray(row2_ref_medians, dtype=np.float64)))
                                    keep_low = abs(y_low_med - target_row2_y) <= abs(y_high_med - target_row2_y)
                                    if keep_low:
                                        df = df.loc[~ii_mask | (df["y"] <= split_thr)]
                                    else:
                                        df = df.loc[~ii_mask | (df["y"] > split_thr)]

    out: dict[str, np.ndarray] = {}
    for lead in LEAD_ORDER:
        sub = df[df["lead"].astype(str) == lead]
        if len(sub) == 0:
            out[lead] = np.zeros((0, 2), dtype=np.float32)
            continue
        pts = np.asarray(sub[["x", "y"]], dtype=np.float32)
        pts = _trim_edge_lead_wraparound_points(pts)
        out[lead] = pts
    return out


def _estimate_alignment_angle_from_lead_rows(
    points_by_lead: dict[str, np.ndarray],
    lead_rows: list[list[str]],
) -> tuple[float | None, dict[str, object]]:
    row_angles: list[float] = []
    row_weights: list[float] = []
    row_debug: list[dict[str, object]] = []

    for ridx, row_leads in enumerate(lead_rows):
        medians: list[tuple[float, float]] = []
        used_leads: list[str] = []
        for lead in row_leads:
            pts = points_by_lead.get(str(lead))
            if pts is None or pts.size == 0:
                continue
            x = pts[:, 0].astype(np.float64)
            y = pts[:, 1].astype(np.float64)
            valid = np.isfinite(x) & np.isfinite(y)
            if not np.any(valid):
                continue
            x_valid = x[valid]
            y_valid = y[valid]
            med_x = float(np.median(x_valid))
            med_y = float(np.median(y_valid))
            if not (np.isfinite(med_x) and np.isfinite(med_y)):
                continue
            medians.append((med_x, med_y))
            used_leads.append(str(lead))

        if len(medians) < 2:
            row_debug.append(
                {
                    "row_index": int(ridx),
                    "leads": [str(ld) for ld in row_leads],
                    "used_leads": used_leads,
                    "angle_deg": None,
                    "weight": 0.0,
                    "reason": "insufficient_lead_medians",
                }
            )
            continue

        arr = np.asarray(medians, dtype=np.float64)
        x_arr = arr[:, 0]
        y_arr = arr[:, 1]
        x_span = float(np.max(x_arr) - np.min(x_arr))
        if x_span < 1e-6:
            row_debug.append(
                {
                    "row_index": int(ridx),
                    "leads": [str(ld) for ld in row_leads],
                    "used_leads": used_leads,
                    "angle_deg": None,
                    "weight": 0.0,
                    "reason": "degenerate_x_span",
                }
            )
            continue

        slope, _ = np.polyfit(x_arr, y_arr, 1)
        angle_deg = float(np.degrees(np.arctan(float(slope))))
        weight = max(float(x_span), 1.0) * max(float(len(medians)), 1.0)

        row_angles.append(angle_deg)
        row_weights.append(weight)
        row_debug.append(
            {
                "row_index": int(ridx),
                "leads": [str(ld) for ld in row_leads],
                "used_leads": used_leads,
                "angle_deg": float(angle_deg),
                "weight": float(weight),
                "x_span": float(x_span),
            }
        )

    if not row_angles:
        return None, {
            "method": "row_median_leads",
            "row_details": row_debug,
            "reason": "no_valid_rows",
        }

    angles = np.asarray(row_angles, dtype=np.float64)
    weights = np.asarray(row_weights, dtype=np.float64)
    center = float(np.median(angles))
    dev = np.abs(angles - center)
    mad = float(np.median(dev))
    if mad > 1e-6:
        keep = dev <= (3.0 * 1.4826 * mad)
        if np.any(keep):
            angles = angles[keep]
            weights = weights[keep]

    final_angle = float(np.average(angles, weights=weights))
    return final_angle, {
        "method": "row_median_leads",
        "row_details": row_debug,
        "angle_used": float(final_angle),
    }


def _map_points_from_canvas_to_image(
    points_by_lead: dict[str, np.ndarray],
    image_width: float,
    image_height: float,
    canvas_width: float,
    canvas_height: float,
) -> dict[str, np.ndarray]:
    image_aspect = float(image_width) / max(float(image_height), 1e-6)
    canvas_aspect = float(canvas_width) / max(float(canvas_height), 1e-6)

    if image_aspect > canvas_aspect:
        draw_width = float(canvas_width)
        draw_height = float(canvas_width) / max(image_aspect, 1e-6)
        draw_x = 0.0
        draw_y = (float(canvas_height) - draw_height) / 2.0
    else:
        draw_width = float(canvas_height) * image_aspect
        draw_height = float(canvas_height)
        draw_x = (float(canvas_width) - draw_width) / 2.0
        draw_y = 0.0

    scale_x = float(image_width) / max(draw_width, 1e-6)
    scale_y = float(image_height) / max(draw_height, 1e-6)

    out: dict[str, np.ndarray] = {}
    for lead, pts in points_by_lead.items():
        if pts.size == 0:
            out[lead] = pts
            continue

        mapped = pts.astype(np.float32, copy=True)
        mapped[:, 0] = (mapped[:, 0] - draw_x) * scale_x
        mapped[:, 1] = (mapped[:, 1] - draw_y) * scale_y

        mask = (
            np.isfinite(mapped[:, 0])
            & np.isfinite(mapped[:, 1])
            & (mapped[:, 0] >= 0.0)
            & (mapped[:, 0] < float(image_width))
            & (mapped[:, 1] >= 0.0)
            & (mapped[:, 1] < float(image_height))
        )
        out[lead] = mapped[mask]

    return out


def _filter_neighbor_x_outliers(
    points_by_lead: dict[str, np.ndarray],
    k: float,
    min_points: int,
    max_remove_ratio: float,
) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}

    for lead, pts in points_by_lead.items():
        if pts.size == 0 or pts.shape[0] < max(int(min_points), 1):
            out[lead] = pts
            continue

        order = np.argsort(pts[:, 0], kind="mergesort")
        pts_sorted = pts[order]
        x = pts_sorted[:, 0].astype(np.float64)
        n = x.shape[0]
        if n < 3:
            out[lead] = pts
            continue

        dx = np.diff(x)
        dx_pos = dx[dx > 0]
        if dx_pos.size == 0:
            out[lead] = pts
            continue

        med_dx = float(np.median(dx_pos))
        mad_dx = float(np.median(np.abs(dx_pos - med_dx)))
        robust_sigma = 1.4826 * mad_dx

        if robust_sigma <= 1e-9:
            q95 = float(np.quantile(dx_pos, 0.95))
            dx_thresh = max(q95, med_dx)
        else:
            dx_thresh = med_dx + float(k) * robust_sigma

        dx_prev = np.empty(n, dtype=np.float64)
        dx_next = np.empty(n, dtype=np.float64)
        dx_prev[0] = np.inf
        dx_prev[1:] = dx
        dx_next[-1] = np.inf
        dx_next[:-1] = dx

        is_outlier = np.zeros(n, dtype=bool)
        is_outlier[0] = dx_next[0] > dx_thresh
        is_outlier[-1] = dx_prev[-1] > dx_thresh
        if n > 2:
            is_outlier[1:-1] = (dx_prev[1:-1] > dx_thresh) & (dx_next[1:-1] > dx_thresh)

        removed = int(np.count_nonzero(is_outlier))
        if removed == 0:
            out[lead] = pts
            continue

        remove_ratio = float(removed) / float(n)
        if remove_ratio > float(max_remove_ratio):
            out[lead] = pts
            continue

        kept_sorted = pts_sorted[~is_outlier]
        out[lead] = kept_sorted.astype(np.float32, copy=False)

    return out


def _build_hint_track(points_xy: np.ndarray, width: int) -> np.ndarray:
    track = np.full(max(int(width), 0), np.nan, dtype=np.float32)
    if points_xy.size == 0 or width <= 0:
        return track

    x = points_xy[:, 0]
    y = points_xy[:, 1]
    mask = np.isfinite(x) & np.isfinite(y)
    if not np.any(mask):
        return track

    xi = np.round(x[mask]).astype(np.int32)
    yi = y[mask].astype(np.float32)
    mask_bounds = (xi >= 0) & (xi < width)
    xi = xi[mask_bounds]
    yi = yi[mask_bounds]
    if xi.size == 0:
        return track

    order = np.argsort(xi, kind="mergesort")
    xi = xi[order]
    yi = yi[order]
    uniq_x, starts = np.unique(xi, return_index=True)
    med_y = np.empty(uniq_x.shape[0], dtype=np.float32)
    for i, start in enumerate(starts):
        end = starts[i + 1] if i + 1 < starts.shape[0] else xi.shape[0]
        med_y[i] = float(np.median(yi[start:end]))

    if uniq_x.size == 1:
        track[int(uniq_x[0])] = med_y[0]
        return track

    x_full = np.arange(int(uniq_x[0]), int(uniq_x[-1]) + 1, dtype=np.int32)
    interp_y = np.interp(x_full.astype(np.float64), uniq_x.astype(np.float64), med_y.astype(np.float64)).astype(np.float32)
    track[x_full] = interp_y
    return track


def _build_base_emission(gray_img: np.ndarray, ink_bonus: float) -> np.ndarray:
    if gray_img.ndim == 3:
        gray = cv2.cvtColor(gray_img, cv2.COLOR_BGR2GRAY)
    else:
        gray = gray_img

    fg = _foreground_mask_from_gray(gray)
    return _build_emission_from_fg(fg, ink_bonus=ink_bonus)


def _foreground_mask_from_gray(gray: np.ndarray) -> np.ndarray:
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    white_ratio = float(np.mean(bw > 0))
    fg = bw if white_ratio <= 0.5 else (255 - bw)
    return fg.astype(np.uint8, copy=False)


def _build_emission_from_fg(fg: np.ndarray, ink_bonus: float) -> np.ndarray:
    if fg.size == 0:
        return np.zeros((0, 0), dtype=np.float32)

    fg_u8 = fg.astype(np.uint8, copy=False)
    fg_f = fg_u8.astype(np.float32) / 255.0
    dist = cv2.distanceTransform((255 - fg_u8).astype(np.uint8), cv2.DIST_L2, 5).astype(np.float32)
    emission = fg_f * float(ink_bonus) - dist
    emission -= float(np.min(emission))
    peak = float(np.max(emission))
    if peak > 1e-6:
        emission /= peak
    emission *= 100.0
    return emission.astype(np.float32)


def _build_non_qrs_thinned_emission(
    gray_img: np.ndarray,
    ink_bonus: float,
    kernel_px: int,
    iterations: int,
    min_fg_keep_ratio: float,
    min_col_keep_ratio: float,
    max_fallback_attempts: int,
) -> np.ndarray | None:
    if gray_img.ndim == 3:
        gray = cv2.cvtColor(gray_img, cv2.COLOR_BGR2GRAY)
    else:
        gray = gray_img

    fg = _foreground_mask_from_gray(gray)
    fg_before = int(np.count_nonzero(fg))
    if fg_before <= 0:
        return None

    k0 = max(int(kernel_px), 1)
    it0 = max(int(iterations), 1)
    max_attempts = max(int(max_fallback_attempts), 0)

    candidates = [
        (k0, it0),
        (k0, max(1, it0 - 1)),
        (max(2, k0 - 1), 1),
        (2, 1),
    ]
    seen: set[tuple[int, int]] = set()
    deduped: list[tuple[int, int]] = []
    for c in candidates:
        if c in seen:
            continue
        seen.add(c)
        deduped.append(c)

    for k, it in deduped[: max_attempts + 1]:
        if k <= 1:
            continue

        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, int(k)))
        fg_eroded = cv2.erode(fg, kernel, iterations=int(it))

        fg_after = int(np.count_nonzero(fg_eroded))
        keep_ratio = float(fg_after) / float(max(fg_before, 1))
        if keep_ratio < float(min_fg_keep_ratio):
            continue

        col_before = np.count_nonzero(fg > 0, axis=0).astype(np.float32)
        col_after = np.count_nonzero(fg_eroded > 0, axis=0).astype(np.float32)
        valid_cols = col_before > 0
        if np.any(valid_cols):
            col_ratio = col_after[valid_cols] / np.maximum(col_before[valid_cols], 1.0)
            if float(np.mean(col_ratio)) < float(min_col_keep_ratio):
                continue

        return _build_emission_from_fg(fg_eroded, ink_bonus=ink_bonus)

    return None


def _build_hint_bonus_matrix(
    height: int,
    hint_track: np.ndarray,
    hint_weight: float,
    hint_flat_radius_px: int,
    hint_decay_px: float,
) -> np.ndarray:
    w = int(hint_track.shape[0])
    if height <= 0 or w <= 0 or hint_weight <= 0:
        return np.zeros((max(height, 0), max(w, 0)), dtype=np.float32)

    ys = np.arange(height, dtype=np.float32)[:, None]
    hints = hint_track.astype(np.float32)[None, :]
    valid = np.isfinite(hints)
    dist = np.abs(ys - hints)

    bonus = np.zeros((height, w), dtype=np.float32)
    flat = int(max(hint_flat_radius_px, 0))
    core = valid & (dist <= float(flat))
    bonus[core] = float(hint_weight)

    if hint_decay_px > 1e-6:
        tail = valid & (dist > float(flat))
        bonus[tail] = float(hint_weight) * np.exp(-(dist[tail] - float(flat)) / float(hint_decay_px))

    return bonus


def _viterbi_forward_local(
    emission: np.ndarray,
    y_center: int,
    max_jump: int,
    smooth_penalty: float,
    holding_penalty: float,
    holding_deadzone_px: int,
) -> tuple[np.ndarray, np.ndarray]:
    h, w = emission.shape
    dp = np.full((h, w), -np.inf, dtype=np.float32)
    bp = np.zeros((h, w), dtype=np.int32)
    dp[:, 0] = emission[:, 0]

    ys = np.arange(h, dtype=np.int32)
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

    return dp, bp


def _trace_backpath_local(dp: np.ndarray, bp: np.ndarray) -> np.ndarray:
    h, w = dp.shape
    if h == 0 or w == 0:
        return np.zeros((0,), dtype=np.int32)
    path = np.zeros((w,), dtype=np.int32)
    path[-1] = int(np.argmax(dp[:, -1]))
    for x in range(w - 2, -1, -1):
        path[x] = int(bp[path[x + 1], x + 1])
    return path


def _local_maxima_idx(arr: np.ndarray) -> np.ndarray:
    n = int(arr.shape[0])
    if n < 3:
        return np.zeros((0,), dtype=np.int32)
    mask = (arr[1:-1] >= arr[:-2]) & (arr[1:-1] > arr[2:])
    return (np.where(mask)[0] + 1).astype(np.int32)


def _local_minima_idx(arr: np.ndarray) -> np.ndarray:
    n = int(arr.shape[0])
    if n < 3:
        return np.zeros((0,), dtype=np.int32)
    mask = (arr[1:-1] <= arr[:-2]) & (arr[1:-1] < arr[2:])
    return (np.where(mask)[0] + 1).astype(np.int32)


def _dp_segment_with_fixed_ends(
    emission_seg: np.ndarray,
    y_start: int,
    y_end: int,
    max_jump: int,
    smooth_penalty: float,
    y_end_tolerance_px: int = 0,
) -> np.ndarray:
    h, w = emission_seg.shape
    if h <= 0 or w <= 0:
        return np.zeros((0,), dtype=np.int32)

    ys = np.arange(h, dtype=np.int32)
    y_start = int(np.clip(y_start, 0, h - 1))
    y_end = int(np.clip(y_end, 0, h - 1))
    jump = max(int(max_jump), abs(y_end - y_start) // max(w - 1, 1) + 1)

    dp = np.full((h, w), -np.inf, dtype=np.float32)
    bp = np.zeros((h, w), dtype=np.int32)
    dp[y_start, 0] = emission_seg[y_start, 0]

    for x in range(1, w):
        prev = dp[:, x - 1]
        for y in range(h):
            y0 = max(0, y - jump)
            y1 = min(h, y + jump + 1)
            cand_ys = ys[y0:y1]
            cand = prev[y0:y1]
            trans = np.abs(cand_ys - y).astype(np.float32) * float(smooth_penalty)
            scores = cand - trans
            bi = int(np.argmax(scores))
            dp[y, x] = emission_seg[y, x] + scores[bi]
            bp[y, x] = int(cand_ys[bi])

    path = np.zeros((w,), dtype=np.int32)
    end_tol = max(int(y_end_tolerance_px), 0)
    ey0 = max(0, y_end - end_tol)
    ey1 = min(h, y_end + end_tol + 1)
    if ey1 > ey0 and np.any(np.isfinite(dp[ey0:ey1, -1])):
        end_local = int(np.argmax(dp[ey0:ey1, -1]))
        path[-1] = ey0 + end_local
    elif np.isfinite(dp[y_end, -1]):
        path[-1] = y_end
    else:
        path[-1] = int(np.argmax(dp[:, -1]))
    for x in range(w - 2, -1, -1):
        path[x] = int(bp[path[x + 1], x + 1])
    path[0] = y_start
    return path


def _force_include_qrs_marks_on_path(
    path_y: np.ndarray,
    emission_roi: np.ndarray,
    qrs_xy_local: np.ndarray,
    max_jump: int,
    smooth_penalty: float,
    y_tolerance_px: int,
) -> np.ndarray:
    if path_y.size == 0 or qrs_xy_local.size == 0:
        return path_y

    h, w = emission_roi.shape
    out = path_y.astype(np.float32, copy=True)
    marks = qrs_xy_local.astype(np.float32)
    valid = np.isfinite(marks[:, 0]) & np.isfinite(marks[:, 1])
    marks = marks[valid]
    if marks.size == 0:
        return out

    x_marks = np.round(marks[:, 0]).astype(np.int32)
    y_marks = np.round(marks[:, 1]).astype(np.int32)
    in_bounds = (x_marks >= 0) & (x_marks < w) & (y_marks >= 0) & (y_marks < h)
    x_marks = x_marks[in_bounds]
    y_marks = y_marks[in_bounds]
    if x_marks.size == 0:
        return out

    mark_targets: dict[int, int] = {}
    for xm, ym in zip(x_marks, y_marks):
        if int(xm) not in mark_targets:
            mark_targets[int(xm)] = int(ym)
            continue
        cur = mark_targets[int(xm)]
        if abs(int(out[int(xm)]) - int(ym)) < abs(int(out[int(xm)]) - int(cur)):
            mark_targets[int(xm)] = int(ym)

    anchor_x = sorted(mark_targets.keys())
    if not anchor_x:
        return out

    prev_x = 0
    prev_y = int(np.clip(round(float(out[0])), 0, h - 1))
    end_points = anchor_x + [w - 1]
    for ex in end_points:
        if ex <= prev_x:
            continue
        if ex in mark_targets:
            ey = int(np.clip(mark_targets[ex], 0, h - 1))
            tol = int(max(y_tolerance_px, 0))
        else:
            ey = int(np.clip(round(float(out[ex])), 0, h - 1))
            tol = 0

        seg = emission_roi[:, prev_x : ex + 1]
        local = _dp_segment_with_fixed_ends(
            emission_seg=seg,
            y_start=prev_y,
            y_end=ey,
            max_jump=max_jump,
            smooth_penalty=smooth_penalty,
            y_end_tolerance_px=tol,
        )
        if local.size == (ex - prev_x + 1):
            out[prev_x : ex + 1] = local.astype(np.float32)
            prev_y = int(local[-1])
        else:
            prev_y = ey
        prev_x = ex

    return out


def _enforce_qrs_single_pos_neg(
    path_y: np.ndarray,
    emission_roi: np.ndarray,
    qrs_x_local: np.ndarray,
    window_radius_px: int,
    min_peak_separation_px: int,
    max_jump: int,
    smooth_penalty: float,
) -> np.ndarray:
    if path_y.size == 0 or qrs_x_local.size == 0:
        return path_y

    y = path_y.astype(np.float32, copy=True)
    w = int(y.shape[0])
    h = int(emission_roi.shape[0])
    if w <= 0 or h <= 0:
        return y

    w_radius = max(int(window_radius_px), 2)
    min_sep = max(int(min_peak_separation_px), 1)

    qrs_x = qrs_x_local[np.isfinite(qrs_x_local)].astype(np.int32)
    qrs_x = qrs_x[(qrs_x >= 0) & (qrs_x < w)]
    if qrs_x.size == 0:
        return y

    for xc in qrs_x:
        i0 = max(int(xc) - w_radius, 0)
        i1 = min(int(xc) + w_radius, w - 1)
        if i1 - i0 < 6:
            continue

        seg = y[i0 : i1 + 1].astype(np.float32)
        baseline = float(np.median(seg))
        dev = seg - baseline

        pos_candidates = _local_maxima_idx(dev)
        neg_candidates = _local_minima_idx(dev)
        pos_idx = int(pos_candidates[np.argmax(dev[pos_candidates])]) if pos_candidates.size > 0 else None
        neg_idx = int(neg_candidates[np.argmin(dev[neg_candidates])]) if neg_candidates.size > 0 else None

        keep_pos = pos_idx is not None and float(dev[pos_idx]) > 0.0
        keep_neg = neg_idx is not None and float(dev[neg_idx]) < 0.0

        pos_i = int(pos_idx) if pos_idx is not None else -1
        neg_i = int(neg_idx) if neg_idx is not None else -1

        if keep_pos and keep_neg and abs(pos_i - neg_i) < min_sep:
            if abs(float(dev[pos_i])) >= abs(float(dev[neg_i])):
                keep_neg = False
            else:
                keep_pos = False

        anchors = [0, seg.shape[0] - 1]
        if keep_pos:
            anchors.append(pos_i)
        if keep_neg:
            anchors.append(neg_i)
        anchors = sorted(set(int(a) for a in anchors))
        if len(anchors) < 2:
            continue

        seg_out = seg.copy()
        em_seg = emission_roi[:, i0 : i1 + 1]
        for a, b in zip(anchors[:-1], anchors[1:]):
            if b <= a:
                continue
            y0 = int(np.clip(round(float(seg[a])), 0, h - 1))
            y1 = int(np.clip(round(float(seg[b])), 0, h - 1))
            local_path = _dp_segment_with_fixed_ends(
                emission_seg=em_seg[:, a : b + 1],
                y_start=y0,
                y_end=y1,
                max_jump=max_jump,
                smooth_penalty=smooth_penalty,
            )
            if local_path.size == (b - a + 1):
                seg_out[a : b + 1] = local_path.astype(np.float32)

        y[i0 : i1 + 1] = seg_out

    return y


def _extract_lead_paths_with_hint_viterbi(
    img_gray: np.ndarray,
    points_by_lead: dict[str, np.ndarray],
    hint_enabled: bool,
    max_jump: int,
    smooth_penalty: float,
    holding_penalty: float,
    holding_deadzone_px: int,
    ink_bonus: float,
    hint_weight: float,
    hint_flat_radius_px: int,
    hint_decay_px: float,
    x_margin_px: int,
    y_margin_px: int,
    qrs_windows_by_lead: dict[str, np.ndarray] | None,
    qrs_adaptive_enabled: bool,
    qrs_window_radius_px: int,
    qrs_min_peak_separation_px: int,
    qrs_enforce_one_pos_one_neg: bool,
    qrs_hint_flat_radius_expand_px: int,
    qrs_hint_expand_weight_scale: float,
    qrs_ink_bonus_scale: float,
    qrs_force_include_marks: bool,
    qrs_mark_y_tolerance_px: int,
    non_qrs_y_thin_enabled: bool,
    non_qrs_y_thin_kernel_px: int,
    non_qrs_y_thin_iterations: int,
    non_qrs_y_thin_min_fg_keep_ratio: float,
    non_qrs_y_thin_min_col_keep_ratio: float,
    non_qrs_y_thin_max_fallback_attempts: int,
) -> dict[str, np.ndarray]:
    emission_base = _build_base_emission(img_gray, ink_bonus=ink_bonus)
    emission_base_non_qrs = None
    if non_qrs_y_thin_enabled:
        emission_base_non_qrs = _build_non_qrs_thinned_emission(
            gray_img=img_gray,
            ink_bonus=ink_bonus,
            kernel_px=non_qrs_y_thin_kernel_px,
            iterations=non_qrs_y_thin_iterations,
            min_fg_keep_ratio=non_qrs_y_thin_min_fg_keep_ratio,
            min_col_keep_ratio=non_qrs_y_thin_min_col_keep_ratio,
            max_fallback_attempts=non_qrs_y_thin_max_fallback_attempts,
        )
    emission_base_qrs = None
    if qrs_ink_bonus_scale > 0 and not np.isclose(qrs_ink_bonus_scale, 1.0):
        emission_base_qrs = _build_base_emission(img_gray, ink_bonus=float(ink_bonus) * float(qrs_ink_bonus_scale))
    h, w = emission_base.shape
    out: dict[str, np.ndarray] = {}

    for lead in LEAD_ORDER:
        pts = points_by_lead.get(lead)
        if pts is None or pts.size == 0:
            out[lead] = np.zeros((0, 2), dtype=np.float32)
            continue

        hint_track = _build_hint_track(pts, width=w)
        valid_x = np.where(np.isfinite(hint_track))[0]
        if valid_x.size < 2:
            out[lead] = np.zeros((0, 2), dtype=np.float32)
            continue

        x0 = max(int(valid_x[0]) - int(max(x_margin_px, 0)), 0)
        x1 = min(int(valid_x[-1]) + int(max(x_margin_px, 0)) + 1, w)
        if x1 - x0 < 2:
            out[lead] = np.zeros((0, 2), dtype=np.float32)
            continue

        ys = pts[:, 1]
        ys = ys[np.isfinite(ys)]
        if ys.size == 0:
            out[lead] = np.zeros((0, 2), dtype=np.float32)
            continue

        y0 = max(int(np.floor(float(np.min(ys)))) - int(max(y_margin_px, 0)), 0)
        y1 = min(int(np.ceil(float(np.max(ys)))) + int(max(y_margin_px, 0)) + 1, h)
        if y1 - y0 < 2:
            out[lead] = np.zeros((0, 2), dtype=np.float32)
            continue

        emission_roi = emission_base[y0:y1, x0:x1].astype(np.float32, copy=True)
        qrs_local_x = None
        qrs_local_xy = None
        if qrs_windows_by_lead is not None and lead in qrs_windows_by_lead:
            qrs_local_xy = qrs_windows_by_lead[lead].astype(np.float32).copy()
            qrs_local_xy[:, 0] -= float(x0)
            qrs_local_xy[:, 1] -= float(y0)
            qrs_local_x = qrs_local_xy[:, 0]

        window_mask = np.zeros((x1 - x0,), dtype=bool)
        if qrs_adaptive_enabled and qrs_local_x is not None:
            for qx in qrs_local_x[np.isfinite(qrs_local_x)]:
                c = int(round(float(qx)))
                lx = max(0, c - int(qrs_window_radius_px))
                rx = min((x1 - x0), c + int(qrs_window_radius_px) + 1)
                if rx > lx:
                    window_mask[lx:rx] = True

        if emission_base_qrs is not None and np.any(window_mask):
            emission_roi_qrs = emission_base_qrs[y0:y1, x0:x1]
            emission_roi[:, window_mask] = emission_roi_qrs[:, window_mask]

        if emission_base_non_qrs is not None and np.any(window_mask):
            emission_roi_non_qrs = emission_base_non_qrs[y0:y1, x0:x1]
            emission_roi[:, ~window_mask] = emission_roi_non_qrs[:, ~window_mask]

        hint_seg = hint_track[x0:x1] - float(y0)
        if hint_enabled:
            base_bonus = _build_hint_bonus_matrix(
                height=(y1 - y0),
                hint_track=hint_seg,
                hint_weight=hint_weight,
                hint_flat_radius_px=hint_flat_radius_px,
                hint_decay_px=hint_decay_px,
            )
            emission_roi += base_bonus

            if (
                qrs_adaptive_enabled
                and qrs_local_x is not None
                and qrs_hint_flat_radius_expand_px > 0
                and qrs_hint_expand_weight_scale > 0
            ):
                expanded_bonus = _build_hint_bonus_matrix(
                    height=(y1 - y0),
                    hint_track=hint_seg,
                    hint_weight=hint_weight,
                    hint_flat_radius_px=hint_flat_radius_px + int(qrs_hint_flat_radius_expand_px),
                    hint_decay_px=hint_decay_px,
                )
                extra_bonus = np.maximum(expanded_bonus - base_bonus, 0.0) * float(qrs_hint_expand_weight_scale)
                if np.any(window_mask):
                    emission_roi[:, window_mask] += extra_bonus[:, window_mask]

        valid_hint_local = hint_seg[np.isfinite(hint_seg)]
        center = int(np.round(np.median(valid_hint_local))) if valid_hint_local.size > 0 else (y1 - y0) // 2
        center = int(np.clip(center, 0, (y1 - y0) - 1))

        dp, bp = _viterbi_forward_local(
            emission=emission_roi,
            y_center=center,
            max_jump=max_jump,
            smooth_penalty=smooth_penalty,
            holding_penalty=holding_penalty,
            holding_deadzone_px=holding_deadzone_px,
        )
        path_local = _trace_backpath_local(dp, bp)
        x_global = np.arange(x0, x1, dtype=np.float32)
        y_global = path_local.astype(np.float32) + float(y0)
        path_xy = np.column_stack([x_global, y_global]).astype(np.float32, copy=False)
        if (
            qrs_adaptive_enabled
            and qrs_enforce_one_pos_one_neg
            and qrs_local_x is not None
        ):
            constrained_y_local = _enforce_qrs_single_pos_neg(
                path_y=path_local.astype(np.float32),
                emission_roi=emission_roi,
                qrs_x_local=qrs_local_x,
                window_radius_px=qrs_window_radius_px,
                min_peak_separation_px=qrs_min_peak_separation_px,
                max_jump=max_jump,
                smooth_penalty=smooth_penalty,
            )
            path_local = constrained_y_local.astype(np.int32)

        if qrs_adaptive_enabled and qrs_force_include_marks and qrs_local_xy is not None:
            path_local = _force_include_qrs_marks_on_path(
                path_y=path_local.astype(np.float32),
                emission_roi=emission_roi,
                qrs_xy_local=qrs_local_xy,
                max_jump=max_jump,
                smooth_penalty=smooth_penalty,
                y_tolerance_px=qrs_mark_y_tolerance_px,
            ).astype(np.int32)

        path_xy = np.column_stack([x_global, path_local.astype(np.float32) + float(y0)]).astype(np.float32, copy=False)
        out[lead] = path_xy

    return out


def _moving_average_1d(arr: np.ndarray, window: int) -> np.ndarray:
    if arr.size == 0:
        return arr
    w = max(int(window), 1)
    if w == 1:
        return arr.astype(np.float32, copy=False)
    kernel = np.ones((w,), dtype=np.float32) / float(w)
    return np.convolve(arr.astype(np.float32), kernel, mode="same")


def _pick_local_maxima(scores: np.ndarray, threshold: float, min_distance: int) -> np.ndarray:
    n = int(scores.shape[0])
    if n < 3:
        return np.zeros((0,), dtype=np.int32)

    is_peak = np.zeros((n,), dtype=bool)
    is_peak[1:-1] = (
        (scores[1:-1] >= scores[:-2])
        & (scores[1:-1] > scores[2:])
        & (scores[1:-1] >= float(threshold))
    )
    cand = np.where(is_peak)[0]
    if cand.size == 0:
        return cand.astype(np.int32)

    order = cand[np.argsort(scores[cand])[::-1]]
    keep: list[int] = []
    d = max(int(min_distance), 1)
    for idx in order:
        if not keep:
            keep.append(int(idx))
            continue
        if np.min(np.abs(np.asarray(keep, dtype=np.int32) - int(idx))) >= d:
            keep.append(int(idx))

    keep = sorted(keep)
    return np.asarray(keep, dtype=np.int32)


def _detect_qrs_from_csv_points(
    points_by_lead: dict[str, np.ndarray],
    smooth_window: int,
    curvature_weight: float,
    energy_percentile: float,
    min_distance_px: int,
    peak_search_radius_px: int,
    baseline_window_px: int,
    peak_polarity: str,
) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}

    for lead in LEAD_ORDER:
        pts = points_by_lead.get(lead)
        if pts is None or pts.size == 0 or pts.shape[0] < 5:
            out[lead] = np.zeros((0, 2), dtype=np.float32)
            continue

        order = np.argsort(pts[:, 0], kind="mergesort")
        ps = pts[order]
        x = ps[:, 0].astype(np.float64)
        y = ps[:, 1].astype(np.float64)
        valid = np.isfinite(x) & np.isfinite(y)
        x = x[valid]
        y = y[valid]
        if x.size < 5:
            out[lead] = np.zeros((0, 2), dtype=np.float32)
            continue

        xi = np.round(x).astype(np.int32)
        order2 = np.argsort(xi, kind="mergesort")
        xi = xi[order2]
        yi = y[order2]
        ux, starts = np.unique(xi, return_index=True)
        uy = np.empty(ux.shape[0], dtype=np.float64)
        for i, st in enumerate(starts):
            en = starts[i + 1] if i + 1 < starts.shape[0] else xi.shape[0]
            uy[i] = float(np.median(yi[st:en]))
        if ux.size < 5:
            out[lead] = np.zeros((0, 2), dtype=np.float32)
            continue

        xg = np.arange(int(ux[0]), int(ux[-1]) + 1, dtype=np.int32)
        if xg.size < 5:
            out[lead] = np.zeros((0, 2), dtype=np.float32)
            continue

        yg = np.interp(xg.astype(np.float64), ux.astype(np.float64), uy).astype(np.float32)
        dy = np.gradient(yg)
        d2y = np.gradient(dy)
        energy = np.abs(dy) + float(curvature_weight) * np.abs(d2y)
        energy = _moving_average_1d(energy.astype(np.float32), window=smooth_window)

        q = float(np.clip(float(energy_percentile), 0.0, 100.0))
        threshold = float(np.percentile(energy, q))
        peak_idx = _pick_local_maxima(energy, threshold=threshold, min_distance=min_distance_px)
        if peak_idx.size == 0:
            out[lead] = np.zeros((0, 2), dtype=np.float32)
            continue

        peak_x_list: list[float] = []
        peak_y_list: list[float] = []
        search_r = max(int(peak_search_radius_px), 1)
        baseline_w = max(int(baseline_window_px), 3)
        if baseline_w % 2 == 0:
            baseline_w += 1
        baseline_r = baseline_w // 2
        polarity = str(peak_polarity).strip().lower()
        if polarity not in {"auto", "positive", "negative"}:
            polarity = "auto"

        for c in peak_idx:
            c = int(c)
            s0 = max(0, c - search_r)
            s1 = min(int(yg.shape[0]), c + search_r + 1)
            if s1 - s0 < 1:
                continue

            b0 = max(0, c - baseline_r)
            b1 = min(int(yg.shape[0]), c + baseline_r + 1)
            baseline = float(np.median(yg[b0:b1])) if b1 - b0 > 0 else float(yg[c])

            y_local = yg[s0:s1]
            dev = y_local.astype(np.float64) - baseline
            if polarity == "positive":
                best_local = int(np.argmax(dev))
            elif polarity == "negative":
                best_local = int(np.argmin(dev))
            else:
                best_local = int(np.argmax(np.abs(dev)))

            best_idx = s0 + best_local
            peak_x_list.append(float(xg[best_idx]))
            peak_y_list.append(float(yg[best_idx]))

        if not peak_x_list:
            out[lead] = np.zeros((0, 2), dtype=np.float32)
            continue

        qrs_x = np.asarray(peak_x_list, dtype=np.float32)
        qrs_y = np.asarray(peak_y_list, dtype=np.float32)
        out[lead] = np.column_stack([qrs_x, qrs_y]).astype(np.float32, copy=False)

    return out


def _draw_qrs_debug(
    img: np.ndarray,
    points_by_lead: dict[str, np.ndarray],
    qrs_by_lead: dict[str, np.ndarray],
    line_thickness: int,
    point_radius: int,
    marker_radius: int,
) -> np.ndarray:
    canvas = _draw_points(
        img,
        points_by_lead,
        connect_points=True,
        line_thickness=line_thickness,
        point_radius=point_radius,
    )
    h, w = canvas.shape[:2]
    r = max(int(marker_radius), 1)

    for lead in LEAD_ORDER:
        qrs_pts = qrs_by_lead.get(lead)
        if qrs_pts is None or qrs_pts.size == 0:
            continue
        color = LEAD_COLORS.get(lead, (255, 255, 0))
        for i, p in enumerate(qrs_pts):
            x = int(round(float(p[0])))
            y = int(round(float(p[1])))
            if x < 0 or y < 0 or x >= w or y >= h:
                continue
            cv2.circle(canvas, (x, y), r + 2, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.circle(canvas, (x, y), r, color, -1, cv2.LINE_AA)
            if i < 2:
                cv2.putText(
                    canvas,
                    "QRS",
                    (x + 3, max(y - 3, 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.35,
                    color,
                    1,
                    cv2.LINE_AA,
                )

    return canvas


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
