"""Geometry for ECG page images: rotate, crop, and align the page, and map annotated lead points through those transforms."""

from __future__ import annotations

import math
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from src.utils.image import (
    crop_horizontal_bounds,
)

from src.pipeline.leads import LEAD_COLORS, LEAD_ORDER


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
