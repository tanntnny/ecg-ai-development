"""Detect QRS complexes from annotated lead points, used as anchors for Viterbi tracing."""

from __future__ import annotations

import cv2
import numpy as np

from src.pipeline.leads import LEAD_COLORS, LEAD_ORDER
from src.pipeline.lead_geometry import _draw_points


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
