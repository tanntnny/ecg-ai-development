"""Trace one waveform path per lead with a hint-guided Viterbi search.

The image gives an emission score per (row, column); annotated points add a
bonus near their track; the Viterbi pass picks the best row per column under a
smoothness penalty, and QRS marks are forced onto the path."""

from __future__ import annotations

import cv2
import numpy as np

from src.pipeline.leads import LEAD_ORDER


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
