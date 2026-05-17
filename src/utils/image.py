import cv2
import numpy as np
import math

def _dominant_period(signal, min_period=5, max_period=200):
    s = signal.astype(np.float64)
    s -= s.mean()
    s *= np.hanning(len(s))

    fft = np.fft.rfft(s)
    power = np.abs(fft) ** 2
    freqs = np.fft.rfftfreq(len(s), d=1.0)
    power[0] = 0  # ignore DC

    periods = np.where(freqs > 0, 1.0 / (freqs + 1e-9), np.inf)
    mask = (periods >= min_period) & (periods <= max_period)

    idx = np.argmax(power[mask])
    sel = np.where(mask)[0][idx]
    return float(periods[sel])

def estimate_ecg_grid_pixels(img_bgr_or_gray, crop_margin=20, dark_thresh=200):
    # 1) to gray
    if img_bgr_or_gray.ndim == 3:
        gray = cv2.cvtColor(img_bgr_or_gray, cv2.COLOR_BGR2GRAY)
    else:
        gray = img_bgr_or_gray.copy()

    # 2) crop borders (axes/border often mess up periodicity)
    h, w = gray.shape[:2]
    y0, y1 = crop_margin, h - crop_margin
    x0, x1 = crop_margin, w - crop_margin
    g = gray[y0:y1, x0:x1]

    # 3) suppress waveform/text (usually darker than grid)
    # keep only light-ish pixels; this removes most black trace + labels
    keep = (g > dark_thresh).astype(np.uint8)
    g2 = g.copy()
    g2[keep == 0] = 255

    # 4) high-pass to emphasize grid lines (faint, thin)
    blur = cv2.GaussianBlur(g2, (0, 0), 3)
    hp = cv2.subtract(blur, g2)
    hp_min = float(np.min(hp))
    hp_max = float(np.max(hp))
    if hp_max - hp_min < 1e-9:
        hp = np.zeros_like(hp, dtype=np.uint8)
    else:
        hp = ((hp - hp_min) * 255.0 / (hp_max - hp_min)).astype(np.uint8)

    # 5) gradients: vertical lines -> x-gradient, horizontal lines -> y-gradient
    hp_blur = cv2.GaussianBlur(hp, (3, 3), 0)
    sx = np.abs(cv2.Sobel(hp_blur, cv2.CV_32F, 1, 0, ksize=3))
    sy = np.abs(cv2.Sobel(hp_blur, cv2.CV_32F, 0, 1, ksize=3))

    proj_x = sx.sum(axis=0)  # periodic peaks at vertical grid lines
    proj_y = sy.sum(axis=1)  # periodic peaks at horizontal grid lines

    px_per_small_x = _dominant_period(proj_x, min_period=5, max_period=120)
    px_per_small_y = _dominant_period(proj_y, min_period=5, max_period=120)

    return {
        "px_per_small_x": px_per_small_x,
        "px_per_small_y": px_per_small_y,
        "px_per_big_x": px_per_small_x * 5.0,
        "px_per_big_y": px_per_small_y * 5.0,
    }

def vconcat_pad(images, pad_value=255):
    # works for grayscale (H,W) or color (H,W,C)
    max_w = max(im.shape[1] for im in images)
    out = []
    for im in images:
        h, w = im.shape[:2]
        if im.ndim == 2:
            padded = np.full((h, max_w), pad_value, dtype=im.dtype)
            padded[:, :w] = im
        else:
            c = im.shape[2]
            padded = np.full((h, max_w, c), pad_value, dtype=im.dtype)
            padded[:, :w, :] = im
        out.append(padded)
    return np.vstack(out)

def align_image_by_longest_lines(
    img_bgr: np.ndarray,
    canny1: int = 50,
    canny2: int = 150,
    hough_thresh: int = 80,
    min_line_length: int = 50,
    max_line_gap: int = 10,
    angle_tol_deg: float = 10.0,
    use_both_if_available: bool = True,
):
    """
    Find the longest (near-)vertical and (near-)horizontal line in the image,
    then rotate the whole image so those lines become perfectly vertical/horizontal.

    Parameters
    ----------
    img_bgr : np.ndarray
        OpenCV image (BGR) as a numpy array. (If it's grayscale, it will be handled.)
    Returns
    -------
    rotated_img : np.ndarray
    angle_used_deg : float
        Positive means counter-clockwise rotation.
    vline : tuple or None
        (x1,y1,x2,y2,length) for the longest vertical-ish line.
    hline : tuple or None
        (x1,y1,x2,y2,length) for the longest horizontal-ish line.
    debug : dict
        Contains edges, candidate lines, chosen lines, and rotation details.
    """

    if img_bgr is None or not isinstance(img_bgr, np.ndarray) or img_bgr.size == 0:
        raise ValueError("img_bgr must be a non-empty numpy array (an image).")

    # -------- Helpers (kept inside so this is a single callable function) --------
    def line_angle_deg(x1, y1, x2, y2):
        return math.degrees(math.atan2(y2 - y1, x2 - x1))  # [-180, 180]

    def normalize_to_180(a):
        while a <= -180: a += 360
        while a > 180: a -= 360
        return a

    def rotation_from_hline(hline):
        x1, y1, x2, y2, _ = hline
        ang = normalize_to_180(line_angle_deg(x1, y1, x2, y2))
        return -ang  # make it 0 degrees (horizontal)

    def rotation_from_vline(vline):
        x1, y1, x2, y2, _ = vline
        ang = normalize_to_180(line_angle_deg(x1, y1, x2, y2))
        target = 90 if abs(90 - ang) <= abs(-90 - ang) else -90
        return target - ang  # make it +/-90 degrees (vertical)

    def rotate_bound(image, angle_deg, border_value=(255, 255, 255)):
        (h, w) = image.shape[:2]
        cx, cy = (w / 2.0, h / 2.0)

        M = cv2.getRotationMatrix2D((cx, cy), angle_deg, 1.0)
        cos = abs(M[0, 0])
        sin = abs(M[0, 1])

        new_w = int(h * sin + w * cos)
        new_h = int(h * cos + w * sin)

        M[0, 2] += (new_w / 2.0) - cx
        M[1, 2] += (new_h / 2.0) - cy

        # IMPORTANT: use BORDER_CONSTANT (not REPLICATE)
        return cv2.warpAffine(
            image, M, (new_w, new_h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=border_value
        )

    # -------- 1) Preprocess + edges --------
    if len(img_bgr.shape) == 2:
        gray = img_bgr
    else:
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    h, w = gray.shape[:2]
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(gray, canny1, canny2)

    # -------- 2) Hough line segments --------
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=hough_thresh,
        minLineLength=min_line_length,
        maxLineGap=max_line_gap,
    )

    vline = None  # (x1,y1,x2,y2,length)
    hline = None

    candidate_lines = []
    candidate_h_lines = []
    candidate_v_lines = []

    def _line_tuple_from_candidate(c):
        return (
            int(c["x1"]),
            int(c["y1"]),
            int(c["x2"]),
            int(c["y2"]),
            float(c["length"]),
        )

    def _candidate_pair(cands, axis_len, ref_len, dev_key):
        if len(cands) < 2:
            return None, None, None, 0.0

        ranked = sorted(cands, key=lambda d: float(d.get("length", 0.0)), reverse=True)
        ranked = ranked[: min(len(ranked), 64)]
        min_sep = float(axis_len) * 0.25

        best_score = -1e9
        best_pair = None
        best_rotation = None

        for i in range(len(ranked)):
            for j in range(i + 1, len(ranked)):
                a = ranked[i]
                b = ranked[j]
                if dev_key == "h_dev":
                    mid_a = 0.5 * (float(a["y1"]) + float(a["y2"]))
                    mid_b = 0.5 * (float(b["y1"]) + float(b["y2"]))
                    ra = rotation_from_hline(_line_tuple_from_candidate(a))
                    rb = rotation_from_hline(_line_tuple_from_candidate(b))
                else:
                    mid_a = 0.5 * (float(a["x1"]) + float(a["x2"]))
                    mid_b = 0.5 * (float(b["x1"]) + float(b["x2"]))
                    ra = rotation_from_vline(_line_tuple_from_candidate(a))
                    rb = rotation_from_vline(_line_tuple_from_candidate(b))

                sep = abs(mid_a - mid_b)
                if sep < min_sep:
                    continue

                near_low = min(mid_a, mid_b)
                near_high = max(mid_a, mid_b)
                low_bonus = max(0.0, 1.0 - near_low / max(float(axis_len) * 0.40, 1.0))
                high_bonus = max(0.0, 1.0 - (float(axis_len) - near_high) / max(float(axis_len) * 0.40, 1.0))
                border_score = low_bonus + high_bonus

                sep_score = sep / max(float(axis_len), 1.0)
                len_score = (float(a["length"]) + float(b["length"])) / max(2.0 * float(ref_len), 1.0)
                dev_a = float(a.get(dev_key, 90.0))
                dev_b = float(b.get(dev_key, 90.0))
                parallel_score = max(0.0, 1.0 - abs(dev_a - dev_b) / max(float(angle_tol_deg), 1.0))

                score = 2.0 * len_score + 1.4 * border_score + 1.2 * sep_score + 0.8 * parallel_score
                if score > best_score:
                    best_score = score
                    best_pair = (a, b)
                    best_rotation = float(
                        np.average(
                            [ra, rb],
                            weights=[max(float(a["length"]), 1.0), max(float(b["length"]), 1.0)],
                        )
                    )

        if best_pair is None or best_rotation is None:
            return None, None, None, 0.0

        chosen = best_pair[0] if float(best_pair[0]["length"]) >= float(best_pair[1]["length"]) else best_pair[1]
        return best_pair[0], best_pair[1], chosen, float(best_score)

    if lines is not None:
        for (x1, y1, x2, y2) in lines.reshape(-1, 4):
            dx, dy = x2 - x1, y2 - y1
            L = math.hypot(dx, dy)
            if L <= 0:
                continue

            ang_signed = normalize_to_180(line_angle_deg(x1, y1, x2, y2))
            ang = abs(ang_signed)  # 0..180-ish

            is_h = (ang <= angle_tol_deg) or (abs(ang - 180) <= angle_tol_deg)
            is_v = abs(ang - 90) <= angle_tol_deg

            candidate = {
                "x1": int(x1),
                "y1": int(y1),
                "x2": int(x2),
                "y2": int(y2),
                "length": float(L),
                "angle_deg": float(ang_signed),
                "is_h": bool(is_h),
                "is_v": bool(is_v),
                "h_dev": float(min(abs(ang_signed), abs(abs(ang_signed) - 180.0))),
                "v_dev": float(abs(abs(ang_signed) - 90.0)),
            }
            candidate_lines.append(candidate)
            if is_h:
                candidate_h_lines.append(candidate)
            if is_v:
                candidate_v_lines.append(candidate)

            if is_v and (vline is None or L > vline[4]):
                vline = (x1, y1, x2, y2, L)

            if is_h and (hline is None or L > hline[4]):
                hline = (x1, y1, x2, y2, L)

    # -------- 3) Choose rotation angle --------
    if vline is None and hline is None:
        raise ValueError(
            "No vertical-ish or horizontal-ish lines detected. "
            "Try lowering hough_thresh, lowering min_line_length, or increasing angle_tol_deg."
        )

    selection_method = "longest_line"
    h_pair_a = None
    h_pair_b = None
    v_pair_a = None
    v_pair_b = None
    h_pair_score = 0.0
    v_pair_score = 0.0
    rotation_h_pair = None
    rotation_v_pair = None
    chosen_h_candidate = None
    chosen_v_candidate = None

    if candidate_h_lines:
        h_pair_a, h_pair_b, chosen_h_candidate, h_pair_score = _candidate_pair(
            candidate_h_lines,
            axis_len=h,
            ref_len=w,
            dev_key="h_dev",
        )
        if h_pair_a is not None and h_pair_b is not None:
            rotation_h_pair = float(
                np.average(
                    [
                        rotation_from_hline(_line_tuple_from_candidate(h_pair_a)),
                        rotation_from_hline(_line_tuple_from_candidate(h_pair_b)),
                    ],
                    weights=[max(float(h_pair_a["length"]), 1.0), max(float(h_pair_b["length"]), 1.0)],
                )
            )

    if candidate_v_lines:
        v_pair_a, v_pair_b, chosen_v_candidate, v_pair_score = _candidate_pair(
            candidate_v_lines,
            axis_len=w,
            ref_len=h,
            dev_key="v_dev",
        )
        if v_pair_a is not None and v_pair_b is not None:
            rotation_v_pair = float(
                np.average(
                    [
                        rotation_from_vline(_line_tuple_from_candidate(v_pair_a)),
                        rotation_from_vline(_line_tuple_from_candidate(v_pair_b)),
                    ],
                    weights=[max(float(v_pair_a["length"]), 1.0), max(float(v_pair_b["length"]), 1.0)],
                )
            )

    if rotation_h_pair is not None and rotation_v_pair is not None and use_both_if_available:
        angle_used = float(np.average([rotation_h_pair, rotation_v_pair], weights=[max(h_pair_score, 1e-6), max(v_pair_score, 1e-6)]))
        selection_method = "pair_hv"
    elif rotation_h_pair is not None:
        angle_used = float(rotation_h_pair)
        selection_method = "pair_h"
    elif rotation_v_pair is not None:
        angle_used = float(rotation_v_pair)
        selection_method = "pair_v"
    else:
        angles = []
        weights = []
        if use_both_if_available and hline is not None and vline is not None:
            angles.append(rotation_from_hline(hline)); weights.append(hline[4])
            angles.append(rotation_from_vline(vline)); weights.append(vline[4])
            angle_used = float(np.average(angles, weights=weights))
            selection_method = "longest_hv"
        else:
            angle_used = rotation_from_hline(hline) if hline is not None else rotation_from_vline(vline)
            selection_method = "longest_single"

    if chosen_h_candidate is not None:
        hline = _line_tuple_from_candidate(chosen_h_candidate)
    if chosen_v_candidate is not None:
        vline = _line_tuple_from_candidate(chosen_v_candidate)

    # -------- 4) Rotate --------
    rotated = rotate_bound(img_bgr, angle_used)

    rotation_h = float(rotation_from_hline(hline)) if hline is not None else None
    rotation_v = float(rotation_from_vline(vline)) if vline is not None else None

    def _line_dict(line):
        if line is None:
            return None
        return {
            "x1": int(line[0]),
            "y1": int(line[1]),
            "x2": int(line[2]),
            "y2": int(line[3]),
            "length": float(line[4]),
        }

    debug = {
        "edges": edges,
        "lines": lines,
        "candidate_lines": candidate_lines,
        "candidate_h_lines": candidate_h_lines,
        "candidate_v_lines": candidate_v_lines,
        "chosen_h_line": _line_dict(hline),
        "chosen_v_line": _line_dict(vline),
        "chosen_h_pair": [_line_dict(_line_tuple_from_candidate(h_pair_a)) if h_pair_a is not None else None, _line_dict(_line_tuple_from_candidate(h_pair_b)) if h_pair_b is not None else None],
        "chosen_v_pair": [_line_dict(_line_tuple_from_candidate(v_pair_a)) if v_pair_a is not None else None, _line_dict(_line_tuple_from_candidate(v_pair_b)) if v_pair_b is not None else None],
        "selection_method": selection_method,
        "pair_score_h": float(h_pair_score),
        "pair_score_v": float(v_pair_score),
        "rotation_from_h_pair": rotation_h_pair,
        "rotation_from_v_pair": rotation_v_pair,
        "rotation_from_h": rotation_h,
        "rotation_from_v": rotation_v,
        "angle_used": float(angle_used),
        "angle_tol_deg": float(angle_tol_deg),
    }
    return rotated, angle_used, vline, hline, debug

def crop_ecg_by_dense_region(
    img,
    block=16,             # block size for density map (bigger=faster, smaller=more accurate)
    top_percent=25,       # keep top X% dense blocks (20-35 is usually good)
    pad=10,               # padding around crop
    min_component_area=200, # ignore tiny blobs
    use_clahe=True,
    return_debug=False,
    thin_rod_filter_enabled=False,
    thin_rod_distance_thresh=2.0,
    thin_rod_recover_kernel=3,
    thin_rod_recover_iterations=1,
):
    if img is None:
        raise ValueError("Cannot read image. Check path.")

    H, W = img.shape[:2]

    # 1) Edge map (grid + ECG waveform = lots of edges)
    try:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    except Exception as e:
        gray = img  # assume already grayscale
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    
    if use_clahe:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray = clahe.apply(gray)
    
    edges = cv2.Canny(gray, 30, 120)
    # return edges

    # 2) Convert edges into BLOCK DENSITY MAP
    h_blocks = H // block
    w_blocks = W // block

    # crop to multiple of block
    edges_crop = edges[:h_blocks * block, :w_blocks * block]

    # reshape into blocks -> sum edges per block
    edges_blocks = edges_crop.reshape(h_blocks, block, w_blocks, block)
    density_map = edges_blocks.mean(axis=(1, 3))  # mean edge value per block (0..255)

    # 3) Threshold: keep top dense blocks (highest frequency region)
    thresh_val = np.percentile(density_map, 100 - top_percent)
    dense_mask_raw = (density_map >= thresh_val).astype(np.uint8)  # 0/1 mask

    # 4) Morphology: join nearby dense blocks into one region
    dense_mask = cv2.morphologyEx(dense_mask_raw, cv2.MORPH_CLOSE,
                                  np.ones((3, 3), np.uint8), iterations=2)

    dense_mask_core = dense_mask.copy()
    dense_mask_recovered = dense_mask.copy()
    distance_transform = None

    if thin_rod_filter_enabled:
        distance_transform = cv2.distanceTransform(dense_mask.astype(np.uint8), cv2.DIST_L2, 3)
        dense_mask_core = (distance_transform >= float(thin_rod_distance_thresh)).astype(np.uint8)

        if dense_mask_core.any() and thin_rod_recover_iterations > 0:
            k = max(int(thin_rod_recover_kernel), 1)
            kernel = np.ones((k, k), np.uint8)
            dense_mask_recovered = cv2.dilate(
                dense_mask_core,
                kernel,
                iterations=max(int(thin_rod_recover_iterations), 1),
            )
        elif dense_mask_core.any():
            dense_mask_recovered = dense_mask_core
        else:
            dense_mask_recovered = dense_mask

    # 5) Find connected components in dense block map
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(dense_mask_recovered, connectivity=8)

    if num_labels <= 1:
        raise RuntimeError("No dense connected region found. Try increasing top_percent (ex: 35).")

    # pick largest component (ignore background label 0)
    best_label = None
    best_area = 0

    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        if area < min_component_area:
            continue
        if area > best_area:
            best_area = area
            best_label = i

    if best_label is None:
        raise RuntimeError("Only small dense blobs found. Try larger top_percent or smaller block.")

    x, y, w, h = stats[best_label, :4]

    # Convert block coordinates -> pixel coordinates
    x1 = x * block
    y1 = y * block
    x2 = (x + w) * block
    y2 = (y + h) * block

    # Add padding
    x1 = max(0, x1 - pad)
    y1 = max(0, y1 - pad)
    x2 = min(W, x2 + pad)
    y2 = min(H, y2 + pad)

    crop = img[y1:y2, x1:x2]

    if not return_debug:
        return crop

    debug = {
        "edges": edges,
        "density_map": density_map,
        "dense_mask_raw": dense_mask_raw,
        "dense_mask_closed": dense_mask,
        "distance_transform": distance_transform,
        "dense_mask_core": dense_mask_core,
        "dense_mask_recovered": dense_mask_recovered,
        "bbox_blocks": {
            "x": int(x),
            "y": int(y),
            "w": int(w),
            "h": int(h),
        },
        "bbox_pixels": {
            "x1": int(x1),
            "y1": int(y1),
            "x2": int(x2),
            "y2": int(y2),
        },
        "params": {
            "block": int(block),
            "top_percent": float(top_percent),
            "pad": int(pad),
            "min_component_area": int(min_component_area),
            "thresh_val": float(thresh_val),
            "use_clahe": bool(use_clahe),
            "thin_rod_filter_enabled": bool(thin_rod_filter_enabled),
            "thin_rod_distance_thresh": float(thin_rod_distance_thresh),
            "thin_rod_recover_kernel": int(thin_rod_recover_kernel),
            "thin_rod_recover_iterations": int(thin_rod_recover_iterations),
        },
    }
    return crop, debug

def _normalize_odd_kernel_size(size: int) -> int:
    size = max(int(size), 1)
    if size % 2 == 0:
        size += 1
    return size


def _compute_trim_density_profile(gray: np.ndarray, blur_kernel_size: int) -> np.ndarray:
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    grad = np.abs(cv2.Laplacian(blur, cv2.CV_32F))
    profile = grad.mean(axis=0).astype(np.float32)
    k = _normalize_odd_kernel_size(blur_kernel_size)
    profile = cv2.GaussianBlur(profile, (k, 1), 0).ravel()
    return np.maximum(profile, 0.0)


def _expand_bounds_by_density_profile(
    profile: np.ndarray,
    left: int,
    right: int,
    preserve_ratio: float,
) -> tuple[int, int]:
    width = int(profile.shape[0])
    left = int(np.clip(left, 0, width))
    right = int(np.clip(right, left, width))
    preserve_ratio = float(np.clip(preserve_ratio, 0.0, 1.0))
    if width == 0 or preserve_ratio <= 0.0:
        return left, right

    total_density = float(np.sum(profile))
    if total_density <= 1e-6:
        return left, right

    prefix = np.concatenate(([0.0], np.cumsum(profile, dtype=np.float64)))
    current_density = float(prefix[right] - prefix[left])
    target_density = min(total_density, preserve_ratio * total_density)
    if current_density + 1e-6 >= target_density:
        return left, right

    best_left = 0
    best_right = width
    best_width = width + 1
    best_extra_density = float("inf")

    for candidate_left in range(left + 1):
        required_prefix = prefix[candidate_left] + target_density
        candidate_right = int(np.searchsorted(prefix, required_prefix, side="left"))
        candidate_right = max(candidate_right, right)
        if candidate_right > width:
            candidate_right = width
        candidate_density = float(prefix[candidate_right] - prefix[candidate_left])
        if candidate_density + 1e-6 < target_density:
            continue
        candidate_width = candidate_right - candidate_left
        extra_density = candidate_density - target_density
        if (
            candidate_width < best_width
            or (candidate_width == best_width and extra_density < best_extra_density)
        ):
            best_left = candidate_left
            best_right = candidate_right
            best_width = candidate_width
            best_extra_density = extra_density

    return best_left, best_right


def crop_horizontal_bounds(
    img,
    min_length_ratio=0.6,
    border_strength_thresh=0.25,
    min_width_after_crop_ratio=0.8,
    density_preserve_ratio=0.96,
    density_profile_blur_kernel=31,
    expand_px=0,
):
    if img.ndim == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img.copy()

    h, w = gray.shape
    expand_px = max(int(expand_px), 0)

    # ============================================================
    # 1) TRY: vertical border detection (geometry-first)
    # ============================================================

    # Emphasize vertical structures
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, h // 15))
    vert = cv2.morphologyEx(gray, cv2.MORPH_OPEN, kernel)

    _, bw = cv2.threshold(
        vert, 0, 255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    # --- Connected components to measure line height
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        bw, connectivity=8
    )

    valid_mask = np.zeros_like(bw, dtype=np.uint8)

    min_height = int(h * min_length_ratio)

    for i in range(1, num_labels):  # skip background
        x, y, w_i, h_i, area = stats[i]

        # Keep only tall vertical components
        if h_i >= min_height and w_i <= 10:
            valid_mask[labels == i] = 255

    if np.count_nonzero(valid_mask) > 0:
        col_strength = valid_mask.sum(axis=0)
        col_strength = col_strength / (col_strength.max() + 1e-6)

        strong = np.where(col_strength > border_strength_thresh)[0]

        if len(strong) >= 2:
            left = int(strong[0])
            right = int(strong[-1] + 1)
            left, right = _expand_bounds_by_density_profile(
                _compute_trim_density_profile(gray, density_profile_blur_kernel),
                left,
                right,
                density_preserve_ratio,
            )
            left = max(0, left - expand_px)
            right = min(w, right + expand_px)
            if (right - left) >= (w * min_width_after_crop_ratio):
                return img[:, left:right], left, right

    # 2) FALLBACK: structure-density crop (borderless pages)
    col_energy = _compute_trim_density_profile(gray, density_profile_blur_kernel)

    thresh = np.mean(col_energy) + 0.5 * np.std(col_energy)
    cols = np.where(col_energy > thresh)[0]

    if len(cols) == 0:
        return img, 0, img.shape[1]

    left = int(cols[0])
    right = int(cols[-1] + 1)
    left, right = _expand_bounds_by_density_profile(col_energy, left, right, density_preserve_ratio)
    left = max(0, left - expand_px)
    right = min(w, right + expand_px)
    if (right - left) >= (w * min_width_after_crop_ratio):
        return img[:, left:right], left, right

    return img, 0, img.shape[1]


def crop_horizontal_ecg(
    img,
    min_length_ratio=0.6,   # NEW: minimum vertical line height ratio
    border_strength_thresh=0.25,
    min_width_after_crop_ratio=0.8,
    density_preserve_ratio=0.96,
    density_profile_blur_kernel=31,
    expand_px=0,
):
    """
    Horizontally crop ECG images.
    Works with:
    - strong vertical borders
    - grid-only / borderless images

    Only considers vertical lines whose height >= min_length_ratio * image_height
    """
    cropped, _, _ = crop_horizontal_bounds(
        img,
        min_length_ratio=min_length_ratio,
        border_strength_thresh=border_strength_thresh,
        min_width_after_crop_ratio=min_width_after_crop_ratio,
        density_preserve_ratio=density_preserve_ratio,
        density_profile_blur_kernel=density_profile_blur_kernel,
        expand_px=expand_px,
    )
    return cropped

def _component_is_long_nonstraight_fast(binary, min_len_ratio=0.80, straight_eps=1.5, use_dilation=True):
    """
    Optimized check using FindContours and Vectorized Line Fitting.
    """
    h, w = binary.shape
    
    # 1. Dilate to connect broken parts (same as original)
    # Note: If speed is critical, you can reduce iterations or kernel size
    if use_dilation:
        binary = cv2.dilate(binary, np.ones((4, 4), np.uint8), iterations=2)

    # 2. Use findContours instead of connectedComponents
    # RETR_EXTERNAL: We only care about the outer shape.
    # CHAIN_APPROX_SIMPLE: Stores only end points of segments (saves memory), 
    # but for PCA of curved lines, CHAIN_APPROX_NONE provides more data points for robustness.
    # We use NONE here to ensure we have enough points for a stable fit.
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

    min_width_px = w * min_len_ratio

    for cnt in contours:
        # A contour is shape (N, 1, 2). Flatten to (N, 2)
        pts = cnt.reshape(-1, 2).astype(np.float32)
        
        # --- Stage 1: Fast Fail filters ---
        
        # Filter by point count (noise)
        if pts.shape[0] < 50:
            continue

        # Filter by Bounding Box width 
        # (If the box is shorter than min_len, the line definitely is too)
        bx, by, bw, bh = cv2.boundingRect(cnt)
        if bw < min_width_px:
            continue

        # --- Stage 2: Line Fit (replacing PCA) ---
        
        # cv2.fitLine returns [vx, vy, x0, y0]
        # (vx, vy) is a normalized unit vector
        line_params = cv2.fitLine(pts, cv2.DIST_L2, 0, 0.01, 0.01)
        vx, vy = line_params[0][0], line_params[1][0]
        x0, y0 = line_params[2][0], line_params[3][0]

        # Center points around the line origin
        pts_centered = pts - np.array([x0, y0], dtype=np.float32)

        # Calculate projection along the major axis (dot product)
        # proj = x*vx + y*vy
        projections = pts_centered[:, 0] * vx + pts_centered[:, 1] * vy
        
        # Check Length
        length_major = projections.max() - projections.min()
        if length_major < min_width_px:
            continue

        # --- Stage 3: Straightness Check ---
        
        # Calculate perpendicular distance (residuals)
        # In 2D with unit vector (vx, vy), dist is cross product:
        # dist = |(y-y0)*vx - (x-x0)*vy|
        # (We use the centered points, so x0,y0 are effectively 0)
        dists = np.abs(pts_centered[:, 1] * vx - pts_centered[:, 0] * vy)
        
        median_dist = np.median(dists)

        if median_dist >= straight_eps:
            return True

    return False


def _score_long_nonstraight_components(binary, min_len_ratio=0.80, straight_eps=1.5, use_dilation=True):
    h, w = binary.shape
    work = binary
    if use_dilation:
        work = cv2.dilate(work, np.ones((4, 4), np.uint8), iterations=2)

    contours, _ = cv2.findContours(work, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    min_width_px = w * min_len_ratio

    total_score = 0.0
    best_score = 0.0
    for cnt in contours:
        pts = cnt.reshape(-1, 2).astype(np.float32)
        if pts.shape[0] < 50:
            continue

        _, _, bw, _ = cv2.boundingRect(cnt)
        if bw < min_width_px:
            continue

        line_params = cv2.fitLine(pts, cv2.DIST_L2, 0, 0.01, 0.01)
        vx, vy = line_params[0][0], line_params[1][0]
        x0, y0 = line_params[2][0], line_params[3][0]

        pts_centered = pts - np.array([x0, y0], dtype=np.float32)
        projections = pts_centered[:, 0] * vx + pts_centered[:, 1] * vy
        length_major = projections.max() - projections.min()
        if length_major < min_width_px:
            continue

        dists = np.abs(pts_centered[:, 1] * vx - pts_centered[:, 0] * vy)
        median_dist = float(np.median(dists))

        length_factor = float(length_major / max(min_width_px, 1e-6))
        nonstraight_factor = max(0.0, median_dist / max(straight_eps, 1e-6))
        component_score = length_factor * nonstraight_factor

        total_score += component_score
        best_score = max(best_score, component_score)

    return best_score, total_score


def suppress_dark_border_artifacts(
    img,
    dark_thresh=40,
    left_margin_ratio=0.06,
    right_margin_ratio=0.02,
    top_margin_ratio=0.02,
    bottom_margin_ratio=0.10,
    min_area=1000,
    max_width_ratio=0.18,
    max_height_ratio=0.25,
    min_fill_ratio=0.35,
):
    if img.ndim == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img.copy()

    h, w = gray.shape
    left_margin = int(w * max(0.0, left_margin_ratio))
    right_margin = int(w * max(0.0, right_margin_ratio))
    top_margin = int(h * max(0.0, top_margin_ratio))
    bottom_margin = int(h * max(0.0, bottom_margin_ratio))

    dark_mask = (gray <= int(dark_thresh)).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(dark_mask, connectivity=8)

    out = gray.copy()
    for i in range(1, num_labels):
        x, y, bw, bh, area = stats[i]
        if area < int(min_area):
            continue

        touches_border_band = (
            (left_margin > 0 and x <= left_margin)
            or (right_margin > 0 and (x + bw) >= (w - right_margin))
            or (top_margin > 0 and y <= top_margin)
            or (bottom_margin > 0 and (y + bh) >= (h - bottom_margin))
        )
        if not touches_border_band:
            continue

        fill_ratio = float(area) / max(float(bw * bh), 1.0)
        if (bw / max(float(w), 1.0)) > float(max_width_ratio):
            continue
        if (bh / max(float(h), 1.0)) > float(max_height_ratio):
            continue
        if fill_ratio < float(min_fill_ratio):
            continue

        out[labels == i] = 255

    return out


def remove_compact_border_blobs(
    binary,
    left_margin_ratio=0.06,
    right_margin_ratio=0.02,
    top_margin_ratio=0.02,
    bottom_margin_ratio=0.10,
    min_area=800,
    max_width_ratio=0.18,
    max_height_ratio=0.25,
    min_fill_ratio=0.30,
):
    if binary.ndim != 2:
        raise ValueError("remove_compact_border_blobs expects a single-channel binary image")

    h, w = binary.shape
    left_margin = int(w * max(0.0, left_margin_ratio))
    right_margin = int(w * max(0.0, right_margin_ratio))
    top_margin = int(h * max(0.0, top_margin_ratio))
    bottom_margin = int(h * max(0.0, bottom_margin_ratio))

    fg = (binary > 0).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)

    out = binary.copy()
    for i in range(1, num_labels):
        x, y, bw, bh, area = stats[i]
        if area < int(min_area):
            continue

        touches_border_band = (
            (left_margin > 0 and x <= left_margin)
            or (right_margin > 0 and (x + bw) >= (w - right_margin))
            or (top_margin > 0 and y <= top_margin)
            or (bottom_margin > 0 and (y + bh) >= (h - bottom_margin))
        )
        if not touches_border_band:
            continue

        fill_ratio = float(area) / max(float(bw * bh), 1.0)
        if (bw / max(float(w), 1.0)) > float(max_width_ratio):
            continue
        if (bh / max(float(h), 1.0)) > float(max_height_ratio):
            continue
        if fill_ratio < float(min_fill_ratio):
            continue

        out[labels == i] = 0

    return out

def threshold_by_bsearch_long_component(
    img,
    invert=True,
    min_len_ratio=0.80,
    blur_ksize=3,
    downscale_factor=1.0, # <--- NEW: Process on smaller image for speed
    use_dilation=True,
    eval_dilation_kernel_size=4,
    eval_dilation_iterations=2,
    min_long_components=3,
    mode="score_search",
    max_iter=12,
    coarse_step=8,
    straight_eps=1.5,
    weight_bg=0.7,
    weight_curve=0.3,
    target_fg_ratio=0.08,
    score_ignore_left_ratio=0.03,
    score_ignore_right_ratio=0.03,
    score_ignore_top_ratio=0.02,
    score_ignore_bottom_ratio=0.12,
    return_debug=False,
    debug_delta_threshold=8,
    contrast_aware_enabled=False,
    contrast_aware_low=0.30,
    contrast_aware_high=0.55,
    contrast_aware_max_delta_threshold=10,
    contrast_aware_policy="balanced",
):
    # 1) Grayscale
    if img.ndim == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img.copy()

    # 2) Resize for speed (Binary search on small image)
    # We will find the best threshold on the small image, then apply it to the original.
    h, w = gray.shape
    small_h = max(int(h * downscale_factor), 1)
    small_w = max(int(w * downscale_factor), 1)
    
    if downscale_factor < 1.0:
        gray_small = cv2.resize(gray, (small_w, small_h), interpolation=cv2.INTER_AREA)
    else:
        gray_small = gray

    gray_small_for_contrast = gray_small.copy()

    # 3) Blur
    if blur_ksize and blur_ksize >= 3:
        gray_small = cv2.GaussianBlur(gray_small, (blur_ksize, blur_ksize), 0)

    ttype = cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY

    p10 = float(np.percentile(gray_small_for_contrast, 10))
    p90 = float(np.percentile(gray_small_for_contrast, 90))
    contrast_score = float(np.clip((p90 - p10) / 255.0, 0.0, 1.0))

    eval_kernel_size = max(int(eval_dilation_kernel_size), 1)
    if eval_kernel_size % 2 == 0:
        eval_kernel_size += 1
    eval_iterations = max(int(eval_dilation_iterations), 1)
    required_components = max(int(min_long_components), 1)

    def evaluate_threshold(th):
        _, bw = cv2.threshold(gray_small, th, 255, ttype)

        if use_dilation:
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (eval_kernel_size, eval_kernel_size))
            bw_eval = cv2.dilate(bw, kernel, iterations=eval_iterations)
        else:
            bw_eval = bw

        num_labels, _, stats, _ = cv2.connectedComponentsWithStats((bw_eval > 0).astype(np.uint8), connectivity=8)
        min_width_px = float(bw_eval.shape[1]) * float(min_len_ratio)
        qualifying = 0
        for i in range(1, num_labels):
            comp_w = float(stats[i, cv2.CC_STAT_WIDTH])
            if comp_w >= min_width_px:
                qualifying += 1

        fg_ratio = float(np.count_nonzero(bw_eval)) / max(bw_eval.size, 1)
        return qualifying, fg_ratio

    def evaluate_with_components(gray_src, th):
        _, bw = cv2.threshold(gray_src, th, 255, ttype)

        if use_dilation:
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (eval_kernel_size, eval_kernel_size))
            bw_eval = cv2.dilate(bw, kernel, iterations=eval_iterations)
        else:
            bw_eval = bw

        num_labels, _, stats, _ = cv2.connectedComponentsWithStats((bw_eval > 0).astype(np.uint8), connectivity=8)
        min_width_px = float(bw_eval.shape[1]) * float(min_len_ratio)
        components = []
        for i in range(1, num_labels):
            comp_w = float(stats[i, cv2.CC_STAT_WIDTH])
            if comp_w < min_width_px:
                continue
            components.append(
                {
                    "x": int(stats[i, cv2.CC_STAT_LEFT]),
                    "y": int(stats[i, cv2.CC_STAT_TOP]),
                    "w": int(stats[i, cv2.CC_STAT_WIDTH]),
                    "h": int(stats[i, cv2.CC_STAT_HEIGHT]),
                    "area": int(stats[i, cv2.CC_STAT_AREA]),
                }
            )

        fg_ratio = float(np.count_nonzero(bw_eval)) / max(bw_eval.size, 1)
        return {
            "threshold": int(th),
            "qualifying": int(len(components)),
            "fg_ratio": float(fg_ratio),
            "min_width_px": float(min_width_px),
            "components": components,
            "bw": bw,
            "bw_eval": bw_eval,
        }

    # 4) Threshold Search (smallest passing threshold)
    step = max(int(coarse_step), 1)
    candidates = list(range(0, 256, step))
    if candidates[-1] != 255:
        candidates.append(255)

    evaluated = [(th, *evaluate_threshold(th)) for th in candidates]
    passing = [item for item in evaluated if item[1] >= required_components]

    best_thresh = None
    coarse_best = None
    refined = []
    refined_passing = []
    selection_policy = "smallest_passing"
    contrast_alpha = 0.0
    contrast_delta = 0
    if passing:
        coarse_best = min(passing, key=lambda x: x[0])[0]
        lo_ref = max(0, coarse_best - step)
        hi_ref = min(255, coarse_best + step)

        refined = [(th, *evaluate_threshold(th)) for th in range(lo_ref, hi_ref + 1)]
        refined_passing = [item for item in refined if item[1] >= required_components]
        if refined_passing:
            best_thresh = min(refined_passing, key=lambda x: x[0])[0]

            if contrast_aware_enabled:
                low = float(np.clip(contrast_aware_low, 0.0, 1.0))
                high = float(np.clip(contrast_aware_high, 0.0, 1.0))
                if high < low:
                    low, high = high, low
                denom = max(high - low, 1e-6)
                contrast_alpha = float(np.clip((contrast_score - low) / denom, 0.0, 1.0))

                max_delta = max(int(contrast_aware_max_delta_threshold), 0)
                policy = str(contrast_aware_policy)
                if policy == "preserve_curve":
                    delta_scale = 1.0
                else:
                    delta_scale = 0.7
                    policy = "balanced"

                contrast_delta = int(round(float(max_delta) * contrast_alpha * delta_scale))
                if contrast_alpha > 0.0 and max_delta > 0:
                    contrast_delta = max(contrast_delta, 1)

                target_thresh = min(int(best_thresh) + int(contrast_delta), 255)
                target_candidates = [item for item in refined_passing if int(item[0]) >= target_thresh]
                if target_candidates:
                    best_thresh = min(target_candidates, key=lambda x: x[0])[0]
                else:
                    best_thresh = max(refined_passing, key=lambda x: x[0])[0]
                selection_policy = f"contrast_aware_{policy}"
    else:
        # fallback: keep threshold that maximizes long-component count,
        # then prefer cleaner foreground ratio, then smaller threshold
        if evaluated:
            best_thresh = max(evaluated, key=lambda x: (x[1], -x[2], -x[0]))[0]
            selection_policy = "fallback_max_components"

    # 5) Final Apply (Return full resolution result)
    # If no threshold found, return None or a fallback
    if best_thresh is None:
        if return_debug:
            debug = {
                "best_thresh": None,
                "coarse_best": coarse_best,
                "required_components": int(required_components),
                "min_len_ratio": float(min_len_ratio),
                "coarse_step": int(step),
                "coarse_evaluated": [
                    {
                        "threshold": int(th),
                        "qualifying": int(qualifying),
                        "fg_ratio": float(fg_ratio),
                    }
                    for th, qualifying, fg_ratio in evaluated
                ],
                "refined_evaluated": [
                    {
                        "threshold": int(th),
                        "qualifying": int(qualifying),
                        "fg_ratio": float(fg_ratio),
                    }
                    for th, qualifying, fg_ratio in refined
                ],
                "selected_candidates": [],
                "selection_policy": selection_policy,
                "contrast_score": float(contrast_score),
                "contrast_p10": float(p10),
                "contrast_p90": float(p90),
                "contrast_alpha": float(contrast_alpha),
                "contrast_delta": int(contrast_delta),
                "contrast_aware_enabled": bool(contrast_aware_enabled),
                "contrast_aware_low": float(contrast_aware_low),
                "contrast_aware_high": float(contrast_aware_high),
                "contrast_aware_max_delta_threshold": int(contrast_aware_max_delta_threshold),
                "contrast_aware_policy": str(contrast_aware_policy),
            }
            return None, None, debug
        return None, None
        
    # Re-blur original if needed (optional, for consistency)
    if blur_ksize and blur_ksize >= 3:
        gray = cv2.GaussianBlur(gray, (blur_ksize, blur_ksize), 0)
        
    _, best_bw = cv2.threshold(gray, best_thresh, 255, ttype)

    if not return_debug:
        return best_thresh, best_bw

    first_passing_thresh = min((item[0] for item in passing), default=None)
    conservative_thresh = min(int(best_thresh) + max(int(debug_delta_threshold), 1), 255)
    selected_pairs = [
        ("first_passing", first_passing_thresh),
        ("chosen", int(best_thresh)),
        ("conservative", conservative_thresh),
    ]

    seen = set()
    selected_candidates = []
    for label, th in selected_pairs:
        if th is None:
            continue
        th = int(th)
        if th in seen:
            continue
        seen.add(th)
        info = evaluate_with_components(gray, th)
        info["label"] = label
        selected_candidates.append(info)

    debug = {
        "best_thresh": int(best_thresh),
        "first_passing_thresh": int(first_passing_thresh) if first_passing_thresh is not None else None,
        "conservative_thresh": int(conservative_thresh),
        "coarse_best": int(coarse_best) if coarse_best is not None else None,
        "required_components": int(required_components),
        "min_len_ratio": float(min_len_ratio),
        "coarse_step": int(step),
        "selection_policy": selection_policy,
        "contrast_score": float(contrast_score),
        "contrast_p10": float(p10),
        "contrast_p90": float(p90),
        "contrast_alpha": float(contrast_alpha),
        "contrast_delta": int(contrast_delta),
        "contrast_aware_enabled": bool(contrast_aware_enabled),
        "contrast_aware_low": float(contrast_aware_low),
        "contrast_aware_high": float(contrast_aware_high),
        "contrast_aware_max_delta_threshold": int(contrast_aware_max_delta_threshold),
        "contrast_aware_policy": str(contrast_aware_policy),
        "coarse_evaluated": [
            {
                "threshold": int(th),
                "qualifying": int(qualifying),
                "fg_ratio": float(fg_ratio),
            }
            for th, qualifying, fg_ratio in evaluated
        ],
        "refined_evaluated": [
            {
                "threshold": int(th),
                "qualifying": int(qualifying),
                "fg_ratio": float(fg_ratio),
            }
            for th, qualifying, fg_ratio in refined
        ],
        "selected_candidates": selected_candidates,
    }

    return int(best_thresh), best_bw, debug

def repair_vertical_gaps(bin_img, gap_size=15):
    """
    Connects broken lines using 3 distinct thin kernels (Vertical, Left-Diag, Right-Diag).
    This allows connecting slanted gaps without merging adjacent parallel lines.
    
    Args:
        gap_size: How far to search for a connection (height of the kernel).
    """
    # 1. Vertical Kernel (Strictly 1 pixel wide)
    # Shape:
    # [1]
    # [1]
    # [1]
    v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, gap_size))
    repaired_v = cv2.morphologyEx(bin_img, cv2.MORPH_CLOSE, v_kernel)

    # 2. Left Diagonal Kernel (Width approx gap_size/2 to handle slant)
    # Shape:
    # [1 0 0]
    # [0 1 0]
    # [0 0 1]
    d_size = gap_size // 3 
    d1_kernel = np.eye(d_size, dtype=np.uint8)
    repaired_d1 = cv2.morphologyEx(bin_img, cv2.MORPH_CLOSE, d1_kernel)

    # 3. Right Diagonal Kernel (Flip of Left)
    # Shape:
    # [0 0 1]
    # [0 1 0]
    # [1 0 0]
    d2_kernel = np.fliplr(d1_kernel)
    repaired_d2 = cv2.morphologyEx(bin_img, cv2.MORPH_CLOSE, d2_kernel)

    # Combine all 3 results (Logical OR)
    # This keeps pixels that were connected in ANY of the 3 directions
    combined = cv2.bitwise_or(repaired_v, repaired_d1)
    combined = cv2.bitwise_or(combined, repaired_d2)
    
    return combined
