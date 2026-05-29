from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from src.pipeline.ecg_digitiser_dataset import LEAD_LABEL_MAPPING


FREQUENCY = 500
LONG_SIGNAL_LENGTH_SEC = 10
SHORT_SIGNAL_LENGTH_SEC = 2.5
SIGNAL_UNITS = "mV"
FMT = "16"
ADC_GAIN = 1000.0
BASELINE = 0
Y_SHIFT_RATIO = {
    "I": 12.6 / 21.59,
    "II": 9 / 21.59,
    "III": 5.4 / 21.59,
    "aVR": 12.6 / 21.59,
    "aVL": 9 / 21.59,
    "aVF": 5.4 / 21.59,
    "V1": 12.59 / 21.59,
    "V2": 9 / 21.59,
    "V3": 5.4 / 21.59,
    "V4": 12.59 / 21.59,
    "V5": 9 / 21.59,
    "V6": 5.4 / 21.59,
    "full": 2.1 / 21.59,
}


def get_rotation_angle(np_image: np.ndarray) -> float:
    lines = get_lines(np_image, threshold_HoughLines=1200)
    filtered_lines = filter_lines(lines, degree_window=30, parallelism_count=3, parallelism_window=2)
    if filtered_lines is None:
        return float("nan")
    return get_median_degrees(filtered_lines)


def get_median_degrees(lines: np.ndarray) -> float:
    lines = lines[:, 0, :]
    line_angles = [-(90 - line[1] * 180 / np.pi) for line in lines]
    return round(float(np.median(line_angles)), 4)


def is_within_x_degrees_of_horizontal(theta: float, degree_window: float) -> bool:
    theta_degrees = theta * 180 / np.pi
    return bool(abs(90 - theta_degrees) < degree_window)


def get_lines(np_image: np.ndarray, threshold_HoughLines: int = 1380, rho_resolution: int = 1):
    image = cv2.cvtColor(np_image, cv2.COLOR_RGB2BGR)
    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray_image, 50, 150, apertureSize=3)
    return cv2.HoughLines(edges, rho_resolution, np.pi / 180, threshold_HoughLines, None, 0, 0)


def filter_lines(lines, degree_window: int = 20, parallelism_count: int = 0, parallelism_window: int = 2):
    parallelism_radian = np.deg2rad(parallelism_window)
    filtered_lines = []
    if lines is not None:
        for line in lines:
            for rho, theta in line:
                if is_within_x_degrees_of_horizontal(theta, degree_window):
                    filtered_lines.append((rho, theta))

    parallel_lines = []
    if len(filtered_lines) > 0:
        for rho, theta in filtered_lines:
            count = 0
            for _, comp_theta in filtered_lines:
                if abs(theta - comp_theta) < parallelism_radian or abs((theta - comp_theta) - np.pi) < parallelism_radian:
                    count += 1
            if count >= parallelism_count:
                parallel_lines.append((rho, theta))
    if len(parallel_lines) == 0:
        return None
    return np.array(parallel_lines)[:, np.newaxis, :]


def cut_to_mask(img: torch.Tensor, mask: torch.Tensor, return_y1: bool = False):
    coords = torch.where(mask[0] >= 1)
    y_min, y_max = coords[0].min().item(), coords[0].max().item()
    x_min, x_max = coords[1].min().item(), coords[1].max().item()
    img = img[:, y_min : y_max + 1, x_min : x_max + 1]
    if return_y1:
        return img, y_min, x_min
    return img


def cut_binary(mask_to_use: torch.Tensor, image_rotated: torch.Tensor):
    signal_masks = {}
    signal_images = {}
    signal_positions = {}
    for lead_name, lead_value in LEAD_LABEL_MAPPING.items():
        binary_mask = torch.where(mask_to_use == lead_value, 1, 0)
        if binary_mask.sum() > 0:
            signal_img, y1, x1 = cut_to_mask(image_rotated, binary_mask, True)
            signal_mask = cut_to_mask(binary_mask, binary_mask)
            signal_images[lead_name] = signal_img
            signal_masks[lead_name] = signal_mask
            signal_positions[lead_name] = {"y1": y1, "x1": x1}
        else:
            signal_images[lead_name] = None
            signal_masks[lead_name] = None
            signal_positions[lead_name] = None
    return signal_masks, signal_positions, signal_images


def vectorise(
    image_rotated: torch.Tensor,
    mask: torch.Tensor,
    signal_cropped: int,
    sec_per_pixel: float,
    mV_per_pixel: float,
    y_shift_ratio: dict[str, float],
    lead: str,
) -> torch.Tensor:
    total_seconds_from_mask = round(torch.tensor(sec_per_pixel).item() * mask.shape[2], 1)
    if total_seconds_from_mask > (LONG_SIGNAL_LENGTH_SEC / 2):
        total_seconds = LONG_SIGNAL_LENGTH_SEC
        y_shift_ratio_ = y_shift_ratio["full"]
    else:
        total_seconds = SHORT_SIGNAL_LENGTH_SEC
        y_shift_ratio_ = y_shift_ratio[lead]
    values_needed = int(total_seconds * FREQUENCY)

    non_zero_mean = torch.tensor(
        [torch.mean(torch.nonzero(mask[0, :, i]).type(torch.float32)) for i in range(mask.shape[2])]
    )
    signal_cropped_shifted = (1 - y_shift_ratio_) * image_rotated.shape[1] - signal_cropped
    predicted_signal = (signal_cropped_shifted - non_zero_mean) * mV_per_pixel
    data_reshaped = predicted_signal.view(1, 1, predicted_signal.shape[0])
    resampled_data = F.interpolate(data_reshaped, size=values_needed, mode="linear", align_corners=False)
    return resampled_data.view(-1)
