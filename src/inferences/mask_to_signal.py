"""Turn one nnUNet lead-segmentation mask into a 12-lead signal record.

process_prediction_row is the per-image entry point: it traces each lead's
waveform from the mask, optionally refines it with the hybrid model, and
writes the WFDB record plus metadata."""

from __future__ import annotations

from collections.abc import Callable
import time
from pathlib import Path
from types import ModuleType
from typing import Any
import numpy as np
from PIL import Image
import torch
import wfdb
from src.hybrid_ecg_digitiser import (
    DEFAULT_SIGNAL_SAMPLES,
    ensure_dense_waveforms,
    lead_metadata_rows,
    lead_order_from_mapping,
    signals_to_dense_matrix,
)
from src.pipeline.ecg_digitiser_support import (
    write_json,
)
from src.pipeline.segmentation_trace import (
    extract_waveforms_from_segmentation_mask,
)
from src.utils.logging import print_kv


def pil_rgb_to_tensor(image: Image.Image) -> torch.Tensor:
    rgb = image.convert("RGB")
    array = np.array(rgb, dtype=np.uint8, copy=True)
    return torch.from_numpy(array).permute(2, 0, 1).contiguous()


def grayscale_to_tensor(image: Image.Image) -> torch.Tensor:
    gray = image.convert("L")
    array = np.asarray(gray, dtype=np.uint8)
    return torch.from_numpy(array).unsqueeze(0).contiguous()


def load_hybrid_refiner_bundle(checkpoint_path: Path, device_text: str) -> dict[str, Any]:
    from src.models.hybrid_ecg_digitiser_module import HybridEcgDigitiserLitModule

    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Hybrid refiner checkpoint not found: {checkpoint_path}")
    device = torch.device(device_text if str(device_text).strip() else "cpu")
    module = HybridEcgDigitiserLitModule.load_from_checkpoint(str(checkpoint_path), map_location=device)
    module.eval()
    module.to(device)
    return {"module": module, "device": device}


def run_hybrid_refiner(
    *,
    bundle: dict[str, Any],
    provisional_waveform: np.ndarray,
    provisional_visibility: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    module = bundle["module"]
    device = bundle["device"]
    with torch.no_grad():
        refined, confidence = module(
            provisional_waveform=torch.from_numpy(np.asarray(provisional_waveform, dtype=np.float32)).unsqueeze(0).to(device),
            provisional_visibility=torch.from_numpy(np.asarray(provisional_visibility, dtype=np.float32)).unsqueeze(0).to(device),
        )
    return (
        refined.squeeze(0).detach().cpu().numpy().astype(np.float32),
        confidence.squeeze(0).detach().cpu().numpy().astype(np.float32),
    )


def save_segmentation_overlay(image_tensor: torch.Tensor, mask_tensor: torch.Tensor, output_path: Path) -> None:
    image_np = image_tensor.permute(1, 2, 0).cpu().numpy().astype(np.uint8, copy=False)
    mask_np = mask_tensor.squeeze(0).cpu().numpy().astype(np.uint8, copy=False)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    overlay_np = np.array(image_np, copy=True)
    masked_pixels = mask_np > 0
    if np.any(masked_pixels):
        heatmap_np = np.zeros_like(overlay_np)
        heatmap_np[..., 0] = mask_np
        heatmap_np[..., 1] = np.clip(mask_np.astype(np.uint16) * 3 // 4, 0, 255).astype(np.uint8)
        overlay_np[masked_pixels] = (
            (overlay_np[masked_pixels].astype(np.uint16) * 13)
            + (heatmap_np[masked_pixels].astype(np.uint16) * 7)
        ) // 20
    Image.fromarray(overlay_np, mode="RGB").save(output_path)


def build_signal_values_from_prediction(
    rotated_image: torch.Tensor,
    mask_tensor: torch.Tensor,
    helper_module: ModuleType,
) -> dict[str, np.ndarray | None]:
    signal_masks_cropped, signal_positions_cropped, _ = helper_module.cut_binary(
        mask_tensor, rotated_image
    )
    x_pixel_list = [mask.shape[2] for mask in signal_masks_cropped.values() if mask is not None]
    if not x_pixel_list:
        raise ValueError("No lead masks detected in predicted segmentation.")

    x_pixel_list_median = np.median(x_pixel_list)
    x_pixel_list_below_2x_median_mean = np.mean([value for value in x_pixel_list if value < 2 * x_pixel_list_median])
    sec_per_pixel = 2.5 / x_pixel_list_below_2x_median_mean
    mm_per_pixel = 25 * sec_per_pixel
    sec_per_pixel = mm_per_pixel / 25
    mv_per_pixel = mm_per_pixel / 10

    signals_predicted: dict[str, np.ndarray | None] = {}
    for lead in lead_order_from_mapping(getattr(helper_module, "LEAD_LABEL_MAPPING", None)):
        mask = signal_masks_cropped.get(lead)
        if mask is not None:
            signals_predicted[lead] = helper_module.vectorise(
                rotated_image,
                mask,
                signal_positions_cropped[lead]["y1"],
                sec_per_pixel,
                mv_per_pixel,
                helper_module.Y_SHIFT_RATIO,
                lead,
            ).detach().cpu().numpy()
        else:
            signals_predicted[lead] = None
    return signals_predicted


def pack_signal_values(
    signal_values: dict[str, np.ndarray | None],
    *,
    helper_module: ModuleType,
) -> tuple[np.ndarray, list[str]]:
    available = {
        signal_name: np.asarray(signal_values[signal_name], dtype=np.float32)
        for signal_name in lead_order_from_mapping(getattr(helper_module, "LEAD_LABEL_MAPPING", None))
        if signal_values.get(signal_name) is not None
    }
    if not available:
        raise ValueError("Signal dictionary is empty after vectorization.")

    num_samples = int(helper_module.LONG_SIGNAL_LENGTH_SEC * helper_module.FREQUENCY)
    signal_list: list[np.ndarray] = []
    for signal in available.values():
        if len(signal) < num_samples:
            nan_signal = np.empty(num_samples)
            nan_signal[:] = np.nan
            nan_signal[: int(len(signal))] = signal
            signal_list.append(nan_signal)
        else:
            signal_list.append(signal)
    sig_names = list(available.keys())
    signals = np.array(signal_list).T
    if signals.shape[0] == 0:
        raise ValueError("Vectorized signal array is empty.")
    if (np.nanmax(signals) > 10) or (np.nanmin(signals) < -10):
        max_val = np.nanmax(signals)
        min_val = np.nanmin(signals)
        signals = (signals - min_val) / (max_val - min_val) * 2 - 1
    return signals, sig_names


def merge_signal_values(
    primary: dict[str, np.ndarray | None],
    fallback: dict[str, np.ndarray | None],
    *,
    helper_module: ModuleType,
) -> tuple[dict[str, np.ndarray | None], np.ndarray]:
    lead_order = lead_order_from_mapping(getattr(helper_module, "LEAD_LABEL_MAPPING", None))
    merged: dict[str, np.ndarray | None] = {}
    fallback_used = np.zeros((len(lead_order),), dtype=bool)
    for index, lead in enumerate(lead_order):
        primary_values = primary.get(lead)
        if primary_values is not None and np.asarray(primary_values).size > 0:
            merged[lead] = np.asarray(primary_values, dtype=np.float32)
            continue
        fallback_values = fallback.get(lead)
        if fallback_values is not None and np.asarray(fallback_values).size > 0:
            merged[lead] = np.asarray(fallback_values, dtype=np.float32)
            fallback_used[index] = True
            continue
        merged[lead] = None
    return merged, fallback_used


def write_digitized_record(
    *,
    record_id: str,
    signals: np.ndarray,
    sig_names: list[str],
    output_dir: Path,
    helper_module: ModuleType,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    wfdb.wrsamp(
        record_id,
        fs=helper_module.FREQUENCY,
        units=[helper_module.SIGNAL_UNITS] * signals.shape[1],
        sig_name=sig_names,
        p_signal=np.nan_to_num(signals),
        write_dir=str(output_dir),
        fmt=[helper_module.FMT] * signals.shape[1],
        adc_gain=[helper_module.ADC_GAIN] * signals.shape[1],
        baseline=[helper_module.BASELINE] * signals.shape[1],
    )


def write_hybrid_metadata(*, record_id: str, metadata_rows: list[dict[str, Any]], output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "record_id": record_id,
        "leads": metadata_rows,
        "lead_count": len(metadata_rows),
    }
    output_path = output_dir / f"{record_id}.json"
    write_json(output_path, payload)
    return output_path


def write_trace_metadata(*, record_id: str, payload: dict[str, Any], output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{record_id}.json"
    write_json(output_path, payload)
    return output_path


def maybe_profile_postprocess(
    *,
    profiling_mode: str,
    trace_dir: Path,
    trace_name: str,
    enabled: bool,
    func: Any,
) -> Any:
    if not enabled or profiling_mode != "torch":
        return func()

    activities = [torch.profiler.ProfilerActivity.CPU]
    if torch.cuda.is_available():
        activities.append(torch.profiler.ProfilerActivity.CUDA)

    trace_dir.mkdir(parents=True, exist_ok=True)
    with torch.profiler.profile(activities=activities, record_shapes=True) as prof:
        result = func()
    prof.export_chrome_trace(str(trace_dir / f"{trace_name}.json"))
    return result


def process_prediction_row(
    row: dict[str, Any],
    *,
    helper_module: ModuleType,
    segmentation_workspace_dir: Path,
    raw_mask_dir: Path,
    overlay_dir: Path,
    digitized_dir: Path,
    hybrid_metadata_dir: Path | None,
    trace_metadata_dir: Path | None,
    hybrid_bundle: dict[str, Any] | None,
    postprocess_mode: str,
    trace_cfg: dict[str, Any],
    trace_debug_cfg: dict[str, Any] | None,
    profiling_mode: str,
    profiler_trace_dir: Path,
    enable_torch_profiler: bool,
    trace_debug_dir: Path | None,
    phase_durations_sec: dict[str, float] | None = None,
    phase_logging_enabled: bool = False,
) -> dict[str, Any]:
    record_id = str(row["record_id"])

    def timed_call(name: str, func: Callable[[], Any]) -> Any:
        if phase_logging_enabled:
            print_kv("digitize.phase_start", {"record_id": record_id, "phase": name}, style="cyan")
        started = time.perf_counter()
        result = func()
        elapsed_sec = round(time.perf_counter() - started, 4)
        if phase_durations_sec is not None:
            phase_durations_sec[name] = elapsed_sec
        if phase_logging_enabled:
            print_kv(
                "digitize.phase_complete",
                {"record_id": record_id, "phase": name, "duration_sec": elapsed_sec},
                style="green",
            )
        return result

    staged_input_path = Path(str(row["staged_input_path"]))
    workspace_mask_path = segmentation_workspace_dir / f"{record_id}.png"
    if not workspace_mask_path.is_file():
        raise FileNotFoundError(f"Predicted mask not found: {workspace_mask_path}")

    public_mask_path = raw_mask_dir / f"{record_id}.png"
    overlay_path = overlay_dir / f"{record_id}.png"
    def load_rotated_image() -> torch.Tensor:
        with Image.open(staged_input_path) as staged_image:
            return pil_rgb_to_tensor(staged_image)

    rotated_image = timed_call("load_staged_image_sec", load_rotated_image)

    def load_mask_and_write_raw_copy() -> tuple[Image.Image, torch.Tensor]:
        with Image.open(workspace_mask_path) as workspace_mask_image:
            workspace_mask = workspace_mask_image.convert("L")
            workspace_mask.save(public_mask_path)
            return workspace_mask, grayscale_to_tensor(workspace_mask)

    workspace_mask, mask_tensor = timed_call(
        "load_mask_and_write_raw_sec",
        load_mask_and_write_raw_copy,
    )

    def process_case() -> tuple[np.ndarray, list[str], str | None, str | None]:
        timed_call(
            "write_overlay_sec",
            lambda: save_segmentation_overlay(rotated_image, mask_tensor, overlay_path),
        )
        trace_metadata_path: str | None = None
        if postprocess_mode == "viterbi_trace":
            trace_runtime_cfg = dict(trace_cfg)
            if trace_debug_cfg is not None:
                trace_runtime_cfg["debug"] = dict(trace_debug_cfg)
            traced_signal_values, trace_metadata = timed_call(
                "trace_extract_sec",
                lambda: extract_waveforms_from_segmentation_mask(
                    rotated_image,
                    mask_tensor,
                    helper_module,
                    trace_runtime_cfg,
                    debug_dir=trace_debug_dir,
                ),
            )
            if trace_metadata_dir is not None:
                trace_metadata_path = str(
                    timed_call(
                        "write_trace_metadata_sec",
                        lambda: write_trace_metadata(
                            record_id=record_id,
                            payload=trace_metadata,
                            output_dir=trace_metadata_dir,
                        ).resolve(),
                    )
                )
            if trace_metadata.get("fallback_leads"):
                legacy_signal_values = timed_call(
                    "legacy_signal_extract_sec",
                    lambda: build_signal_values_from_prediction(rotated_image, mask_tensor, helper_module),
                )
                signal_values, fallback_used = timed_call(
                    "merge_fallback_signals_sec",
                    lambda: merge_signal_values(
                        traced_signal_values,
                        legacy_signal_values,
                        helper_module=helper_module,
                    ),
                )
            else:
                signal_values = traced_signal_values
                fallback_used = np.zeros(
                    (len(lead_order_from_mapping(getattr(helper_module, "LEAD_LABEL_MAPPING", None))),),
                    dtype=bool,
                )
        else:
            signal_values = timed_call(
                "legacy_signal_extract_sec",
                lambda: build_signal_values_from_prediction(rotated_image, mask_tensor, helper_module),
            )
            fallback_used = np.zeros(
                (len(lead_order_from_mapping(getattr(helper_module, "LEAD_LABEL_MAPPING", None))),),
                dtype=bool,
            )
        signals, sig_names = timed_call(
            "pack_signals_sec",
            lambda: pack_signal_values(signal_values, helper_module=helper_module),
        )
        hybrid_metadata_path: str | None = None
        if hybrid_bundle is not None:
            lead_order = lead_order_from_mapping(getattr(helper_module, "LEAD_LABEL_MAPPING", None))
            provisional_waveform, provisional_visibility = timed_call(
                "prepare_hybrid_inputs_sec",
                lambda: signals_to_dense_matrix(
                    signal_values,
                    lead_order=lead_order,
                    target_samples=DEFAULT_SIGNAL_SAMPLES,
                ),
            )
            provisional_input = np.nan_to_num(provisional_waveform, nan=0.0).astype(np.float32)
            refined_waveform, confidence = timed_call(
                "hybrid_refiner_sec",
                lambda: run_hybrid_refiner(
                    bundle=hybrid_bundle,
                    provisional_waveform=provisional_input,
                    provisional_visibility=provisional_visibility.astype(np.float32),
                ),
            )

            fallback_source = timed_call(
                "prepare_hybrid_fallback_sec",
                lambda: ensure_dense_waveforms(
                    provisional_waveform,
                    provisional_visibility,
                    fill_missing=True,
                ),
            )
            fallback_mask = np.any(~np.isfinite(refined_waveform), axis=1)
            if np.any(fallback_mask):
                refined_waveform[fallback_mask] = fallback_source[fallback_mask]
            metadata_rows = timed_call(
                "build_hybrid_metadata_rows_sec",
                lambda: lead_metadata_rows(
                    lead_order=lead_order,
                    confidence=confidence.tolist(),
                    visibility=provisional_visibility,
                    fallback_used=np.logical_or(fallback_mask, fallback_used).tolist(),
                ),
            )
            if hybrid_metadata_dir is not None:
                hybrid_metadata_path = str(
                    timed_call(
                        "write_hybrid_metadata_sec",
                        lambda: write_hybrid_metadata(
                            record_id=record_id,
                            metadata_rows=metadata_rows,
                            output_dir=hybrid_metadata_dir,
                        ).resolve(),
                    )
                )
            signals = refined_waveform.T
            sig_names = list(lead_order)
        return signals, sig_names, hybrid_metadata_path, trace_metadata_path

    signals, sig_names, hybrid_metadata_path, trace_metadata_path = maybe_profile_postprocess(
        profiling_mode=profiling_mode,
        trace_dir=profiler_trace_dir,
        trace_name=record_id,
        enabled=enable_torch_profiler,
        func=process_case,
    )
    timed_call(
        "write_digitized_record_sec",
        lambda: write_digitized_record(
            record_id=record_id,
            signals=signals,
            sig_names=sig_names,
            output_dir=digitized_dir,
            helper_module=helper_module,
        ),
    )

    return {
        "record_id": record_id,
        "raw_mask_path": str(public_mask_path.resolve()),
        "overlay_path": str(overlay_path.resolve()),
        "digitized_dat_path": str((digitized_dir / f"{record_id}.dat").resolve()),
        "digitized_hea_path": str((digitized_dir / f"{record_id}.hea").resolve()),
        "signal_shape": list(signals.shape),
        "hybrid_metadata_path": hybrid_metadata_path,
        "trace_metadata_path": trace_metadata_path,
    }
