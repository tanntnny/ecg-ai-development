# ECG AI: from paper ECG images to 12-lead signals

Code for digitising photographed or scanned 12-lead ECG printouts into signals,
refining those signals, and predicting age, sex and cardiovascular risk from the
ECG images.

## Paper-to-code map

| Paper component | Where to read the code | How it is run (preset) |
| --- | --- | --- |
| Page cleanup: rotate, crop, align the ECG grid (OpenCV) | `src/pipeline/lead_geometry.py`, `src/pipeline/ecg_digitiser_crop_and_rotate.py`, `src/utils/image.py` | used inside the stages below |
| Ground-truth waveforms from annotated images (hint-guided **Viterbi**) | `src/pipeline/viterbi_trace.py` (search), `src/pipeline/qrs_detection.py` (QRS anchors), `src/pipeline/extract_ecg.py` (per-image driver) | `ecg-extracted-alpha-v1` |
| Lead segmentation network (nnUNet / U-Net) | `src/models/ecg_digitiser.py`, `src/models/ecg_digitiser_module.py`, `src/train_digitiser.py`; nnUNet vendored in `external/ECG-Digitiser` | `ecg-digitiser-train-tiny` (base model), `ecg-digitiser-finetune-v2`, `ecg-digitiser-*-single-label` |
| Mask to signal at inference (Viterbi on predicted masks) | `src/pipeline/segmentation_trace.py`, `src/inferences/mask_to_signal.py` | `ecg-digitiser-infer-batch` |
| Hybrid waveform refiner | `src/models/hybrid_ecg_digitiser.py`, `src/models/hybrid_ecg_digitiser_module.py`, `src/hybrid_ecg_digitiser.py` | `ecg-digitiser-hybrid-pretrain`, `-finetune`, `-infer` |
| Risk model (age, sex, `cv_risk`) | `src/models/ecg_digitiser_risk.py` | `ecg-digitiser-risk-train`, `ecg-digitiser-risk-infer` |
| HuBERT-ECG downstream model | `src/models/hubert_ecg.py`, `src/models/hubert_ecg_module.py` | no preset yet (see Notes) |
| Evaluation | `src/evals/ecg_digitiser.py`, `src/engines/lightning.py` | `ecg-digitiser-nnunet` |

`src/inferences/ecg_digitiser_batch.py` and `src/inferences/batch_bookkeeping.py`
only schedule the nnUNet runs and track progress; they do not change predictions.

## Setup

Python 3.10+ and [uv](https://docs.astral.sh/uv/):

```bash
uv sync
```

## Running

Every experiment is one YAML file in `conf/presets/`, run one stage at a time:

```bash
uv run python src/main.py <download|prepare|train|eval|inference> --preset conf/presets/<preset>.yaml
```

Order for the digitisation pipeline:

```bash
P=conf/presets
# 1. base segmentation model on synthetic ECG images (public data, downloaded)
uv run python src/main.py download  --preset $P/ecg-digitiser-download.yaml
uv run python src/main.py prepare   --preset $P/ecg-digitiser-prepare-tiny.yaml
uv run python src/main.py train     --preset $P/ecg-digitiser-train-tiny.yaml
uv run python src/main.py eval      --preset $P/ecg-digitiser-nnunet.yaml
# 2. fine-tune on annotated real ECG images (needs data/extracted-ecg-v2/raw/{images,csv})
uv run python src/main.py prepare   --preset $P/ecg-digitiser-finetune-v2.yaml
uv run python src/main.py train     --preset $P/ecg-digitiser-finetune-v2.yaml
# 3. images -> 12-lead signals
uv run python src/main.py inference --preset $P/ecg-digitiser-infer-batch.yaml
```

Viterbi ground-truth extraction runs on its own:
`prepare --preset $P/ecg-extracted-alpha-v1.yaml` (needs `data/ecg-alpha-v1/raw/{images,csv}`).
Step 2 reuses that preset's page-geometry settings, but not its outputs.

Then the hybrid refiner (`ecg-digitiser-hybrid-*`) and risk model
(`ecg-digitiser-risk-*`) use the same commands. Presets ending in `-smoke` run
the same code on a few samples to check the setup quickly.
`docs/experiments.md` lists every preset.

Outputs go to `outputs/<preset-id>/` (resolved config, checkpoints, metrics, predictions).

## Layout

```text
conf/presets/   one YAML per experiment
src/main.py     CLI: download, prepare, train, eval, inference (+ Slurm submit)
src/pipeline/   data preparation, image geometry, Viterbi tracing
src/models/     segmentation, hybrid refiner, risk, HuBERT-ECG
src/engines/    Lightning and external nnUNet training/inference backends
src/inferences/ batch image -> signal inference
src/evals/      evaluation
external/ECG-Digitiser/  vendored upstream ECG-Digitiser and nnUNet
tests/          pytest suite (`uv run python -m pytest`)
```

## Notes

- `external/ECG-Digitiser` is a copy of
  [felixkrones/ECG-Digitiser](https://github.com/felixkrones/ECG-Digitiser), including its nnUNet.
- The annotated real-image datasets under `data/` are not downloaded by any
  preset; they must be placed there by hand.
- HuBERT-ECG: the model code is here, but no preset or data module trains it yet.
- `src/main.py submit` sends a stage to a Slurm cluster; you don't need it to run locally.
