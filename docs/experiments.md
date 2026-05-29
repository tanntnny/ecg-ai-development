# Experiments

This repository treats every YAML preset in `conf/presets/` as a full experiment contract. Run stages through `uv run python src/main.py <stage> --preset <preset>`.

## ECG-Digitiser Presets

| Preset | Purpose | `data.name` | `model.name` | Main workflow |
| --- | --- | --- | --- | --- |
| `ecg-digitiser-download.yaml` | Download ECG-Digitiser source data assets. | `ecg_digitiser` | `ecg_digitiser` | `download_ecg_digitiser_data` |
| `ecg-digitiser-prepare.yaml` | Prepare synthetic ECG-Digitiser nnUNet dataset artifacts. | `ecg_digitiser` | `ecg_digitiser` | `prepare_ecg_digitiser_data` |
| `ecg-digitiser-prepare-smoke.yaml` | Small prepare smoke test for the synthetic nnUNet dataset. | `ecg_digitiser` | `ecg_digitiser` | `prepare_ecg_digitiser_data` |
| `ecg-digitiser-prepare-tiny.yaml` | Compact prepare run for the synthetic nnUNet dataset. | `ecg_digitiser` | `ecg_digitiser` | `prepare_ecg_digitiser_data` |
| `ecg-digitiser-train.yaml` | Train the native Lightning ECG image segmentation model. | `ecg_digitiser` | `ecg_digitiser` | train only |
| `ecg-digitiser-train-smoke.yaml` | Small smoke training run for the segmentation model. | `ecg_digitiser` | `ecg_digitiser` | train only |
| `ecg-digitiser-train-tiny.yaml` | Compact segmentation training run. | `ecg_digitiser` | `ecg_digitiser` | train only |
| `ecg-digitiser-nnunet.yaml` | Evaluate the native Lightning segmentation model on the prepared test split. | `ecg_digitiser` | `ecg_digitiser` | eval only |
| `ecg-digitiser-infer-batch.yaml` | Prepare grayscale inference inputs, then run segmentation inference over them. | `ecg_digitiser` | `ecg_digitiser` | `prepare_ecg_digitiser_infer_inputs` then inference |

## Extracted-ECG v2 Presets

| Preset | Purpose | `data.name` | `model.name` | Main workflow |
| --- | --- | --- | --- | --- |
| `ecg-extracted-alpha-v1.yaml` | Extract ECG waveforms from image and point assets and build preprocessed tensors. | `extracted_ecg_v2` | `ecg_digitiser` | `extract_ecg_dataset` composite prepare |
| `ecg-digitiser-finetune-v2.yaml` | Prepare extracted-v2 ECG image data and fine-tune the native segmentation model. | `ecg_digitiser` | `ecg_digitiser` | `prepare_ecg_digitiser_finetune_v2` then train |
| `ecg-digitiser-finetune-v2-smoke.yaml` | Small smoke test for extracted-v2 preparation and fine-tuning. | `ecg_digitiser` | `ecg_digitiser` | `prepare_ecg_digitiser_finetune_v2` then train |

## Multitask Risk Presets

| Preset | Purpose | `data.name` | `model.name` | Main workflow |
| --- | --- | --- | --- | --- |
| `ecg-digitiser-risk-train.yaml` | Train the multitask image model that predicts segmentation, age, sex, and `cv_risk`. | `ecg_digitiser` | `ecg_digitiser_risk` | `prepare_ecg_digitiser_finetune_v2` then train |
| `ecg-digitiser-risk-train-smoke.yaml` | Small smoke test for multitask risk training. | `ecg_digitiser` | `ecg_digitiser_risk` | `prepare_ecg_digitiser_finetune_v2` then train |
| `ecg-digitiser-risk-infer.yaml` | Run multitask inference and write scalar targets plus segmentation probabilities. | `ecg_digitiser` | `ecg_digitiser_risk` | inference only |

## Hybrid Refiner Presets

| Preset | Purpose | `data.name` | `model.name` | Main workflow |
| --- | --- | --- | --- | --- |
| `ecg-digitiser-hybrid-pretrain.yaml` | Prepare hybrid refiner training artifacts. | `ecg_digitiser` | `hybrid_ecg_digitiser` | `prepare_hybrid_ecg_digitiser_data` |
| `ecg-digitiser-hybrid-finetune.yaml` | Prepare or continue hybrid refiner training artifacts. | `ecg_digitiser` | `hybrid_ecg_digitiser` | `prepare_hybrid_ecg_digitiser_data` |
| `ecg-digitiser-hybrid-infer.yaml` | Run hybrid refiner inference over prepared artifact manifests. | `ecg_digitiser` | `hybrid_ecg_digitiser` | inference only |
| `ecg-digitiser-hybrid-infer-extracted-v2-test.yaml` | Run hybrid inference on the extracted-v2 artifact test split. | `ecg_digitiser` | `hybrid_ecg_digitiser` | inference only |

## Notes

- There is no supported monolithic `pipeline` or `run` command in the main CLI. Run `download`, `prepare`, `train`, `eval`, or `inference` explicitly through `src/main.py`.
- Some presets are preparation-only contracts. Others expect preparation artifacts to already exist before `train`.
- Slurm submission uses the same preset via `uv run python src/main.py submit <stage> --preset ...`.
