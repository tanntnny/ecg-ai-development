# Models

The runtime resolves `model.name` to `src/models/<name>.py`. Each module exposes `build_model(cfg)` and returns the Lightning module used by the selected engine.

## `ecg_digitiser`

Source: `src/models/ecg_digitiser.py`

Purpose:
- Native Lightning 2D ECG image segmentation model.
- Uses a U-Net style backbone implemented in `src/models/ecg_digitiser_module.py`.

Input and output:
- input image: `(batch, 1, height, width)`
- output logits: `(batch, num_classes, height, width)`

Used by:
- segmentation train, eval, and inference presets
- extracted-v2 fine-tuning presets

## `ecg_digitiser_risk`

Source: `src/models/ecg_digitiser_risk.py`

Purpose:
- Multitask ECG image model for segmentation plus `age`, `sex`, and `cv_risk`.
- Reuses the segmentation U-Net and adds fused image and segmentation-probability features.

Input and output:
- input image: `(batch, 1, height, width)`
- outputs:
  `segmentation_logits`, `segmentation_probabilities`, `age`, `sex`, `cv_risk`

Used by:
- `ecg-digitiser-risk-train.yaml`
- `ecg-digitiser-risk-train-smoke.yaml`
- `ecg-digitiser-risk-infer.yaml`

## `hybrid_ecg_digitiser`

Source: `src/models/hybrid_ecg_digitiser.py`

Purpose:
- Temporal waveform refiner for provisional ECG lead sequences.
- Predicts both refined waveforms and per-lead confidence values.

Input and output:
- inputs:
  provisional waveform `(batch, num_leads, samples)`
  provisional visibility `(batch, num_leads, samples)`
- outputs:
  refined waveform `(batch, num_leads, samples)`
  confidence `(batch, num_leads)`

Used by:
- hybrid pretrain, finetune, and inference presets

## `hubert_ecg`

Source: `src/models/hubert_ecg.py`

Purpose:
- Downstream predictor on top of a pretrained HuBERT-ECG backbone.
- Intended for scalar targets such as `age`, `sex`, or `cv_risk`.

Input and output:
- input waveform: `(batch, leads, time)` or `(batch, time)`
- output prediction: `(batch,)`

Current state:
- model implementation exists
- no first-party YAML presets currently point at it

## `chronos_2`

Source: `src/models/chronos_2.py`

Purpose:
- Downstream predictor that uses Chronos-2 embeddings for scalar ECG targets.

Input and output:
- input waveform: `(batch, leads, time)` or `(batch, time)`
- output prediction: `(batch,)`

Current state:
- model implementation exists
- no first-party YAML presets currently point at it

## `mnist_cnn`

Source: `src/models/mnist_cnn.py`

Purpose:
- Simple two-convolution MNIST baseline kept as a template or sanity model.

Input and output:
- input image: `(batch, 1, 28, 28)`
- output logits: `(batch, num_classes)`

Current state:
- template or baseline model
- not part of the ECG preset family
