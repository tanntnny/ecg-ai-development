# Training And Evaluation

Training, evaluation, and cross-validation are driven by Hydra configs in `configs/`.

## Default Training Entry

```bash
python src/train.py
```

By default, `configs/train.yaml` composes:

- `data: ecg`
- `model: hubert_ecg`
- `trainer: gpu`
- `logger: tensorboard`

That means a clean checkout will try to use the ECG datamodule and GPU trainer unless you override them.

## Common Overrides

### Run on CPU

```bash
python src/train.py trainer=cpu
```

### Train By Experiment Preset

The repo includes experiment presets for:

- `age`
- `sex`
- `cv_risk`

Examples:

```bash
python src/train.py experiment=age
python src/train.py experiment=sex
python src/train.py experiment=cv_risk
```

These presets align both `data.target` and `model.target`, and they also change checkpoint and early-stopping metrics:

- `age`: monitor `val/r2`
- `sex`: monitor `val/auroc`
- `cv_risk`: monitor `val/r2`

### Switch Backbone

```bash
python src/train.py experiment=age model=chronos_2
python src/train.py experiment=sex model=hubert_ecg
```

Backbone notes:

- `hubert_ecg` loads `Edoardo-BS/hubert-ecg-small`
- `chronos_2` loads `amazon/chronos-2`

## ECG Data Config

The default ECG datamodule uses:

- `metadata_csv = data/ecg-old/preprocessed/data_config.csv`
- `preprocessed_dir = data/ecg-old/preprocessed`

If you want to train on the migrated dataset layout, override those paths:

```bash
python src/train.py \
  experiment=age \
  data.metadata_csv=data/ecg-alpha-v1/preprocessed/data_config.csv \
  data.preprocessed_dir=data/ecg-alpha-v1/preprocessed
```

## Evaluation

Use `src/eval.py` with an explicit checkpoint path:

```bash
python src/eval.py ckpt_path=/absolute/or/relative/path/to/model.ckpt
```

You can also override model and dataset locations the same way as training if the checkpoint was produced on a different dataset layout.

## External ECG Digitizer Eval

Use the preset-driven external digitizer eval when you want to run the upstream ECG-Digitiser model on extracted ECG images:

```bash
python src/eval.py ecg_digitiser --preset conf/presets/ecg-digitiser-nnunet.toml
```

This command does not clone repositories, install dependencies, or pull model weights. It validates that the local ECG-Digitiser checkout, model files, and runtime dependencies already exist, then stages inputs and runs inference.

## Cross-Validation

Use `src/cv.py` for ECG-only cross-validation:

```bash
python src/cv.py experiment=age
```

Current behavior:

- forces `data.split_mode=holdout_kfold`
- iterates over `cv.num_folds`
- writes one run directory per fold
- writes summary artifacts to the base output directory

Generated summary artifacts:

- `cv_summary.json`
- `cv_results.csv`

Important constraint: `src/cv.py` only supports `src.data.ecg_datamodule.ECGDataModule`.
