from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml
from hydra_zen import store


class ConfigError(ValueError):
    pass


_HYDRA_ZEN_CONFIGS_REGISTERED = False


@dataclass
class RuntimeConfig:
    seed: int = 42
    project_root: str = "."
    data_root: str = "data"
    output_root: str = "outputs"
    output_dir: str | None = None
    preset_path: str | None = None
    log_level: str = "INFO"
    deterministic: bool = True


@dataclass
class HardwareConfig:
    accelerator: str = "auto"
    devices: Any = "auto"
    precision: Any = "32-true"


@dataclass
class DataConfig:
    name: str
    params: dict[str, Any] = field(default_factory=dict)
    root: str | None = None
    raw_dir: str | None = None
    cleaned_dir: str | None = None
    preprocessed_dir: str | None = None
    features_dir: str | None = None
    splits_dir: str | None = None
    external_dir: str | None = None
    batch_size: int = 64
    num_workers: int = 0
    val_split: float = 0.1
    max_train_samples: int | None = None
    max_val_samples: int | None = None
    max_test_samples: int | None = None
    max_predict_samples: int | None = None


@dataclass
class ModelConfig:
    name: str
    params: dict[str, Any] = field(default_factory=dict)
    num_classes: int = 10
    learning_rate: float = 1e-3
    hidden_channels: list[int] = field(default_factory=lambda: [16, 32])
    dropout: float = 0.1


@dataclass
class StageConfig:
    enabled: bool = True
    name: str | None = None
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class DownloadConfig(StageConfig):
    source: str | None = None


@dataclass
class PrepareConfig(StageConfig):
    pass


@dataclass
class StrategyConfig:
    name: str = "auto"
    stage: int = 2
    offload_optimizer: bool = False
    offload_parameters: bool = False
    cpu_checkpointing: bool = False


@dataclass
class TrainerConfig:
    max_epochs: int = 1
    accelerator: str = "auto"
    devices: Any = "auto"
    precision: Any = "32-true"
    strategy: StrategyConfig = field(default_factory=StrategyConfig)
    log_every_n_steps: int = 10
    monitor: str = "val/loss"
    monitor_mode: str = "min"
    early_stopping_patience: int | None = None
    early_stopping_min_delta: float = 0.0
    enable_checkpointing: bool = True
    fast_dev_run: bool = False


@dataclass
class TrainConfig(StageConfig):
    trainer: TrainerConfig = field(default_factory=TrainerConfig)


@dataclass
class EvalConfig(StageConfig):
    checkpoint: str = "best"
    metrics: list[str] = field(default_factory=lambda: ["accuracy"])


@dataclass
class InferenceConfig(StageConfig):
    checkpoint: str = "best"


@dataclass
class SlurmConfig:
    enabled: bool = True
    account: str | None = None
    partition: str | None = None
    qos: str | None = None
    time: str = "01:00:00"
    nodes: int = 1
    ntasks_per_node: int = 1
    gpus_per_node: int | None = None
    cpus_per_task: int = 4
    mem: str | None = None
    constraint: str | None = None
    output: str = "logs/%x-%j.out"
    error: str = "logs/%x-%j.err"
    use_srun: bool = False
    stages: dict[str, dict[str, Any]] = field(default_factory=dict)


@dataclass
class PresetConfig:
    id: str
    engine: str
    data: DataConfig
    model: ModelConfig
    download: DownloadConfig
    prepare: PrepareConfig
    train: TrainConfig
    eval: EvalConfig
    inference: InferenceConfig
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    hardware: HardwareConfig = field(default_factory=HardwareConfig)
    slurm: SlurmConfig = field(default_factory=SlurmConfig)
    description: str | None = None


def load_config(preset_path: str | Path, global_path: str | Path | None = None) -> PresetConfig:
    preset_path = Path(preset_path).expanduser().resolve()
    if not preset_path.exists():
        raise ConfigError(f"Preset not found: {preset_path}")

    global_path = _resolve_global_path(preset_path, global_path)
    global_data = _read_yaml(global_path)
    preset_data = _read_yaml(preset_path)
    _validate_required_sections(preset_data, preset_path)

    merged = _deep_merge(global_data, preset_data)
    _apply_hardware_defaults(merged)
    cfg = _parse_preset(merged)
    _validate_preset_id_matches_filename(cfg, preset_path)
    cfg.runtime.preset_path = str(preset_path)
    _derive_paths(cfg, global_path)
    register_hydra_zen_configs()
    return cfg


def write_resolved_config(cfg: PresetConfig) -> Path:
    output_dir = Path(cfg.runtime.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "resolved.yaml"
    path.write_text(yaml.safe_dump(asdict(cfg), sort_keys=False), encoding="utf-8")
    return path


def register_hydra_zen_configs() -> None:
    global _HYDRA_ZEN_CONFIGS_REGISTERED
    if _HYDRA_ZEN_CONFIGS_REGISTERED:
        return
    config_store = store(group="schema")
    config_store(RuntimeConfig)
    config_store(HardwareConfig)
    config_store(DataConfig)
    config_store(ModelConfig)
    config_store(SlurmConfig)
    config_store(PresetConfig)
    _HYDRA_ZEN_CONFIGS_REGISTERED = True


def _resolve_global_path(preset_path: Path, global_path: str | Path | None) -> Path:
    if global_path is not None:
        path = Path(global_path).expanduser().resolve()
    else:
        cwd_candidate = Path("conf/global.yaml").resolve()
        preset_candidate = preset_path.parent.parent / "global.yaml"
        path = cwd_candidate if cwd_candidate.exists() else preset_candidate
    if not path.exists():
        raise ConfigError(f"Global config not found: {path}")
    return path


def _read_yaml(path: Path) -> dict[str, Any]:
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise ConfigError(f"Invalid YAML in {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"YAML file must contain a mapping: {path}")
    return data


def _validate_required_sections(data: dict[str, Any], preset_path: Path) -> None:
    required = ["id", "engine", "data", "model", "download", "prepare", "train", "eval", "inference"]
    missing = [key for key in required if key not in data]
    if missing:
        raise ConfigError(f"{preset_path} is missing required sections: {', '.join(missing)}")
    if "task" in data:
        raise ConfigError("Do not use `task:` in presets. Select components with data.name and model.name.")


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def _apply_hardware_defaults(data: dict[str, Any]) -> None:
    hardware = data.get("hardware", {})
    trainer = data.setdefault("train", {}).setdefault("trainer", {})
    for key in ("accelerator", "devices", "precision"):
        if key not in trainer and key in hardware:
            trainer[key] = hardware[key]


def _parse_preset(data: dict[str, Any]) -> PresetConfig:
    try:
        strategy = StrategyConfig(**data.get("train", {}).get("trainer", {}).get("strategy", {}))
        trainer_data = dict(data.get("train", {}).get("trainer", {}))
        trainer_data["strategy"] = strategy
        return PresetConfig(
            id=data["id"],
            description=data.get("description"),
            engine=data["engine"],
            runtime=_dataclass_from_mapping(RuntimeConfig, data.get("runtime", {})),
            hardware=_dataclass_from_mapping(HardwareConfig, data.get("hardware", {})),
            slurm=_dataclass_from_mapping(SlurmConfig, data.get("slurm", {})),
            data=_dataclass_from_mapping(DataConfig, data["data"], extra_field="params"),
            model=_dataclass_from_mapping(ModelConfig, data["model"], extra_field="params"),
            download=_dataclass_from_mapping(DownloadConfig, data["download"], extra_field="params"),
            prepare=_dataclass_from_mapping(PrepareConfig, data["prepare"], extra_field="params"),
            train=TrainConfig(
                enabled=data.get("train", {}).get("enabled", True),
                name=data.get("train", {}).get("name"),
                params=data.get("train", {}).get("params", {}),
                trainer=TrainerConfig(**trainer_data),
            ),
            eval=_dataclass_from_mapping(EvalConfig, data["eval"], extra_field="params"),
            inference=_dataclass_from_mapping(InferenceConfig, data["inference"], extra_field="params"),
        )
    except TypeError as exc:
        raise ConfigError(f"Config schema mismatch: {exc}") from exc


def _dataclass_from_mapping(cls, data: dict[str, Any], extra_field: str | None = None):
    field_names = set(cls.__dataclass_fields__)
    kwargs = {key: value for key, value in data.items() if key in field_names}
    if extra_field is not None:
        extras = dict(kwargs.get(extra_field, {}))
        for key, value in data.items():
            if key not in field_names:
                extras[key] = value
        kwargs[extra_field] = extras
    return cls(**kwargs)


def _validate_preset_id_matches_filename(cfg: PresetConfig, preset_path: Path) -> None:
    expected_id = preset_path.stem
    if cfg.id != expected_id:
        raise ConfigError(f"Preset id `{cfg.id}` must match filename stem `{expected_id}`.")


def _derive_paths(cfg: PresetConfig, global_path: Path) -> None:
    project_root = Path(cfg.runtime.project_root)
    if str(project_root) == ".":
        project_root = global_path.parent.parent
    project_root = project_root.expanduser().resolve()
    cfg.runtime.project_root = str(project_root)

    output_root = _resolve_under_project(project_root, cfg.runtime.output_root)
    cfg.runtime.output_dir = str(output_root / cfg.id)

    data_root = _resolve_under_project(project_root, cfg.runtime.data_root)
    dataset_root = Path(cfg.data.root).expanduser() if cfg.data.root else data_root / cfg.data.name
    if not dataset_root.is_absolute():
        dataset_root = project_root / dataset_root
    cfg.data.root = str(dataset_root.resolve())

    for field_name in ("raw", "cleaned", "preprocessed", "features", "splits", "external"):
        attr = f"{field_name}_dir"
        current = getattr(cfg.data, attr)
        if current is None:
            setattr(cfg.data, attr, str((dataset_root / field_name).resolve()))
        else:
            path = Path(current).expanduser()
            if not path.is_absolute():
                path = project_root / path
            setattr(cfg.data, attr, str(path.resolve()))


def _resolve_under_project(project_root: Path, value: str) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = project_root / path
    return path.resolve()
