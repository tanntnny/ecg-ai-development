from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, TypeVar

import typer

from data import resolve_data_module
from engines import resolve_engine
from pipeline.ecg_digitiser_support import normalize_path
from slurm import SlurmError, SlurmOverrides, format_sbatch_command, submit_sbatch
from utils.configs import ConfigError, PresetConfig, load_config, write_resolved_config
from utils.logging import print_kv, show_logs
from utils.paths import ensure_run_dirs
from utils.rich import console
from utils.run_info import write_run_info

app = typer.Typer(
    name="main.py",
    help="Stage-based AI/ML research experiment CLI. Run as `python src/main.py <command>`.",
    no_args_is_help=True,
    pretty_exceptions_show_locals=False,
    rich_markup_mode="rich",
)

F = TypeVar("F", bound=Callable[..., object])


def command(name: str) -> Callable[[F], F]:
    def decorator(fn: F) -> F:
        app.command(name=name)(fn)
        return fn

    return decorator


PresetOption = Annotated[
    Path,
    typer.Option(
        "--preset",
        exists=True,
        file_okay=True,
        dir_okay=False,
        readable=True,
        help="Path to a full experiment YAML preset.",
    ),
]

SubmitStageArgument = Annotated[
    str,
    typer.Argument(help="Stage to submit: download, prepare, train, eval, or inference."),
]


def load_runtime_config(preset: Path) -> PresetConfig:
    try:
        cfg = load_config(preset)
        ensure_run_dirs(cfg)
        write_resolved_config(cfg)
        write_run_info(cfg, argv=["python", "src/main.py", *sys.argv[1:]])
        return cfg
    except ConfigError as exc:
        print_kv("workflow.config_error", {"error": str(exc), "preset": preset}, style="red")
        raise typer.Exit(1) from exc


def _skip_disabled(stage_name: str, enabled: bool) -> bool:
    if enabled:
        return False
    print_kv("stage.skip", {"stage": stage_name, "reason": "disabled_by_preset"}, style="yellow")
    return True


def run_download(cfg: PresetConfig) -> None:
    if _skip_disabled("download", cfg.download.enabled):
        return
    data_module = resolve_data_module(cfg.data.name)
    data_module.download_data(cfg)
    print_kv("stage.complete", {"stage": "download", "preset": cfg.id}, style="green")


def run_prepare(cfg: PresetConfig) -> None:
    if _skip_disabled("prepare", cfg.prepare.enabled):
        return
    data_module = resolve_data_module(cfg.data.name)
    data_module.prepare_data(cfg)
    print_kv("stage.complete", {"stage": "prepare", "preset": cfg.id}, style="green")


def _require_prepare_outputs_for_train(cfg: PresetConfig) -> None:
    data_module = resolve_data_module(cfg.data.name)
    if not hasattr(data_module, "artifacts_ready"):
        return
    if data_module.artifacts_ready(cfg):
        return
    preset_path = cfg.runtime.preset_path or "<preset>"
    raise FileNotFoundError(
        f"Prepared data artifacts are missing for {cfg.id}. "
        f"Train does not run prepare automatically. "
        f"Run `python src/main.py prepare --preset {preset_path}` first."
    )


def run_train(cfg: PresetConfig) -> None:
    if _skip_disabled("train", cfg.train.enabled):
        return
    _require_prepare_outputs_for_train(cfg)
    engine = resolve_engine(cfg.engine)
    engine.train(cfg)


def run_eval(cfg: PresetConfig) -> None:
    if _skip_disabled("eval", cfg.eval.enabled):
        return
    engine = resolve_engine(cfg.engine)
    engine.evaluate(cfg)


def _path_has_files(path: Path | None) -> bool:
    if path is None or not path.exists() or not path.is_dir():
        return False
    return any(path.iterdir())


def _section_value(section: object, key: str) -> object | None:
    if isinstance(section, dict):
        return section.get(key)
    getter = getattr(section, "get", None)
    if callable(getter):
        value = getter(key)
        if value is not None:
            return value
    return getattr(section, key, None)


def _ensure_prepare_outputs_for_inference(cfg: PresetConfig) -> None:
    prepare_output_dir = normalize_path(
        _section_value(cfg.prepare.params, "run_input_dir"),
        Path(cfg.runtime.project_root),
    )
    inference_input_dir = normalize_path(
        _section_value(cfg.inference.params, "input_image_dir"),
        Path(cfg.runtime.project_root),
    )
    if inference_input_dir is None or _path_has_files(inference_input_dir):
        return
    if not cfg.prepare.enabled:
        raise FileNotFoundError(
            f"Inference input directory is missing or empty for {cfg.id}: {inference_input_dir}. "
            "Enable prepare or create the inference inputs before running inference."
        )
    if prepare_output_dir is not None and prepare_output_dir != inference_input_dir:
        raise FileNotFoundError(
            f"Inference input directory is missing or empty for {cfg.id}: {inference_input_dir}. "
            f"Prepare is enabled but writes to a different directory: {prepare_output_dir}."
        )
    print_kv(
        "workflow.auto_prepare",
        {"preset": cfg.id, "stage": "inference", "reason": "missing_input_dir"},
        style="yellow",
    )
    run_prepare(cfg)


def run_inference(cfg: PresetConfig) -> None:
    if _skip_disabled("inference", cfg.inference.enabled):
        return
    _ensure_prepare_outputs_for_inference(cfg)
    engine = resolve_engine(cfg.engine)
    engine.inference(cfg)


@command("download")
def download(preset: PresetOption) -> None:
    """Download real external data for a preset."""
    run_download(load_runtime_config(preset))


@command("prepare")
def prepare(preset: PresetOption) -> None:
    """Prepare downloaded data into model-ready form."""
    run_prepare(load_runtime_config(preset))


@command("train")
def train(preset: PresetOption) -> None:
    """Train the model selected by a preset."""
    run_train(load_runtime_config(preset))


@command("eval")
def eval_cmd(preset: PresetOption) -> None:
    """Evaluate a checkpoint selected by a preset."""
    run_eval(load_runtime_config(preset))


@command("inference")
def inference(preset: PresetOption) -> None:
    """Write predictions for a checkpoint selected by a preset."""
    run_inference(load_runtime_config(preset))


@command("submit")
def submit(
    stage: SubmitStageArgument,
    preset: PresetOption,
    account: Annotated[str | None, typer.Option("--account", help="Override Slurm account.")] = None,
    partition: Annotated[str | None, typer.Option("--partition", help="Override Slurm partition.")] = None,
    qos: Annotated[str | None, typer.Option("--qos", help="Override Slurm QoS.")] = None,
    time: Annotated[str | None, typer.Option("--time", help="Override Slurm time limit.")] = None,
    nodes: Annotated[int | None, typer.Option("--nodes", help="Override Slurm node count.")] = None,
    ntasks_per_node: Annotated[
        int | None, typer.Option("--ntasks-per-node", help="Override Slurm tasks per node.")
    ] = None,
    gpus_per_node: Annotated[
        int | None, typer.Option("--gpus-per-node", help="Override Slurm GPUs per node.")
    ] = None,
    cpus_per_task: Annotated[
        int | None, typer.Option("--cpus-per-task", help="Override Slurm CPUs per task.")
    ] = None,
    mem: Annotated[str | None, typer.Option("--mem", help="Override Slurm memory request.")] = None,
    constraint: Annotated[
        str | None, typer.Option("--constraint", help="Override Slurm node constraint.")
    ] = None,
    dependency: Annotated[
        str | None,
        typer.Option(
            "--dependency",
            help="Raw sbatch dependency string, e.g. afterok:12345 or afterok:12345:12346.",
        ),
    ] = None,
    job_name: Annotated[str | None, typer.Option("--job-name", help="Override Slurm job name.")] = None,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Print the sbatch command without submitting.")
    ] = False,
) -> None:
    """Submit an existing lifecycle stage to Slurm with preset-derived scheduler settings."""
    try:
        cfg = load_config(preset)
        result = submit_sbatch(
            cfg=cfg,
            stage=stage,
            preset_path=preset,
            overrides=SlurmOverrides(
                account=account,
                partition=partition,
                qos=qos,
                time=time,
                nodes=nodes,
                ntasks_per_node=ntasks_per_node,
                gpus_per_node=gpus_per_node,
                cpus_per_task=cpus_per_task,
                mem=mem,
                constraint=constraint,
                dependency=dependency,
                job_name=job_name,
            ),
            dry_run=dry_run,
        )
    except (ConfigError, SlurmError) as exc:
        print_kv("submit.error", {"stage": stage, "error": str(exc)}, style="red")
        raise typer.Exit(1) from exc

    console.print(format_sbatch_command(result.command), soft_wrap=True)
    if result.job_id:
        print_kv("submit.complete", {"stage": stage, "job_id": result.job_id}, style="green")


@command("log")
def log(
    watch: Annotated[bool, typer.Option("--watch", help="Refresh continuously.")] = False,
    extension: Annotated[
        str, typer.Option("--extension", help="Comma-separated log extensions.")
    ] = "out,err",
    name_include: Annotated[
        str | None, typer.Option("--name-include", help="Only include filenames containing this text.")
    ] = None,
    name_exclude: Annotated[
        str | None, typer.Option("--name-exclude", help="Exclude filenames containing this text.")
    ] = None,
    log_dir: Annotated[Path, typer.Option("--log-dir", help="Directory containing log files.")] = Path(
        "logs"
    ),
    tail: Annotated[int, typer.Option("--tail", min=1, help="Lines to show per file.")] = 100,
) -> None:
    """View local or Slurm-style logs."""
    show_logs(
        log_dir=log_dir,
        extensions=extension,
        name_include=name_include,
        name_exclude=name_exclude,
        tail=tail,
        watch=watch,
    )


if __name__ == "__main__":
    app()
