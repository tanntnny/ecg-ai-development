# Template Contract

The supported interface is:

```bash
uv run python src/main.py <stage> --preset conf/presets/<id>.yaml
```

Supported stages are `download`, `prepare`, `train`, `eval`, `inference`, `submit`, and `log`.

Presets are full YAML experiment contracts. They must include `download`, `prepare`, `train`, `eval`, and `inference` even when a stage is disabled. Do not add a top-level `task:` field; component selection comes from `data.name`, `model.name`, and `engine`.

Reusable code belongs in:

```text
src/main.py
src/data/
src/models/
src/engines/
src/utils/
```

`scripts/slurm/run.sh` is the reusable Slurm runner. Do not add per-experiment batch scripts.
