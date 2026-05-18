# Testing

The tests cover both the Hydra training stack and the migrated ECG pipeline.

## Main Test Groups

- `tests/test_configs.py`: verifies train, eval, and CV configs instantiate correctly
- `tests/test_train.py`: fast-dev-run, resume, distributed, and GPU-oriented training paths
- `tests/test_eval.py`: checkpoint evaluation flow
- `tests/test_cv.py`: cross-validation behavior
- `tests/pipeline/test_pipeline.py`: preset loading, manifest building, preprocessing, and extraction edge cases

## Recommended Commands

Run the fast configuration checks first:

```bash
pytest tests/test_configs.py -q
```

Run the pipeline tests:

```bash
pytest tests/pipeline/test_pipeline.py -q
```

Run the default non-slow suite:

```bash
make test
```

Run the full suite:

```bash
make test-full
```

## Notes

- `make test` maps to `pytest -k "not slow"`
- `make test-full` maps to `pytest`
- Some tests require optional runtime capabilities such as a GPU or OpenCV-backed extraction dependencies
- The pipeline tests use temporary directories and synthetic sample data, so they are a good first signal after changing preprocessing code

## Useful Maintenance Commands

```bash
make format
make clean
make clean-logs
```

`make format` runs the configured `pre-commit` hooks across the repo.
