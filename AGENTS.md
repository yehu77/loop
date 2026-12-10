# Repository Guidelines

## Scope and Evidence

This is an independent, from-scratch single-farm conditional wind-power scenario
project. Do not import a user's previous projects, data splits, checkpoints, or
experimental conclusions. Public papers and baseline implementations may be used
as explicitly attributed references.

The v1 implementation exists in `model.py`, `diffusion.py`, and `train.py`.
It supports synthetic checks and identity-bound real-data runs. Single-farm
comparisons through the Berry Burn weather interaction study are archived at
`d0c14cd`; use `docs/experiments/README.md` for their reports. `README.md` describes the commands;
`docs/acceptance.md` records the original local RTX 2060 acceptance results.
Do not rewrite historical results or present another machine's measurements as
new local evidence. The GPU reports and checkpoints named there are local-only.

## Current Research Notes

The current user request is to organize the GitHub research notes. Multi-farm V2
remains a design proposal; MF00 has not started. Read `docs/research/README.md`
for current status, evidence, references, and open decisions. Proposed future
commands in the design document do not indicate that a run is queued.

## Model and Experimental Boundaries

A sample is one farm's entire future trajectory. The reference configuration is
24 hourly tokens, four NWP features, and four deterministic calendar features.
Do not silently add multi-farm spatial modeling, history inputs, new losses,
random recurrence depths, or truncated gradients.

`base` executes one Core once; `loop` reuses one Core; `untied` executes distinct
Cores. Every Core has an input-reinjection adapter and two AdaLN blocks.
Keep condition access and all non-Core components matched when comparing them.
Parameter count, total computation, and measured latency are different budgets.
Synthetic execution success is not evidence that recurrence improves forecasting.

## Files and Commands

- `model.py`: model configurations, components, weight sharing, initialization.
- `diffusion.py`: forward noising, DDIM sampling, clipping diagnostics.
- `train.py`: synthetic data, training-only scaler, updates, EMA, checkpoints, CLI.
- `check_wind_env.py`: standalone environment check; Python 3.8+.
- `data.py`, `prepare_data.py`, `configs/data_v1.json`: frozen real-data protocol,
  CSV alignment, source tracing, split manifests and training-only statistics.
- `train_real.py`, `evaluate.py`: reuse Trainer for BASE-2 and score by sample
  identity; see `docs/data_protocol.md` and `docs/real_data_acceptance.md`.
- `tests/`: standard-library unittest regression tests.
- `outputs/`: local generated artifacts; excluded from version control.

Model code targets Python 3.10+ and PyTorch 2.10. Use an existing validated
environment when available; do not reinstall it merely to run a review.

```bash
python -m unittest discover -s tests -v
python -m py_compile model.py diffusion.py train.py check_wind_env.py
python train.py --variant all --device cpu --updates 3 --scenarios 4 --sampling-steps 4
```

GPU checks, only where CUDA is actually available:

```bash
python train.py --variant all --device cuda
python train.py --variant loop --device cuda --amp
```

Report passed and skipped tests separately. CPU review cannot certify CUDA AMP,
GPU memory use, or RTX 2060 throughput. Optional Ruff settings are in
`pyproject.toml`; keep four-space indentation and existing file conventions.

## Checkpoint and Artifact Safety

Normal checkpoints save the optimizer, EMA, scaler, data position, and RNG state
at a completed update boundary. A snapshot marked `metadata.failure` may have
consumed microbatches without completing an optimizer update. It is diagnostic
only and `Trainer.load` rejects it, even if renamed. Fix the original error and
resume from an earlier normal checkpoint, or start a new run. Do not clear the
failure flag to disguise a partial update as exact continuation.

Real checkpoints additionally require the matching prepared-data fingerprint.
Do not substitute another dataset merely because its sample count is equal.
Keep raw/EMA validation sampling RNG separate from training and sample RAND
reference trajectories only from the training split. Do not score the test split
to choose a zone, hyperparameters, weights, or checkpoint.

Keep `.aws/`, `.codex/`, `.agents/`, credentials, datasets, checkpoints, and large
generated artifacts out of commits. Do not access or modify environment metadata
as part of model development.

## Changes and Pull Requests

Keep changes small and explain the failure or hypothesis each change addresses.
Add regression tests for bug fixes. Use a separate branch and a reviewable PR;
do not force-push, auto-merge, or rewrite the main branch as part of a review.
Include the reviewed base commit, changed behavior, validation commands, test
environment, and untested boundaries. Preserve the user's existing work.

