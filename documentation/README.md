# Reproducing CreditPFN

The [study design](../config/design.yaml) defines the reference and every declared deviation.
Use a clean checkout for each release. The released source and aggregate tables do not
include the original credit files, row-level predictions, trained checkpoints or licences.
Tests use synthetic fixtures. A fresh clone alone cannot reproduce the empirical results.

## Windows CPU comparator

Install Git, uv and CPython 3.13.11. Run the launcher from the checkout root.
Register the main checkout first. Its default work directory is
`~/Project Work/CreditPFN/`. For a custom location set `PROJECT_WORK_DIR` before
first use. Each `.project-root` identifies the checkout that owns that directory.

A linked worktree, a build checkout in the registered project or a second
clone with the same Git origin uses `checkouts/<id>/` within the main workspace.
The ID is the first 12 hex digits of SHA-256 of the normalized absolute path.
Run `paths` before `sync` and check ownership if the workstation wrapper disagrees.
Unset an inherited main workspace override in the secondary shell. Rebuild the
environment there from its lock. Keep interpreters, tests and model caches
separate. Only uv's package cache is shared.

The VS Code default targets the Windows checkout named `CreditPFN`. For another
checkout name, a custom work directory or a previously selected interpreter,
use **Python: Select Interpreter** and choose `Scripts/python.exe` inside the
`UV_PROJECT_ENVIRONMENT` printed by `paths`. Select the same notebook kernel.
Check the Python output channel after test discovery. A system interpreter without
the locked packages can fail during collection before any test has run.

```powershell
python -B -m src.workstation paths
python -B -m src.workstation sync
python -B -m src.workstation verify
python -B -m src.utils.dev tree
python -B -m src.utils.dev run python -m pytest -q maintenance/test_workstation.py tests/test_dev.py tests/test_environment_parity.py
```

This study uses a platform lock. [local-cpu.txt](../config/runtime/local-cpu.txt)
includes the CPU wheel, exact Git revisions, development and notebook dependencies.
[local-cpu.json](../config/runtime/local-cpu.json) binds the pins to the project dependencies
and the [Linux runtime lock](../config/runtime/env20261029f.pip-lock.txt).
The [Windows check](../src/workstation.py) uses the existing development
launcher for installation. It compares the shared requirements with the sealed
pip inventory, including the NVML client, both Git sources and their revisions.
Windows uses the CPU build of PyTorch 2.12.0. It omits Linux accelerator
wheels, Triton and a Conda placeholder, and adds the packages needed to run
the notebooks and tests on Windows. The accepted comparator has 183 packages.
Run the source from the checkout root. An editable install or a seeded copy
of pip adds unpinned packages and fails the exact inventory check.

`sync` creates a missing environment. Both `sync` and `verify` refuse to
repair an existing environment. Use `verify` for routine checks. If it reports
drift, preserve the current environment and test a fresh checkout with its own
registered work directory. Compare scientific versions and numerical results
before retiring the old environment. The maintenance tests above are independent
of the cluster pilot protocol. Run the study suite with
`python -B -m src.utils.dev run python -m pytest -q`.

For intentional dependency updates, review the project requirements and both
platform inventories before resealing with
`python -B -m src.utils.dev lock --python 3.13.11`. Inspect the diff, repeat
the clean installation and check affected reports. A new dependency solve
could change the historical comparator. GPU acceptance requires the separate
Linux runtime and its cluster checks.

## Evidence and reports

Preserve approved inputs under `data/raw/` and `data/processed/` and weights under
`checkpoints/`. A training release needs its original input inventory, checkpoint hashes,
source and runtime, validated pilot receipts and any resume state. The entry points
[prepare data](../scripts/data_pipeline.py), [train](../scripts/train_pipeline.py)
and [evaluate](../scripts/eval_pipeline.py) use the [path resolver](../src/utils/paths.py).
A submission receipt alone cannot establish completion. Keep the two storage tiers and
each release distinct during collection. Reconcile collisions by digest and lineage.

## Running notebooks

Verify and select the [snapshot](UTILITIES.md) first. Run `run_all()` from
`src.utils.run_notebooks` in the project environment for automatic scheduling.
The current reports read independent inputs, including the public-table variants.
They share a snapshot digest. Each fresh kernel executes its cells sequentially,
saves its own notebook and owns a distinct set of figures. The parent writes the
two shared reports in stable order after the workers finish.

The default takes the minimum of the notebook count, usable CPUs divided by
threads per kernel, and the number of 2 GiB slots in 75% of available RAM, with
a minimum of one. This is a startup estimate. It cannot reserve memory or detect
all site quotas. Each kernel defaults to one numerical thread. Use
`run_all(max_workers=2)` or `--workers 2` to lower the ceiling on a shared machine.
With a single-kernel policy, use one invocation per notebook. For example,

```powershell
python -B -m src.utils.dev run --extra dev python -m src.utils.run_notebooks --only rq1/02_results --workers 1
```

For a serial rebuild, run general, Experiment 0, RQ1 through RQ3 and then the public-table appendix. Use the
exact notebook path without its extension. Refresh the summaries after the last notebook
with `python -B -m src.utils.dev run --extra dev python -m src.utils.run_notebooks --summaries-only`.
The [results](../output/All_Results.md) preserve the final printed tables. The
[captions](../output/CAPTIONS.md) link to local PDFs generated by the notebooks.
A missing experiment has no estimated effect. Treat historical checks as evidence for
their recorded release only.

## Reading the evidence

Start with [RQ1 outcomes](../notebooks/rq1/02_results.ipynb). The filled circles compare
each credit-adapted model to its starting checkpoint. The squares replace that baseline
with training on a matched non-credit corpus. Open circles measure how the same
credit-adapted checkpoint performs on unrelated tasks. Each panel keeps its own score
and range. A tick of 1 represents an improvement of 0.001 in that score. The central
figure separates estimation from testing. The intervals are pointwise. Only the
16 registered comparisons against the original checkpoint enter the Holm correction.

Check the precision comparison before attributing an effect to a model. Each line
pairs one portfolio under two training policies. The separate seed charts use a
common axis for all four checkpoints within each task. Their lines span three seeds.
Only one seed was used for the non-credit control, so the stability of the difference
between corpora remains open. In the target fitting figure, the last row asks what
starting from credit CPT adds after fitting to the same target. The
[training curves](../notebooks/rq1/01_training.ipynb) track progress on fixed splits.
Use the five-fold outcomes to assess final performance.

[Context curves](../notebooks/rq2/01_context_curves.ipynb) keep the same portfolios
as labelled context grows. Their bands describe variation between portfolios.
The separate endpoint table uses each fold’s largest available pool up to the model
cap. A missing arm prevents a paired mean for that model and task.
The [source matrices](../notebooks/rq2/02_when_and_why.ipynb) show a different quantity,
the change on a fixed monitoring split after training on one source. The public
appendix reports the six directed LGD pairs in a table. It reuses the fitted models
and excludes restricted evaluation tables. It adds no independent observations.
RQ3 needs measured treatment arms alongside their controls before it can establish
how the training recipe changes transfer.

Maintain results notebooks and regenerate their appendix versions with
`python -B -m src.utils.dev run python -m src.utils.appendix_notebooks` before execution.
Captions and figure titles live beside the [figure links](../output/CAPTIONS.md).
PDFs use the 122 mm or 58 mm publication width and omit the notebook heading.
