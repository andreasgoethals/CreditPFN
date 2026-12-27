# CreditPFN

A descriptive study of **domain adaptation by continued pretraining (CPT)** of tabular foundation
models, with credit risk as the domain. PD is binary default classification; LGD is
loss-given-default regression. Four base models: TabPFN v2, v2.6 and v3, and TabICLv2. The study
asks whether CPT on real credit datasets improves predictions on credit tables held out of CPT, when
and why it does, what is forgotten on non-credit tables, and how the adaptation recipe changes
the outcome.

## Design

The study grid is [`config/design.yaml`](config/design.yaml): one reference recipe plus declared
deviations, materialized into `config/experiments/E<NN>_<slug>/` (and the Experiment 0 pilots in
`config/experiments/E00_pilots/`) by `src/utils/design.py`. Tests fail on any undeclared
difference or stale generated config.

| Research question | Experiments |
|---|---|
| RQ1 Does domain CPT pay off? Effect on unseen credit tables against seed noise, numerical precision, a matched non-credit corpus and target fine-tuning | E1 reference · E2 seeds · E3 training precision · E4 matched non-credit domain control · E5 CPT vs per-table fine-tuning |
| RQ2 When and why? Does in-context learning already supply the domain signal, and which sources transfer to which targets | E6 labelled-context curves · E7 single-source transfer matrix · per-table analysis |
| RQ3 What changes it? Update size, anchoring and trainable scope against forgetting; exposure, table size and episode size | E8 learning rate × L2-SP · E9 frozen / DiagScale / LoRA · E10 exposure (full pass, 10,000 updates) · E11 small vs large tables · E12 episode size |

The grid contains 800 standard CPT runs and 100 single-source runs. E1 supplies the shared control for E2–E4 and E8–E12. Four source-held-out partitions separate the credit tables used for domain training from the target tables. E5 can additionally fit on labelled rows from the target while keeping that fold's test rows separate. E7 measures transfer on one fixed split per target.

The primary comparison pairs E1 with the original checkpoint on five outer folds per credit table, separately for each model. It measures PD discrimination and probability error (AUC and Brier score), and LGD point and distributional accuracy (R² and CRPS), with a Holm adjustment across 16 tests. Retention is measured on 19 binary and 12 regression TabArena tables. A secondary leaderboard compares the foundation models with CatBoost, XGBoost and logistic or linear regression.

## Credit data

The public-table appendix evaluates the original campaign checkpoints on all 17 PD tables and 3 of the 8 LGD tables. These checkpoints can include restricted LGD tables in their CPT training corpus. The original pretraining data of the released TabPFN v2.6 checkpoints are undocumented. PD 0009 is the
Bank Loan Status Dataset (`credit_train.csv`) and PD 0011 is Loan Default Prediction - Imperial
College London (`train_v2.csv`). [Bank Loan Status Dataset](https://www.kaggle.com/datasets/zaurbegiev/my-dataset)
· [Imperial College London competition](https://www.kaggle.com/competitions/loan-default-prediction)

PD table 0004 retains its early LendingClub loans. Table 0006 uses terminal lender outcomes for 506,724 uniquely matched 2012–2015 challenge loans, including 415,941 fully paid and 90,783 charged off. To rebuild its input key from the four original lender archives, run `python -m src.data.lendingclub_outcomes --help` for the required inputs. CPU preflight verifies the processed cohort by checksum. The source split holds both LendingClub tables together, including in E7. [2007–2011](https://resources.lendingclub.com/LoanStats3a.csv.zip) · [2012–2013](https://resources.lendingclub.com/LoanStats3b.csv.zip) · [2014](https://resources.lendingclub.com/LoanStats3c.csv.zip) · [2015](https://resources.lendingclub.com/LoanStats3d.csv.zip)

## Training and validation

Reference CPT for TabPFN v2 PD uses strict FP32 with a memory-bounded backward pass. Experiment 0
compares it with native FP32 on a shared smaller episode and checks full training-size episodes
for finite losses and gradients. The other reference model–task pairs use FP16 autocast with
loss scaling. TabICLv2 computes its column embeddings in FP32.
TabPFN LGD trains with a 5-bucket window NLL (robust to the v2.6 regressor's comb-shaped density);
LoRA and DiagScale use L2-SP on their effective weight change.

## Compute and storage

Training and evaluation run on VSC Mindwell B200 GPUs in a sealed container.
The checkout, receipts and logs live on DATA. PROJECT holds datasets, checkpoints
and detailed results. Each campaign submission queues a CPU collector for the
experiment once its arrays close. It preserves failed attempts alongside completed
results in [verified snapshots](documentation/UTILITIES.md). The collector leaves
the selected notebook version unchanged.

Slurm workers give each job a private cache on node-local scratch, with the
cluster's native scratch as fallback. The selected interpreter checks that these
paths survived activation and are writable before loading GPU libraries. The
sealed launcher also checks that Conda selected the image's Python environment
even when a host environment shares its name. Successful jobs remove their
own disposable cache. Restart files and evaluation results stay
on persistent storage.

The paused study can be inspected from a snapshot alone. A new campaign starts
with empty live experiment folders under `output/`, a validated runtime and its
own Experiment 0 evidence. It never imports historical submissions as finished
tasks. Existing weights remain separate from each release's new checkpoints.

Before E1, the Experiment 0 controller resolves the full grid, checks each reference benchmark
against the current weights and input data, and times a full target fine-tuning fold per model
and task. Its versioned receipts bind the campaign release to the validated source, runtime and
input snapshot. Each new full validation preserves earlier pilot outputs.
The E5 recovery pilot interrupts and resumes a fine-tuning candidate from its latest completed epoch.
The [saved analyses](output/All_Results.md) cover the November pilot series, RQ1 and RQ2.
RQ3 has a prespecified design. Its incomplete runs cannot establish the effect of those choices.

## Local tests and notebooks

Follow the [reproduction guide](documentation/README.md) for the Windows CPU environment.
From the checkout root in PowerShell, check the pinned dependencies and run the tests.

```powershell
python -B -m src.workstation paths
python -B -m src.workstation sync
python -B -m src.utils.dev run python -m pytest -q
```

After [verifying and selecting the results](documentation/UTILITIES.md), run the whole
collection from the project environment with one call. Each notebook has its own kernel.
The runner limits concurrency by available CPU and memory and starts the longest reports
first. It publishes the results in notebook order.

```python
from src.utils.run_notebooks import run_all

results = run_all()
```

The equivalent command returns a nonzero exit status if any notebook fails.

```powershell
python -B -m src.utils.dev run python -m src.utils.run_notebooks
```

For machines with a separate concurrency policy, see the
[resource controls](documentation/README.md#running-notebooks).

The Windows environment at `%USERPROFILE%\Project Work\CreditPFN\.venv` uses CPython
3.13.11 and a CPU build of PyTorch. The [parity tests](tests/test_environment_parity.py)
compare shared scientific pins with the sealed GPU environment. Notebooks live in
`notebooks/{rq1,rq2,rq3,experiment0,general,appendix}`, contain no functions or classes, call
`src/` only and end with a complete text summary. The appendix notebooks are generated from the
results notebooks (`python -m src.utils.appendix_notebooks`). Figures are
drawn for Springer LNCS (122 mm wide, vector PDF, no figure-level title) in
`output/figures/<group>/`. The [captions](output/CAPTIONS.md) link to these local PDFs.

| Question | Where to start | What to compare |
|---|---|---|
| RQ1. Does credit adaptation pay off? | [Held-out results](notebooks/rq1/02_results.ipynb) · [Training](notebooks/rq1/01_training.ipynb) | Paired five-fold gains, seed variation, non-credit retention and the matched training control (E1–E5). |
| RQ2. When does it help? | [Context curves](notebooks/rq2/01_context_curves.ipynb) · [Table and source effects](notebooks/rq2/02_when_and_why.ipynb) | Gain as labelled context grows (E6) and single-source transfer on a fixed monitor split (E7). |
| RQ3. Which training choices matter? | [Weight updates](notebooks/rq3/02_weight_change_results.ipynb) · [Training data](notebooks/rq3/04_training_data_results.ipynb) | Transfer and retention across update sizes and trainable scopes (E8–E9), then exposure, table size and episode size (E10–E12). |

[Experiment 0](notebooks/experiment0/01_campaign2_checks.ipynb) reports validation outcomes and numerical exceptions. The [public-table appendix](notebooks/appendix) repeats the endpoint analyses on publicly available evaluation tables.

## Repository layout

Reusable code lives in `src/`; entry points are `scripts/{data,train,eval}_pipeline.py` and
`scripts/probe_row_cap.py`, submitted through `scripts/slurm/`. `tfm-library/` (literature) and
`vsc-library/` (VSC infrastructure) are pinned read-only submodules. Datasets, checkpoints and
credentials stay outside Git. See [documentation](documentation/README.md) for setup,
storage, reproducibility and the limits of the public evidence.

## Based on the repository template

Based on [andreasgoethals/0.-Template](https://github.com/andreasgoethals/0.-Template), which
describes the starting layout and utilities. CreditPFN keeps the Windows platform lock,
separate GPU runtime and shared figure tree for the LNCS paper.
