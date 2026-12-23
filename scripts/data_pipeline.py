"""End-to-end orchestrator for the two data-pipeline stages.

Calls, in order:

    1. register              → output/general/manifests/manifest_{pd,lgd}.csv
    2. sanitize              → data/processed/{pd,lgd}/<id>.sanitized.csv

Both stage modules are each callable on their own (``python -m
src.data.<name>``); this script is the convenience wrapper that
chains them and writes a single summary line per run to ``logs/``.

There is **no chunking stage**. The training pipeline reads sanitized
CSVs directly and applies the per-epoch random subsample itself; the
eval pipeline reads them too and applies K-fold CV.

Public entry point
------------------
:func:`run` — the orchestration function. Parameters:

``fresh: bool`` (default ``False``)
    ``True`` → wipe ``data/processed`` and the two manifest CSVs
    *before* anything runs. Use when you want the corpus rebuilt
    from scratch.
    ``False`` → leave existing artefacts in place. Register and
    sanitize refresh their outputs.
``datasets: list[str] | None``
    ``None`` or empty list → process every dataset_id registered in
    :data:`src.data.preprocessing.DATASET_METADATA`. Otherwise: only
    the supplied dataset_ids (e.g. ``["0001.gmsc", "0002.taiwan_creditcard"]``).
``log_path: Path | str | None``
    ``None`` (default, CLI usage) → a fresh ``logs/<timestamp>.log``
    is created and the run summary is appended to it.
    Supplied path → no new file is created; the summary line is
    appended to the path you provided. Use this when calling ``run``
    from another orchestrator that already owns its own log file.
``cfg``
    Optional pre-loaded OmegaConf config. Defaults to loading
    ``config/data.yaml``.

CLI usage::

    python scripts/data_pipeline.py                    # incremental, all datasets
    python scripts/data_pipeline.py --fresh            # wipe + rebuild
    python scripts/data_pipeline.py --datasets 0001.gmsc 0013.hmeq

Returns
-------
``int`` exit code (``0`` on full success, ``1`` if any stage
returned non-zero).
"""

from __future__ import annotations

import argparse
import shutil

# Ensure the repo root is importable when this file is executed as a
# plain script (``python scripts/data_pipeline.py``) rather than as a
# module (``python -m scripts.data_pipeline``).
import sys as _sys
import time
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
if str(_REPO) not in _sys.path:
    _sys.path.insert(0, str(_REPO))

from src.data import register, sanitize  # noqa: E402
from src.data.preprocessing import DATASET_METADATA  # noqa: E402
from src.utils.config import dump_resolved  # noqa: E402
from src.utils.logging_setup import resolve_run_log, setup_logging  # noqa: E402
from src.utils.paths import (  # noqa: E402
    apply_data_source_from_cfg,
    resolve_data_path,
    resolve_output_path,
)

# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _load_cfg():
    from omegaconf import OmegaConf
    return OmegaConf.load("config/data.yaml")


def _wipe(cfg) -> None:
    """Delete intermediate / output artefacts, but never the raw data.

    Empties the directories rather than removing them — Windows often
    refuses to remove a directory that an editor has visited recently.
    """
    dirs = [
        resolve_data_path(cfg.paths.processed),       # DATA_ROOT (scratch on VSC)
    ]
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)
        for child in d.iterdir():
            if child.is_dir():
                shutil.rmtree(child, ignore_errors=True)
            else:
                try:
                    child.unlink()
                except PermissionError:
                    pass

    for f in (resolve_output_path(cfg.paths.manifest_pd), resolve_output_path(cfg.paths.manifest_lgd)):
        if f.exists():
            try:
                f.unlink()
            except PermissionError:
                pass


def _filter_dataset_ids(datasets: list[str] | None) -> set[str] | None:
    """Validate the user-supplied dataset list. Returns ``None`` to mean
    "process everything"; otherwise returns a set for fast lookup.
    """
    if not datasets:
        return None
    unknown = [d for d in datasets if d not in DATASET_METADATA]
    if unknown:
        raise ValueError(
            f"Unknown dataset_id(s): {unknown}. "
            f"Known IDs: {sorted(DATASET_METADATA.keys())}"
        )
    return set(datasets)


# --------------------------------------------------------------------------- #
# Public entry point
# --------------------------------------------------------------------------- #


def run(
    fresh: bool = False,
    datasets: list[str] | None = None,
    log_path: Path | str | None = None,
    cfg=None,
) -> int:
    """Run the full data pipeline. See module docstring.

    Called from inside a training or evaluation run (``_ensure_processed``), it must not change
    that run's output group: the caller's ``CREDITPFN_EXPERIMENT`` is restored on return."""
    import os
    caller_group = os.environ.get("CREDITPFN_EXPERIMENT")
    try:
        return _run(fresh=fresh, datasets=datasets, log_path=log_path, cfg=cfg)
    finally:
        if caller_group is None:
            os.environ.pop("CREDITPFN_EXPERIMENT", None)
        else:
            os.environ["CREDITPFN_EXPERIMENT"] = caller_group


def _run(fresh: bool, datasets: list[str] | None, log_path: Path | str | None, cfg) -> int:
    if cfg is None:
        cfg = _load_cfg()
    from src.utils.paths import activate_experiment, require_production_context
    require_production_context()
    activate_experiment(cfg)
    # Resolve the data root from cfg.paths.data_source BEFORE any path
    # resolution downstream. The yaml knob is a no-op if the env var is
    # already set (slurm wins); see paths.apply_data_source_from_cfg.
    apply_data_source_from_cfg(cfg)
    log, _ = resolve_run_log(log_path, task_name="data")
    setup_logging(log.path)

    # The resolved config, next to the results it produced (see src/utils/config.py).
    dump_resolved(cfg, "data")

    selected = _filter_dataset_ids(datasets)
    if selected is None:
        n_pd = sum(1 for v in DATASET_METADATA.values() if v["track"] == "pd")
        n_lgd = sum(1 for v in DATASET_METADATA.values() if v["track"] == "lgd")
    else:
        n_pd = sum(1 for d in selected if DATASET_METADATA[d]["track"] == "pd")
        n_lgd = sum(1 for d in selected if DATASET_METADATA[d]["track"] == "lgd")

    if fresh:
        _wipe(cfg)

    # NOTE: per-dataset filtering is applied by overriding DATASET_METADATA
    # at the module level for the duration of the run. This keeps the stage
    # modules unchanged. We restore the original mapping in `finally`.
    if selected is not None:
        full_metadata = dict(DATASET_METADATA)  # snapshot
        # Patch the underlying dict (DATASET_METADATA is a MappingProxy).
        from src.data import preprocessing as _pp
        _pp._RAW_METADATA = {k: dict(v) for k, v in full_metadata.items()
                             if k in selected}
        # Re-freeze.
        from types import MappingProxyType
        _pp.DATASET_METADATA = MappingProxyType(
            {k: MappingProxyType(v) for k, v in _pp._RAW_METADATA.items()}
        )
        # The stage modules already imported `DATASET_METADATA` by name; we
        # need to refresh those bindings too.
        for mod in (register, sanitize):
            mod.DATASET_METADATA = _pp.DATASET_METADATA

    t0 = time.monotonic()
    failures: list[str] = []
    try:
        if register.main(cfg):
            failures.append("register")
        if sanitize.main(cfg):
            failures.append("sanitize")
    finally:
        if selected is not None:
            # Restore.
            from types import MappingProxyType

            from src.data import preprocessing as _pp
            _pp._RAW_METADATA = {k: dict(v) for k, v in full_metadata.items()}
            _pp.DATASET_METADATA = MappingProxyType(
                {k: MappingProxyType(v) for k, v in _pp._RAW_METADATA.items()}
            )
            for mod in (register, sanitize):
                mod.DATASET_METADATA = _pp.DATASET_METADATA

    elapsed = time.monotonic() - t0
    proc_root = resolve_data_path(cfg.paths.processed)
    n_processed = sum(1 for _ in proc_root.rglob("*.sanitized.csv")) if proc_root.is_dir() else 0

    summary = (
        f"data_pipeline: "
        f"status={'OK' if not failures else 'FAIL[' + ','.join(failures) + ']'}  "
        f"fresh={fresh}  "
        f"selected={'all' if selected is None else len(selected)} "
        f"(pd={n_pd}, lgd={n_lgd})  "
        f"processed_csvs={n_processed}  "
        f"elapsed={elapsed:.1f}s"
    )
    log.write(summary)
    print(summary)

    return 1 if failures else 0


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run the full data pipeline (register / sanitize) end-to-end.",
    )
    p.add_argument(
        "--fresh", action="store_true",
        help="Delete existing processed/ and manifests "
             "before running. Default: refresh the selected datasets without deleting other outputs.",
    )
    p.add_argument(
        "--datasets", nargs="*", default=None,
        help="Subset of dataset IDs to process (e.g. 0001.gmsc 0013.hmeq). "
             "Default: every ID registered in DATASET_METADATA.",
    )
    p.add_argument(
        "--log-path", default=None,
        help="Append the run summary to this log file instead of creating "
             "a fresh logs/<timestamp>.log file.",
    )
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    from src.utils.campaign_store import finish
    raise SystemExit(finish(run(
        fresh=args.fresh,
        datasets=args.datasets,
        log_path=args.log_path,
    )))
