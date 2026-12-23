"""Close one experiment at a time and inspect the paused study from immutable results.

Collection is a storage operation. An afterany dependency preserves failed attempts too.
Only pilot_gate.require can authorize training, and it only reads current live evidence.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import re
import sys
import uuid
import zipfile
from contextlib import contextmanager
from pathlib import Path, PurePosixPath

from src.utils import result_store as store
from src.utils.paths import (
    EXPERIMENTS,
    experiment_group,
    outputs_dir,
    require_production_context,
    resolve_staging_path,
)
from src.utils.workspace import reject_links


def _physical(path):
    # The VSC mount prefix can itself be a site alias. Never follow a redirected output tree.
    base = path.parent.resolve() / path.name
    reject_links(base)
    return base


@contextmanager
def group_lock(group, *, writer=False):
    """Match the shared locks in _job_log.sh. Only the publisher needs exclusive access."""
    group = experiment_group(group)
    lock = _physical(outputs_dir()) / "studies" / ".locks" / f"{group}.lock"
    reject_links(lock)
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open("a+b") as handle:
        if os.name == "nt":
            import msvcrt

            # Local Windows runs are single writer. A second publisher must wait or fail.
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle, fcntl.LOCK_SH if writer else fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def collect(group, version=None):
    """Publish a verified, cumulative group snapshot without switching the notebook selection."""
    require_production_context()
    group = experiment_group(group)
    version = version or f"{group}-{uuid.uuid4().hex}"
    data = _physical(outputs_dir())
    project = _physical(resolve_staging_path("output"))
    if data == project and os.environ.get("CREDITPFN_REQUIRE_STAGING") == "1":
        raise RuntimeError("The campaign needs separate DATA and PROJECT roots")
    with group_lock(group):
        if not any((base / group).is_dir() for base in (data, project)):
            raise ValueError(f"No output for {group}")
        project.mkdir(parents=True, exist_ok=True)
        root = store.publish(
            data,
            project / "studies",
            "cpt2",
            version,
            project=project if project != data else None,
            group=group,
        )
        digest = store._file(root / store.MANIFEST)[1]
        manifest = store._manifest(root, digest)
    result = dict(
        path=str(root), sha256=digest, group=group, count=manifest["groups"][group]["count"]
    )
    print(json.dumps(result, sort_keys=True), flush=True)
    return result


def finish(status, *, group=None):
    """Close direct CLI runs. Array workers leave publication to the CPU coordinator."""
    if os.environ.get("SLURM_JOB_ID") or not (group or os.environ.get("CREDITPFN_EXPERIMENT")):
        return status
    try:
        group = experiment_group(group)
        bases = {_physical(outputs_dir()), _physical(resolve_staging_path("output"))}
        if any(file.is_file() for base in bases for file in (base / group).rglob("*")):
            collect(group)
    except Exception as exc:
        if not status:
            raise
        # An interrupted worker must still signal its original recovery status.
        print(f"Collection failed for {group} (worker status {status}): {exc}", file=sys.stderr)
    return status


def _payload(batch, records, name):
    if name not in records:
        raise ValueError(f"Missing history member: {name}")
    item = records[name]
    data = batch.read(name)
    if len(data) != item["size"] or hashlib.sha256(data).hexdigest() != item["sha256"]:
        raise ValueError(f"History member changed: {name}")
    return data


def history(root, expected):
    """Account for E8 at the pause without trusting a submitted array as a completed trial."""
    root = Path(root).absolute()
    if not re.fullmatch("[a-f0-9]{64}", expected):
        raise ValueError("A pinned manifest digest is required")
    manifest = store.verify(root, expected=expected)
    pilot = "experiment0"
    study = "update_size_anchoring"
    if manifest["study"] != "cpt2" or not {pilot, study} <= manifest["groups"].keys():
        raise ValueError("Expected the archived CPT2 pilots and E8")
    with zipfile.ZipFile(root / f"{pilot}.zip") as batch:
        records = store._index(batch, pilot, manifest["groups"][pilot])
        prefix = f"{pilot}/manifests/pilots"

        def pilot_file(relative):
            return store._json(_payload(batch, records, f"{prefix}/{relative}.json"))

        run = pilot_file("active")["run"]
        if not re.fullmatch("[a-f0-9]{32}", run):
            raise ValueError("Invalid pilot run")
        request = pilot_file(f"runs/{run}/request")
        summary = pilot_file(f"runs/{run}/summary")
        identity = request["identity"]
        if (
            not identity
            or request["run"] != run
            or summary["run"] != run
            or summary["passed"] is not True
            or summary["identity"] != identity
        ):
            raise ValueError("Inconsistent historical pilot evidence")

    with zipfile.ZipFile(root / f"{study}.zip") as batch:
        records = store._index(batch, study, manifest["groups"][study])
        prefix = f"{study}/manifests/"
        ledger = store._json(_payload(batch, records, prefix + "submission.json"))
        if ledger.get("experiment0_identity") != identity or ledger.get("uncertain"):
            raise ValueError("Unresolved E8 ledger or pilot mismatch")
        if not isinstance(ledger.get("submitted"), dict):
            raise ValueError("Missing E8 submission history")
        complete = set()
        statuses = {}
        for key in sorted(records):
            if not re.fullmatch(
                prefix + r"cpt2_update_size_anchoring_a\d+_s\d+_(?:pd|lgd)\.csv", key
            ):
                continue
            rows = csv.DictReader(io.StringIO(_payload(batch, records, key).decode("utf-8-sig")))
            for row in rows:
                status = row["status"]
                statuses[status] = statuses.get(status, 0) + 1
                if status != "OK":
                    continue
                ckpt = PurePosixPath(row["final_ckpt_path"].replace("\\", "/"))
                track = row["track"]
                trace = f"{study}/training/{track}/{ckpt.stem}.csv"
                if (
                    track not in ("pd", "lgd")
                    or ckpt.suffix != ".ckpt"
                    or not ckpt.stem.startswith(PurePosixPath(key).stem + "_")
                    or trace not in records
                    or not records[trace]["size"]
                    or trace in complete
                ):
                    raise ValueError(f"Missing, mismatched or duplicate E8 training record: {key}")
                complete.add(trace)
        evaluations = sum(k.startswith(f"{study}/results/") for k in records)
    if store._manifest(root, expected) != manifest:
        raise ValueError("Snapshot changed while reading historical evidence")
    return dict(
        snapshot=expected,
        pilot_run=run,
        submitted_configs=len(ledger["submitted"]),
        training_rows=statuses,
        successful_training_traces=sorted(complete),
        evaluation_files=evaluations,
        authorizes_launch=False,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    pack = commands.add_parser("collect")
    pack.add_argument("group", choices=EXPERIMENTS)
    pack.add_argument("--version")
    check = commands.add_parser("history")
    check.add_argument("root", type=Path)
    check.add_argument("--sha256", required=True)
    args = parser.parse_args(argv)
    if args.action == "history":
        print(json.dumps(history(args.root, args.sha256), sort_keys=True))
    else:
        collect(args.group, args.version)


if __name__ == "__main__":
    main()
