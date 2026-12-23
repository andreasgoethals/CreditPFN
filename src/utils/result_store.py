"""Lossless, immutable snapshots of completed CreditPFN output groups.

Live workers own ordinary trial files until a coordinator closes a batch. All scientific
bytes, including unsuccessful attempts, retain their original relative names. Only the
final manifest releases a version to readers. This module never deletes source files.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import re
import stat
import time
import uuid
import zipfile
from collections import defaultdict
from functools import lru_cache
from pathlib import Path, PurePosixPath

from src.utils.paths import EXPERIMENTS, outputs_dir, resolve_staging_path
from src.utils.workspace import reject_links

SCHEMA = "creditpfn.snapshot.v1"
CHUNK = 1024 * 1024
INDEX = "_index.json"
MANIFEST = "snapshot.json"
NAME = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,95}")
DEVICE = re.compile(r"(?:CON|PRN|AUX|NUL|CONIN\$|CONOUT\$|(?:COM|LPT)[1-9¹²³])", re.I)
ID_FIELDS = (
    "track",
    "model",
    "model_name",
    "dataset_id",
    "test_dataset_id",
    "partition",
    "split_seed",
    "seed",
    "fold",
    "fold_idx",
    "step",
    "update",
    "epoch",
    "source",
    "context_size",
    "n_context",
    "n_rows",
    "row_cap",
    "status",
    "domain",
    "trial",
    "finetuned",
    "successful_updates",
    "processed_rows",
    "record_type",
    "precision",
    "optimizer_steps",
)


def _encode(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _unique(items):
    result = {}
    for k, v in items:
        if k in result:
            raise ValueError(f"Duplicate key {k}")
        result[k] = v
    return result


def _json(raw):
    return json.loads(raw, object_pairs_hook=_unique)


def _stream(source, dest=None):
    digest = hashlib.sha256()
    size = 0
    while block := source.read(CHUNK):
        if dest is not None:
            dest.write(block)
        size += len(block)
        digest.update(block)
    return size, digest.hexdigest()


def _file(path):
    with path.open("rb") as f:
        return _stream(f)


def _key(name):
    parts = name.split("/")
    if any(
        x in ("", ".", "..")
        or x.endswith((".", " "))
        or "\\" in x
        or ":" in x
        or DEVICE.fullmatch(x.partition(".")[0].rstrip())
        or any(c in '<>"|?*' or ord(c) < 32 for c in x)
        or PurePosixPath(x).is_absolute()
        for x in parts
    ):
        raise ValueError("Invalid snapshot path")
    return name


def _state(p):
    stat = p.lstat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _fail(error):
    raise error


def inventory(source, *, group=None, allow_empty=False):
    """Reject missing, linked, case-colliding or unclassified source groups."""
    source = Path(source).absolute()
    reject_links(source)
    if not source.is_dir():
        raise FileNotFoundError(source)
    result = {}
    seen = set()
    if group is not None and group not in EXPERIMENTS:
        raise ValueError(f"Unknown experiment group {group}")
    for folder in sorted(source.iterdir()):
        if group is not None and folder.name != group:
            continue
        if folder.name in ("figures", "CAPTIONS.md", "All_Results.md", "studies", "report.json"):
            continue
        reject_links(folder)
        if folder.name not in EXPERIMENTS or not folder.is_dir():
            raise ValueError(f"Unclassified output {folder.name}")
        for base, directories, files in os.walk(folder, onerror=_fail):
            for d in directories:
                reject_links(Path(base, d))
            for filename in files:
                p = Path(base, filename)
                k = _key(p.relative_to(source).as_posix())
                info = p.lstat()
                if (
                    k.casefold() in seen
                    or not stat.S_ISREG(info.st_mode)
                    or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
                ):
                    raise ValueError(f"Unsafe or duplicate record {k}")
                seen.add(k.casefold())
                result[k] = (
                    info.st_dev,
                    info.st_ino,
                    info.st_size,
                    info.st_mtime_ns,
                    info.st_ctime_ns,
                )
    if not result and group is None and not allow_empty:
        raise ValueError("Empty result tree")
    return result


def _dimensions(key, data):
    """Search hints only. Row order and exact values live in the original payload."""
    p = PurePosixPath(key)
    fields = {}
    for pattern, label in (
        (r"/(?:evidence|runs)/([0-9a-f]{32})(?:/|$)", "pilot_set"),
        (r"_(?:seed)(\d+)(?:_|\.)", "seed"),
        (r"_a(\d+)_s", "arm"),
        (r"_s(\d+)_(?:pd|lgd|20)", "partition"),
        (r"_ds-(.+?)\.csv", "dataset"),
    ):
        if match := re.search(pattern, key):
            fields[label] = match[1]
    if len(p.parts) >= 5 and p.parts[1] == "results" and p.parts[2] in ("PD", "LGD"):
        fields.update(track=p.parts[2], method=p.parts[3])
    if "training" in p.parts and p.parent.name in ("pd", "lgd"):
        fields["track"] = p.parent.name
        if match := re.search(r"_(?:pd|lgd)_(.+?)_lr([^_]+)_seed", p.name):
            fields.update(method=match[1], learning_rate=match[2])
    if match := re.search(r"(?:context|finetune)_(\d+)\.", p.name):
        fields["task"] = match[1]
    if data is None:
        return fields
    try:
        if "/completed/" in key and key.endswith(".json"):
            record = _json(data)
            fields.update({k: v for k, v in record.get("task", {}).items() if k in ID_FIELDS})
            fields["code"] = record.get("identity", {}).get("code")
        elif key.endswith(".csv") and ("/results/" in key or "/training/" in key):
            rows = csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline=""))
            columns = set(rows.fieldnames or []) & set(ID_FIELDS)
            values = defaultdict(set)
            count = 0
            for row in rows:
                count += 1
                for c in columns:
                    if len(values[c]) < 33:
                        values[c].add(row[c])
            fields["rows"] = count
            fields["levels"] = {k: sorted(v) for k, v in values.items() if len(v) <= 32}
    except (ValueError, KeyError, TypeError, csv.Error, AttributeError):
        # A failed or partial fit is evidence. Keep it byte-for-byte, flag unparsed hints.
        fields["unparsed"] = True
    return fields


def _sources(source, project, group=None):
    """Keep immutable source identities and reject even identical overlapping tier names."""
    roots = {"data": Path(source).absolute()}
    if project is not None:
        roots["project"] = Path(project).absolute()
    files = {}
    seen = set()
    for tier, base in roots.items():
        for key, state in inventory(base, group=group, allow_empty=project is not None).items():
            if key.casefold() in seen:
                raise ValueError(f"Duplicate record across tiers {key}")
            seen.add(key.casefold())
            files[key] = (base, tier if project is not None else "local", state)
    if not files:
        raise ValueError("Empty result tree")
    return files


def _write_batch(path, items, known, backup=None):
    index = {}
    with zipfile.ZipFile(path, "x", allowZip64=True) as batch:
        for key in sorted(items):
            source, tier, state = items[key]
            src = source / key
            if _state(src) != state:
                raise RuntimeError(f"Source changed {key}")
            member = zipfile.ZipInfo(key)
            if not key.endswith((".gz", ".npz", ".zip", ".zst", ".parquet")):
                member.compress_type = zipfile.ZIP_DEFLATED
            small = state[2] <= 2 * CHUNK and (
                key.endswith(".csv") or "/completed/" in key and key.endswith(".json")
            )
            data = None
            stream = src.open("rb") if backup is None else backup.open(source.name + "/" + key)
            with stream as f, batch.open(member, "w", force_zip64=True) as dest:
                if small:
                    data = f.read(2 * CHUNK + 1)
                    size, digest = _stream(io.BytesIO(data), dest)
                else:
                    size, digest = _stream(f, dest)
            if size != state[2] or _state(src) != state:
                raise RuntimeError(f"Source changed {key}")
            if known is not None and (size, digest) != tuple(known[key][:2]):
                raise ValueError(f"Source conflicts with independent inventory {key}")
            index[key] = {
                "size": size,
                "sha256": digest,
                "tier": tier,
                "keys": _dimensions(key, data),
            }
        info = zipfile.ZipInfo(INDEX)
        batch.writestr(info, _encode(index), compress_type=zipfile.ZIP_DEFLATED)
    size, digest = _file(path)
    return {
        "size": size,
        "sha256": digest,
        "count": len(index),
        "bytes": sum(v["size"] for v in index.values()),
        "index_sha256": hashlib.sha256(_encode(index)).hexdigest(),
    }


def _manifest(root, expected=None):
    reject_links(root / MANIFEST)
    raw = (root / MANIFEST).read_bytes()
    if expected is not None and hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("Snapshot manifest changed")
    m = _json(raw)
    if (
        m["schema"] != SCHEMA
        or not m["groups"]
        or not set(m["groups"]) <= set(EXPERIMENTS)
        or not NAME.fullmatch(m["study"])
        or not NAME.fullmatch(m["version"])
        or root.name != m["version"]
        or root.parent.name != m["study"]
    ):
        raise ValueError("Invalid study, version or experiment groups")
    if {p.name for p in root.iterdir()} != {MANIFEST, *(g + ".zip" for g in m["groups"])}:
        raise ValueError("Unexpected or missing snapshot files")
    return m


def _index(batch, group, receipt):
    raw = batch.read(INDEX)
    if hashlib.sha256(raw).hexdigest() != receipt["index_sha256"]:
        raise ValueError(f"Index changed in {group}")
    records = _json(raw)
    names = batch.namelist()
    if (
        len(names) != len(set(names))
        or set(names) != {INDEX, *records}
        or len(records) != receipt["count"]
        or not records
        or sum(r["size"] for r in records.values()) != receipt["bytes"]
        or len({k.casefold() for k in records}) != len(records)
    ):
        raise ValueError(f"Missing, extra or duplicate members in {group}")
    for key, record in records.items():
        if (
            not _key(key).startswith(group + "/")
            or batch.getinfo(key).file_size != record["size"]
            or record.get("tier") not in ("data", "project", "local")
        ):
            raise ValueError(f"Bad record {key}")
    return records


def verify(root, *, source=None, project=None, known=None, expected=None, group=None):
    """Independent full read. Optionally compare to a live tree and/or external inventory."""
    root = Path(root).absolute()
    manifest = _manifest(root, expected)
    if project is not None and source is None:
        raise ValueError("Supply both DATA and PROJECT sources")
    if group is not None and set(manifest["groups"]) != {group}:
        raise ValueError("Wrong experiment in snapshot")
    current = None if source is None else _sources(source, project, group)
    checked = {}
    for partition, receipt in manifest["groups"].items():
        path = root / (partition + ".zip")
        reject_links(path)
        if _file(path) != (receipt["size"], receipt["sha256"]):
            raise ValueError(f"Partition changed {partition}")
        with zipfile.ZipFile(path) as batch:
            for k, entry in _index(batch, partition, receipt).items():
                with batch.open(k) as f:
                    actual = _stream(f)
                if actual != (entry["size"], entry["sha256"]):
                    raise ValueError(f"Member changed {k}")
                if current is not None:
                    if k not in current or _file(current[k][0] / k) != actual:
                        raise ValueError(f"Source differs {k}")
                    if project is not None and current[k][1] != entry["tier"]:
                        raise ValueError(f"Source tier differs {k}")
                if known is not None and tuple(known.get(k, [])[:2]) != actual:
                    raise ValueError(f"Recovery differs {k}")
                checked[k] = actual
    if current is not None and (
        set(checked) != set(current) or _sources(source, project, group) != current
    ):
        raise ValueError("Source coverage changed")
    if known is not None and set(checked) != set(known):
        raise ValueError("Recovery coverage differs")
    if _manifest(root, expected) != manifest:
        raise ValueError("Snapshot changed during verification")
    return manifest


def _publish_directory(stage, destination):
    """Retry transient Windows indexer locks without overwriting a competing release."""
    for delay in (0.02, 0.05, 0.1, 0.2, 0.4, None):
        reject_links(destination)
        if os.path.lexists(destination):
            raise FileExistsError(destination)
        try:
            stage.rename(destination)
            return
        except PermissionError as exc:
            if delay is None or getattr(exc, "winerror", None) not in (5, 32, 33):
                raise
            time.sleep(delay)


def publish(
    source, destination, study, version, *, project=None, known=None, backup=None, group=None
):
    """Single coordinator only. Interrupted stages stay unreferenced for investigation."""
    if not NAME.fullmatch(_key(study)) or not NAME.fullmatch(_key(version)):
        raise ValueError("Use simple study and version identifiers")
    source = Path(source).absolute()
    if project is not None:
        project = Path(project).absolute()
        if backup is not None or project.is_relative_to(source) or source.is_relative_to(project):
            raise ValueError("Use two independent live roots for a two-tier collection")
    root = Path(destination).absolute() / study / version
    reject_links(root)
    for base in (source, project):
        if base is not None and (
            base.is_relative_to(root)
            or (root.is_relative_to(base) and not root.is_relative_to(base / "studies"))
        ):
            raise ValueError("Keep live results separate from immutable batches")
    if root.exists():
        verify(root, source=source, project=project, known=known, group=group)
        return root
    before = _sources(source, project, group)
    if known is not None and set(before) != set(known):
        raise ValueError("Sources differ from the recovery inventory")
    if backup is not None:
        # A previously verified recovery ZIP gives one sequential read on synced disks.
        # Never infer freshness from the archive or silently drop changed working files.
        if known is None or any(
            list(known[k][::2]) != [state[2], state[3]] for k, (_, _, state) in before.items()
        ):
            raise ValueError("Missing or stale recovery metadata")
        if len(backup.namelist()) != len(set(backup.namelist())):
            raise ValueError("Duplicate backup member")
    groups = defaultdict(dict)
    for k, identity in before.items():
        groups[k.split("/")[0]][k] = identity
    stage = root.parent / (".partial-" + uuid.uuid4().hex) / study / version
    stage.mkdir(parents=True, mode=0o700)
    receipts = {
        g: _write_batch(stage / (g + ".zip"), files, known, backup) for g, files in groups.items()
    }
    manifest = dict(schema=SCHEMA, study=study, version=version, groups=receipts)
    (stage / MANIFEST).write_bytes(_encode(manifest))
    verify(stage, known=known)
    if before != _sources(source, project, group):
        raise RuntimeError("Source changed during publication")
    # Same-filesystem directory rename publishes the completed set in one step.
    # A completed competing directory is never overwritten.
    _publish_directory(stage, root)
    stage.parent.rmdir()
    stage.parent.parent.rmdir()
    return root


def select(root, *, expected=None):
    """Activate a fully verified local version once. Keep any existing selection intact."""
    root = Path(root).absolute()
    base = outputs_dir().absolute()
    if root.parent.parent != base / "studies":
        raise ValueError("Expected a version inside the canonical studies directory")
    m = verify(root, expected=expected)
    selection = _encode(
        dict(study=m["study"], version=m["version"], sha256=_file(root / MANIFEST)[1])
    )
    pointer = base / "report.json"
    reject_links(pointer)
    if pointer.exists():
        if pointer.read_bytes() != selection:
            raise FileExistsError(
                "A different version is active. Review it before changing reports."
            )
        return
    claim = base / ".report-claim"
    claim.mkdir()
    try:
        if pointer.exists():
            raise FileExistsError(pointer)
        temp = claim / "report.json"
        temp.write_bytes(selection)
        temp.rename(pointer)
    finally:
        if not (claim / "report.json").exists():
            claim.rmdir()


def restore(root, directory, *, expected, split_tiers=False):
    """Recreate a private working set in a fresh directory, never overlay a live tree."""
    root = Path(root).absolute()
    directory = Path(directory).absolute()
    reject_links(directory)
    if directory.exists() or directory.is_relative_to(root) or ".." in directory.parts:
        raise FileExistsError(directory)
    manifest = verify(root, expected=expected)
    stage = directory.with_name(".restore-" + uuid.uuid4().hex)
    stage.mkdir(parents=True, mode=0o700)
    if split_tiers:
        for tier in ("data", "project"):
            (stage / tier / "output").mkdir(parents=True)
    for group, receipt in manifest["groups"].items():
        with zipfile.ZipFile(root / (group + ".zip")) as batch:
            for name, metadata in _index(batch, group, receipt).items():
                base = stage
                if split_tiers:
                    if metadata["tier"] == "local":
                        raise ValueError("Missing DATA/PROJECT provenance")
                    base = stage / metadata["tier"] / "output"
                target = base / name
                target.parent.mkdir(parents=True, exist_ok=True)
                reject_links(target)
                with batch.open(name) as src, target.open("xb") as dest:
                    if _stream(src, dest) != (metadata["size"], metadata["sha256"]):
                        raise ValueError(f"Corrupt recovery member {name}")
    if split_tiers:
        verify(
            root,
            expected=expected,
            source=stage / "data/output",
            project=stage / "project/output",
            group=next(iter(manifest["groups"])) if len(manifest["groups"]) == 1 else None,
        )
    else:
        verify(root, expected=expected, source=stage)
    _publish_directory(stage, directory)


@lru_cache(maxsize=4)
def _active(base, selection):
    choice = _json(selection)
    if not all(NAME.fullmatch(choice[k]) for k in ("study", "version")):
        raise ValueError("Bad report version")
    root = base / "studies" / choice["study"] / choice["version"]
    return root, _manifest(root, choice["sha256"])


@lru_cache(maxsize=12)
def _opened(path, group, receipt_bytes, state):
    reject_links(path)
    batch = zipfile.ZipFile(path)
    try:
        index = _index(batch, group, _json(receipt_bytes))
        if _state(path) != state:
            raise ValueError("Batch changed while opening")
        return batch, index
    except BaseException:
        batch.close()
        raise


def selected_snapshot() -> str | None:
    """Validate the selected report identity once before scheduling a notebook run."""
    base = outputs_dir().absolute()
    pointer = base / "report.json"
    expected = os.environ.get("CREDITPFN_REPORT_SHA256")
    if not os.path.lexists(pointer) and not expected:
        return None
    reject_links(pointer)
    selection = pointer.read_bytes()
    digest = _json(selection)["sha256"]
    if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
        raise ValueError("Invalid report digest")
    if expected and digest != expected:
        raise ValueError("Unexpected report digest")
    _active(base, selection)
    return digest


class ReportFiles:
    """Read one experiment. A selected snapshot never falls back to loose records."""

    def __init__(self, group, folder):
        self.folder = folder
        self.group = group
        self.batch = None
        self.index = None
        base = outputs_dir().absolute()
        pointer = base / "report.json"
        expected = os.environ.get("CREDITPFN_REPORT_SHA256")
        if not os.path.lexists(pointer):
            if expected:
                raise FileNotFoundError(pointer)
            return
        roots = (base, resolve_staging_path("output").absolute())
        self.source = next((p for p in roots if folder.absolute().is_relative_to(p / group)), None)
        if self.source is None or ".." in folder.parts or group not in EXPERIMENTS:
            raise ValueError("Selected reports cannot mix output roots")
        reject_links(pointer)
        selection = pointer.read_bytes()
        if expected and _json(selection)["sha256"] != expected:
            raise ValueError("Unexpected report digest")
        root, manifest = _active(base, selection)
        self.index = {}
        if group in manifest["groups"]:
            receipt = manifest["groups"][group]
            path = root / (group + ".zip")
            self.batch, self.index = _opened(path, group, _encode(receipt), _state(path))

    def _name(self, path):
        # The folder can be in either tier. Reconstruct the group-relative archive key.
        return _key(path.absolute().relative_to(self.source).as_posix())

    def files(self, pattern, *, recursive=False):
        if self.index is None:
            return self.folder.rglob(pattern) if recursive else self.folder.glob(pattern)
        prefix = self._name(self.folder) + "/"
        depth = len(pattern.split("/"))
        return (
            self.folder / rel
            for name in self.index
            if name.startswith(prefix)
            for rel in (PurePosixPath(name[len(prefix) :]),)
            if (recursive or len(rel.parts) == depth) and rel.match(pattern)
        )

    def has(self, path):
        if self.index is None:
            return path.is_file()
        return self._name(path) in self.index

    def read(self, path):
        if self.index is None:
            return path.read_bytes()
        k = self._name(path)
        if k not in self.index:
            raise FileNotFoundError(k)
        data = self.batch.read(k)
        if hashlib.sha256(data).hexdigest() != self.index[k]["sha256"]:
            raise ValueError(f"Snapshot changed {k}")
        return data

    def digest(self, path):
        if self.index is None:
            return _file(path)[1]
        k = self._name(path)
        with self.batch.open(k) as f:
            digest = _stream(f)[1]
        if digest != self.index[k]["sha256"]:
            raise ValueError(f"Snapshot changed {k}")
        return digest

    def csv(self, path, **kwargs):
        import pandas as pd

        if self.index is None:
            return pd.read_csv(path, **kwargs)
        compression = "gzip" if path.suffix == ".gz" else None
        return pd.read_csv(io.BytesIO(self.read(path)), compression=compression, **kwargs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    pack = commands.add_parser("publish")
    pack.add_argument("source", type=Path)
    pack.add_argument("destination", type=Path)
    pack.add_argument("study")
    pack.add_argument("version")
    pack.add_argument("--project", type=Path, help="Closed PROJECT output paired with DATA")
    pack.add_argument("--group", choices=EXPERIMENTS)
    check = commands.add_parser("verify")
    check.add_argument("root", type=Path)
    check.add_argument("--source", type=Path)
    check.add_argument("--project", type=Path)
    check.add_argument("--group", choices=EXPERIMENTS)
    check.add_argument("--sha256")
    activate = commands.add_parser("select")
    activate.add_argument("root", type=Path)
    activate.add_argument("--sha256", required=True)
    recover = commands.add_parser("restore")
    recover.add_argument("root", type=Path)
    recover.add_argument("directory", type=Path)
    recover.add_argument("--sha256", required=True)
    recover.add_argument(
        "--split-tiers",
        action="store_true",
        help="Restore data/output and project/output separately",
    )
    args = parser.parse_args()
    if args.action == "publish":
        root = publish(
            args.source,
            args.destination,
            args.study,
            args.version,
            project=args.project,
            group=args.group,
        )
    else:
        root = args.root
        if args.action == "verify":
            verify(
                root,
                source=args.source,
                project=args.project,
                expected=args.sha256,
                group=args.group,
            )
        elif args.action == "restore":
            restore(root, args.directory, expected=args.sha256, split_tiers=args.split_tiers)
        else:
            select(root, expected=args.sha256)
    print(root, _file(root / MANIFEST)[1])


if __name__ == "__main__":
    main()
