"""Allocate disposable caches on scratch and check them inside the actual interpreter.

This module runs with the system Python and inside TykkY before the first GPU import.
Keep it standard-library only. Inputs, pretrained weights and restart state live elsewhere.
"""

from __future__ import annotations

import argparse
import getpass
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

MARKER = ".creditpfn-job-cache.json"
NATIVE = {"mindwell": "VSC_SCRATCH_GPFS1", "wice": "VSC_SCRATCH_LUSTRE1"}
# One contract for the host, container injection and verification inside the wrapper.
CACHES = {
    "CREDITPFN_OWNED_CACHE": "",
    "XDG_CACHE_HOME": "",
    "CUDA_CACHE_PATH": "nv",
    "TRITON_HOME": "triton-home",
    "TRITON_CACHE_DIR": "triton",
    "TORCH_HOME": "torch",
    "TORCH_EXTENSIONS_DIR": "extensions",
    "TORCHINDUCTOR_CACHE_DIR": "inductor",
    "PYTORCH_KERNEL_CACHE_PATH": "torch-kernels",
    "NUMBA_CACHE_DIR": "numba",
    "HF_HOME": "huggingface",
    "HF_HUB_CACHE": "huggingface/hub",
    "HF_DATASETS_CACHE": "huggingface/datasets",
    "MPLCONFIGDIR": "matplotlib",
    "PIP_CACHE_DIR": "pip",
    "WANDB_DIR": "wandb",
}


def identity():
    job = os.environ.get("SLURM_JOB_ID", "")
    restart = os.environ.get("SLURM_RESTART_COUNT", "0")
    cluster = os.environ.get("SLURM_CLUSTER_NAME", "")
    if not job.isdigit() or not restart.isdigit() or cluster not in NATIVE:
        raise ValueError("Cache ownership requires a known Slurm job/cluster")
    return dict(schema=1, job=job, restart=restart, cluster=cluster, user=getpass.getuser())


def _protected(path):
    protected = ("HOME", "VSC_HOME", "VSC_DATA", "VSC_PROJECT_ROOT", "CREDITPFN_PROJECT_ROOT")
    return any(
        path.is_relative_to(Path(os.environ[k]).resolve()) for k in protected if os.environ.get(k)
    )


def _bindable(path):
    return not any(c in str(path) for c in ",\r\n") and (os.name != "posix" or ":" not in str(path))


def allowed_roots():
    native = NATIVE[identity()["cluster"]]
    for key in ("VSC_SCRATCH_NODE", native):
        candidate = Path(os.environ.get(key, ""))
        if not candidate.is_absolute():
            continue
        try:
            root = candidate.resolve(strict=True)
            if not root.is_dir() or root == root.parent:
                continue
        except (OSError, RuntimeError):
            continue
        if _bindable(root) and not _protected(root):
            yield root


def guard(path):
    path = Path(path)
    if (
        not path.is_absolute()
        or path != path.resolve()
        or _protected(path)
        or not _bindable(path)
        or not any(path != root and path.is_relative_to(root) for root in allowed_roots())
    ):
        raise ValueError("Disposable cache must be strictly inside approved scratch without links")
    return path


def _owner(path):
    marker = path / MARKER
    if marker.is_symlink() or not marker.is_file() or json.loads(marker.read_text()) != identity():
        raise ValueError("Refusing cache access without exact job ownership")


def _private(path):
    if path.resolve(strict=True) != path or not path.is_dir():
        raise ValueError("Cache is linked or inaccessible")
    if os.name == "posix" and (path.stat().st_uid != os.getuid() or path.stat().st_mode & 0o077):
        raise ValueError("Expected a private cache owned by this user")


def create():
    record = identity()
    override = os.environ.get("CREDITPFN_CACHE_ROOT")
    if override:
        # Never adopt a pre-existing, unmarked tree, even if it is empty.
        path = guard(override)
        _owner(path)
        _private(path)
        return path
    prefix = f"creditpfn-cache-{record['job']}-r{record['restart']}-"
    for root in allowed_roots():
        path = None
        try:
            path = Path(tempfile.mkdtemp(prefix=prefix, dir=root))
            _private(path)
            with (path / MARKER).open("x", encoding="utf-8") as stream:
                json.dump(record, stream)
            for relative in set(CACHES.values()) | {"image-cache", "image-tmp"}:
                (path / relative).mkdir(parents=True, exist_ok=True, mode=0o700)
            return path
        except OSError as exc:
            if path is not None:
                # Only this invocation's freshly created directory can be incomplete.
                shutil.rmtree(path, ignore_errors=True)
            print(f"Scratch cache unavailable at {root}: {exc}", file=sys.stderr)
    raise RuntimeError("No writable job cache location on node-local or native scratch")


def routes(path):
    _owner(guard(path))
    _private(path)
    for name, relative in CACHES.items():
        print(f"{name}={(path / relative).as_posix()}")


def verify(path, *, sealed=False):
    """Use the host-supplied path, never a container's idea of the desired settings."""
    if sealed:
        if not (os.environ.get("APPTAINER_CONTAINER") or os.environ.get("SINGULARITY_CONTAINER")):
            raise ValueError("Sealed interpreter is outside the runtime container")
        prefix = os.environ.get("CONDA_PREFIX")
        if not prefix or Path(prefix).resolve() != Path(sys.prefix).resolve():
            raise ValueError(f"CONDA_PREFIX {prefix!r} differs from sealed Python {sys.prefix!r}")
    _private(path)
    marker = path / MARKER
    if not marker.is_file() or marker.is_symlink():
        raise ValueError("Host job cache marker missing inside runtime")
    for name, relative in CACHES.items():
        expected = path / relative
        if os.environ.get(name) != expected.as_posix() or expected.resolve(strict=True) != expected:
            raise ValueError(f"{name} did not survive activation at {expected}")
        with tempfile.TemporaryFile(dir=expected):
            pass
    print(f"Verified private caches before GPU imports: {path}", flush=True)


def clean(path):
    path = guard(path)
    if not path.exists():
        return
    _owner(path)
    shutil.rmtree(path)
    print("Removed disposable job cache:", path, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("create", "routes", "verify", "clean"))
    parser.add_argument("path", nargs="?", type=Path)
    parser.add_argument("--sealed", action="store_true", help="Require the container's own Conda activation")
    args = parser.parse_args()
    if args.action == "create":
        print(create().as_posix())
    elif args.path is None:
        parser.error(f"{args.action} requires the exact owned path")
    elif args.action == "verify":
        verify(args.path, sealed=args.sealed)
    else:
        {"routes": routes, "clean": clean}[args.action](args.path)


if __name__ == "__main__":
    main()
