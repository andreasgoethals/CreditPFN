"""Install or check the Windows CPU environment against the accepted VSC pins.

Run from the checkout root. The study's development launcher owns installation
and environment selection. The checks cover shared pip requirements, the
Windows-only dependencies and the interpreter that imports the packages.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import tomllib
from importlib import metadata
from pathlib import Path

from src.utils import dev, workspace


def routes():
    """Derive paper and temporary paths from this checkout's registered workspace."""
    paths = dev.locations()
    base = paths["PROJECT_WORK_DIR"]
    if caller := os.environ.get("PROJECT_RUN_DIR"):
        scratch = Path(caller)
        parts = scratch.relative_to(base).parts
        if (
            len(parts) != 4
            or parts[0] != "agents"
            or parts[1] not in {"codex", "claude", "gemini", "other"}
            or not re.fullmatch(r"run-[\w-]+", parts[2])
            or parts[3] != "scratch"
            or not workspace.checked_child(base, "/".join(parts)).is_dir()
            or workspace._owner(base) != workspace.REPO_ROOT
        ):
            raise ValueError("PROJECT_RUN_DIR must identify a managed run of this checkout")
        base = scratch
        paths.update(dict.fromkeys(("TEMP", "TMP", "TMPDIR"), scratch))
    paths["PAPER_BUILD_DIR"] = workspace.checked_child(base, "build/paper")
    return paths


def _name(name):
    return re.sub("[-_.]+", "-", name).lower()


def compare_locks(windows, cluster):
    """Compare exact requirements, including both repository URLs and Git revisions."""
    local = {line.strip() for line in windows.splitlines() if line and not line.startswith("#")}
    for requirement in cluster.splitlines():
        if not requirement or requirement.startswith("#"):
            continue
        name, _, version = requirement.partition("===")
        # Omit Linux accelerator wheels and the Conda placeholder. NVML is shared.
        if requirement == "jaraco-context===0.0.0" or name == "triton":
            continue
        if name.startswith(("cuda-", "nvidia-")) and name != "nvidia-ml-py":
            if any(line.startswith(name + "=") for line in local):
                raise ValueError(f"Unexpected accelerator package on Windows: {name}")
            continue
        if name == "torch":
            requirement = f"torch=={version}+cpu"
        if requirement not in local:
            raise ValueError(f"Windows lock does not match the accepted pin: {requirement}")


def check_inputs():
    dev.validate_lock()
    windows = dev.LOCK.read_text("utf-8")
    compare_locks(windows, dev.SEALED.read_text("utf-8"))
    pins = dev.pins()
    project = tomllib.loads((dev.ROOT / "pyproject.toml").read_text("utf-8"))["project"]
    for spec in project["dependencies"]:
        if " @ " in spec:
            if spec not in windows.splitlines():
                raise ValueError(f"Unmatched source requirement: {spec}")
            continue
        name, release = spec.split("==")
        if pins[_name(name)] != release + ("+cpu" if name == "torch" else ""):
            raise ValueError(f"Unmatched project requirement: {spec}")


def verify_installed():
    dev.installed()
    pins = dev.pins()
    installed = [_name(d.metadata["Name"]) for d in metadata.distributions()]
    if sorted(installed) != sorted(pins):
        extra = sorted(set(installed) - pins.keys())
        raise ValueError(f"Unexpected or duplicate distributions. Extra packages: {extra}")
    for spec in dev.LOCK.read_text("utf-8").splitlines():
        if " @ git+" in spec:
            name, source = spec.split(" @ git+")
            url, _ = source.rsplit("@", 1)
            direct = json.loads(metadata.distribution(name).read_text("direct_url.json") or "{}")
            if direct.get("url") != url or direct.get("vcs_info", {}).get("vcs") != "git":
                raise ValueError(f"Unexpected Git source for {name}")
    import torch

    if torch.version.cuda is not None or metadata.version("tabpfn") != "8.0.8":
        raise ValueError("Unexpected CPU comparator build")
    print(f"Verified Python {dev.PYTHON}, {len(pins)} packages and both Git sources")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("paths", "sync", "verify", "_installed"))
    action = parser.parse_args().action
    paths = routes()
    if action == "paths":
        print(json.dumps({key: str(value) for key, value in paths.items()}, indent=2))
        return
    if sys.platform != "win32":
        raise SystemExit("Use the sealed runtime on Linux")
    check_inputs()
    if action == "_installed":
        verify_installed()
        return
    python = workspace.checked_child(paths["UV_PROJECT_ENVIRONMENT"], "Scripts/python.exe")
    if action == "verify" and not python.is_file():
        raise SystemExit("No complete Windows environment. Review paths before running sync.")
    env = dev.environment()
    env.update({key: str(value) for key, value in paths.items()})
    if action == "sync":
        dev.sync(env)
    for cmd in (
        ["uv", "pip", "check", "--python", python],
        [python, "-B", "-m", "src.workstation", "_installed"],
    ):
        subprocess.run(cmd, check=True, env=env, cwd=dev.ROOT)


if __name__ == "__main__":
    main()
