"""Run from the checkout root with python -B -m src.utils.dev."""

import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

from src.utils import workspace as paths

# Project-owned paths only. Authentication settings (including HF_HOME) stay with the user.
WORK_PATHS = {
    "UV_PROJECT_ENVIRONMENT": ".venv",
    "PYTHONPYCACHEPREFIX": "cache/python",
    "RUFF_CACHE_DIR": "cache/ruff",
    "MYPY_CACHE_DIR": "cache/mypy",
    "MPLCONFIGDIR": "cache/matplotlib",
    "HF_HUB_CACHE": "models/huggingface/hub",
    "HF_XET_CACHE": "models/huggingface/xet",
    "HF_ASSETS_CACHE": "models/huggingface/assets",
    "HF_DATASETS_CACHE": "models/huggingface/datasets",
    "TORCH_HOME": "models/torch",
    "IPYTHONDIR": "cache/ipython",
    "JUPYTER_RUNTIME_DIR": "temp/jupyter",
    "COVERAGE_FILE": "tests/.coverage",
    "TEMP": "temp",
    "TMP": "temp",
    "TMPDIR": "temp",
}


def locations():
    """Inspect routes without creating work, caches or a virtual environment."""
    work = paths.work_dir()
    routes = {key: paths.checked_child(work, name) for key, name in WORK_PATHS.items()}
    routes["UV_CACHE_DIR"] = paths.uv_cache_dir(work)
    routes["PROJECT_WORK_DIR"] = work
    return routes


def environment():
    routes = locations()
    work = paths.work_dir(claim=True)
    env = os.environ.copy()
    for key in (
        "VIRTUAL_ENV",
        "CONDA_PREFIX",
        "PYTHONHOME",
        "PYTHONPATH",
        "UV_PROJECT",
        "UV_WORKING_DIR",
        "UV_ACTIVE",
        "UV_SYSTEM_PYTHON",
        "UV_FROZEN",
        "UV_NO_SYNC",
        "UV_NO_PROJECT",
        "UV_PYTHON_INSTALL_DIR",
        "UV_NO_CACHE",
        "UV_ISOLATED",
        "UV_LOCKED",
        "UV_CONFIG_FILE",
        "UV_NO_CONFIG",
        "UV_UPGRADE",
        "UV_UPGRADE_PACKAGE",
        "UV_ENV_FILE",
    ):
        env.pop(key, None)
    routes["TEMP"].mkdir(parents=True, exist_ok=True)
    routes["COVERAGE_FILE"].parent.mkdir(exist_ok=True)
    env.update({key: str(path) for key, path in routes.items()})
    cache = paths.checked_child(work, "cache/pytest").as_posix()
    env["PYTEST_ADDOPTS"] = (
        env.get("PYTEST_ADDOPTS", "")
        + f' -o "cache_dir={cache}" -o tmp_path_retention_policy=failed'
    ).strip()
    env.update(
        UV_LINK_MODE="copy",
        UV_CONCURRENT_DOWNLOADS="1",
        UV_CONCURRENT_BUILDS="1",
        PIP_REQUIRE_VIRTUALENV="true",
        UV_PYTHON_DOWNLOADS="never",
        UV_NO_PYTHON_DOWNLOADS="1",
    )
    return env


def _finish_scratch(root: Path, status: int) -> None:
    # pytest owns the contents. Never sweep temp, recursively delete files or follow links.
    try:
        paths.reject_links(root)
        if status == 0:
            for child in root.iterdir():
                if child.name.startswith("pytest-of-"):
                    paths.reject_links(child)
                    child.rmdir()
        root.rmdir()
    except (OSError, ValueError):
        print(f"Retained test scratch: {root}", file=sys.stderr)


ROOT = paths.REPO_ROOT
LOCK = ROOT / "config/runtime/local-cpu.txt"
SEALED = LOCK.with_name("env20261029f.pip-lock.txt")
STAMP = LOCK.with_suffix(".json")
PYTHON = "3.13.11"


def pins():
    result = {}
    for line in LOCK.read_text("utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        match = re.fullmatch(
            r"([\w.-]+)(?:===?([^;\s*]+)| @ git\+https://[^\s]+@([a-f0-9]{40}))", line
        )
        if not match:
            raise ValueError(f"Unpinned package in {LOCK.name}")
        name = re.sub("[-_.]+", "-", match[1]).lower()
        if name in result:
            raise ValueError(f"Duplicate package {name}")
        result[name] = match[2] or "git:" + match[3]
    if result.get("torch") != "2.12.0+cpu":
        raise ValueError("This lock must use the comparator's CPU wheel")
    return result


def contract():
    """Seal the three reviewed inputs. Never solve a different CUDA stack on Windows."""
    project = tomllib.loads((ROOT / "pyproject.toml").read_text("utf-8"))["project"]
    requirements = {
        key: project[key] for key in ("requires-python", "dependencies", "optional-dependencies")
    }
    inputs = {
        "requirements": json.dumps(requirements, sort_keys=True),
        LOCK.name: LOCK.read_text("utf-8"),
        SEALED.name: SEALED.read_text("utf-8"),
    }
    return {
        "python": PYTHON,
        "platform": "win32",
        "sha256": {k: hashlib.sha256(v.encode()).hexdigest() for k, v in inputs.items()},
        "packages": pins(),
    }


def validate_lock():
    if not STAMP.is_file() or json.loads(STAMP.read_text("utf-8")) != contract():
        raise SystemExit("Missing or stale Windows lock. Review the inputs before running lock.")


def installed():
    from importlib.metadata import distribution

    if sys.platform != "win32" or sys.version.split()[0] != PYTHON:
        raise SystemExit(f"Use Windows CPython {PYTHON}")
    if Path(sys.prefix) != locations()["UV_PROJECT_ENVIRONMENT"] or sys.prefix == sys.base_prefix:
        raise SystemExit("Interpreter does not belong to this checkout")
    for package, expected in pins().items():
        dist = distribution(package)
        if expected.startswith("git:"):
            direct = json.loads(dist.read_text("direct_url.json") or "{}")
            actual = "git:" + direct.get("vcs_info", {}).get("commit_id", "")
        else:
            actual = dist.version
        if actual != expected:
            raise SystemExit(f"{package} has {actual}, lock requires {expected}")


def sync(env):
    venv = Path(env["UV_PROJECT_ENVIRONMENT"])
    python = paths.checked_child(venv, "Scripts/python.exe")
    if not venv.exists():
        # Never repair or replace an occupied environment implicitly.
        subprocess.run(["uv", "venv", "--python", PYTHON, str(venv)], env=env, check=True)
        base = ["uv", "pip", "install", "--no-deps", "--python", str(python), "--link-mode", "copy"]
        subprocess.run(
            [
                *base,
                "--default-index",
                "https://download.pytorch.org/whl/cpu",
                "torch==" + pins()["torch"],
            ],
            env=env,
            check=True,
        )
        other = [
            line
            for line in LOCK.read_text("utf-8").splitlines()
            if line and not line.startswith(("#", "torch=="))
        ]
        subprocess.run([*base, *other], env=env, check=True)
    if not python.is_file():
        raise SystemExit("Incomplete environment. Inspect it and reconstruct separately.")
    env["PATH"] = str(python.parent) + os.pathsep + env["PATH"]
    env["VIRTUAL_ENV"] = str(venv)
    subprocess.run(
        [str(python), "-B", "-m", "src.utils.dev", "_verify"], cwd=ROOT, env=env, check=True
    )
    return str(python)


def run(command, env):
    if (
        not command
        or "--basetemp" in env["PYTEST_ADDOPTS"]
        or any(flag.split("=")[0] == "--basetemp" for flag in command)
    ):
        raise SystemExit(
            "Supply an executable and let pytest allocate its own temporary directory."
        )
    scratch = Path(tempfile.mkdtemp(prefix="pytest-", dir=env["TEMP"]))
    status = 1
    try:
        status = subprocess.call(
            command, env={**env, "PYTEST_DEBUG_TEMPROOT": str(scratch)}, cwd=ROOT
        )
        return status
    finally:
        _finish_scratch(scratch, status)


def main(args):
    if not args or args == ["paths"]:
        print(json.dumps({key: str(path) for key, path in locations().items()}, indent=2))
        return 0
    action, *options = args
    if action == "lock" and options in ([], ["--python", PYTHON]):
        STAMP.write_text(json.dumps(contract(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return 0
    validate_lock()
    if args == ["_verify"]:
        installed()
        return 0
    if action not in ("sync", "tree", "check", "run"):
        raise SystemExit("Use paths, lock, sync, tree, check or run.")
    if options[:2] == ["--extra", "dev"] and action in ("sync", "run"):
        options = options[2:]
    if options[:1] == ["--"] and action == "run":
        options = options[1:]
    if (action == "run") != bool(options):
        raise SystemExit("Only run takes a command. Both run and sync accept --extra dev.")
    if sys.platform != "win32":
        raise SystemExit("Use the existing sealed runtime on Linux.")
    env = environment()
    python = sync(env)
    if action == "run":
        if options[0] in ("python", "python.exe"):
            options[0] = python
        return run(options, env)
    if action == "tree":
        return run(["uv", "pip", "tree", "--python", python], env)
    status = run(["uv", "pip", "check", "--python", python], env)
    if status or action == "sync":
        return status
    for cmd in (
        ["pytest", "-q"],
        ["ruff", "check", "src", "tests", "scripts"],
        ["ruff", "format", "--check", "src", "tests", "scripts"],
    ):
        status = run([python, "-B", "-m", *cmd], env) or status
    return status


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
