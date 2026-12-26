"""Offline Windows launcher checks, separate from the Slurm pilot suite."""

import sys
from pathlib import Path

import pytest

from src import workstation
from src.utils import dev, workspace


def test_real_windows_lock_agrees_with_shared_science():
    workstation.check_inputs()


@pytest.mark.parametrize(
    "spec",
    [
        "numpy===0.1",
        "nvidia-ml-py===0.1",
        "torch===0.1",
        "jaraco-context===1.2",
        "tabpfn @ git+https://example.org/other@" + dev.pins()["tabpfn"][4:],
    ],
)
def test_shared_pin_or_source_drift_fails(spec):
    with pytest.raises(ValueError, match="accepted pin"):
        workstation.compare_locks(dev.LOCK.read_text("utf-8"), spec)


def test_cpu_platform_boundary():
    sealed = "torch===2.12.0\ntriton===1\nnvidia-cublas===1\njaraco-context===0.0.0"
    local = "torch==2.12.0+cpu"
    workstation.compare_locks(local, sealed)
    with pytest.raises(ValueError, match="accelerator"):
        workstation.compare_locks(local + "\nnvidia-cublas===1", sealed)


@pytest.fixture
def registered(tmp_path, monkeypatch):
    repo = tmp_path / "CreditPFN"
    repo.mkdir()
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(workspace, "REPO_ROOT", repo)
    monkeypatch.delenv("PROJECT_WORK_DIR", raising=False)
    monkeypatch.delenv("PROJECT_RUN_DIR", raising=False)
    return workspace.work_dir(claim=True)


def test_managed_scratch_routes_only_temporary_outputs(registered, monkeypatch):
    before = workstation.routes()
    scratch = registered / "agents/codex/run-1234/scratch"
    scratch.mkdir(parents=True)
    monkeypatch.setenv("PROJECT_RUN_DIR", str(scratch))
    after = workstation.routes()
    assert before["PAPER_BUILD_DIR"] == registered / "build/paper"
    assert after["PAPER_BUILD_DIR"] == scratch / "build/paper"
    assert after["TEMP"] == after["TMP"] == after["TMPDIR"] == scratch
    for key in ("UV_PROJECT_ENVIRONMENT", "UV_CACHE_DIR", "PROJECT_WORK_DIR"):
        assert before[key] == after[key]


@pytest.mark.parametrize(
    "relative", ["temp", "agents/codex/fake/scratch", "agents/x/run-a/scratch"]
)
def test_unmanaged_run_fails(registered, monkeypatch, relative):
    path = registered / relative
    path.mkdir(parents=True)
    monkeypatch.setenv("PROJECT_RUN_DIR", str(path))
    with pytest.raises(ValueError, match="PROJECT_RUN_DIR"):
        workstation.routes()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows CPU launcher")
def test_verify_never_creates_a_missing_environment(registered, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["src.workstation", "verify"])
    with pytest.raises(SystemExit, match="No complete"):
        workstation.main()
    assert not (registered / ".venv").exists()
