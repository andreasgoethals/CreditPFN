"""The local CPU comparator must never silently become another environment."""

import json
from pathlib import Path

import pytest

from src.utils import dev, workspace


def test_private_workspace_is_owned_and_paths_do_not_claim(tmp_path, monkeypatch):
    work = tmp_path / "checkout-a"
    monkeypatch.setenv("PROJECT_WORK_DIR", str(work))
    routes = dev.locations()
    assert not work.exists()
    assert routes["UV_PROJECT_ENVIRONMENT"] == work / ".venv"
    assert routes["TEMP"] == work / "temp"
    assert routes["UV_CACHE_DIR"].parts[-3:] == ("_Shared", "Package Cache", "uv")
    monkeypatch.setenv("VIRTUAL_ENV", "other")
    env = dev.environment()
    assert env["UV_LINK_MODE"] == "copy"
    assert "VIRTUAL_ENV" not in env
    marker = work / ".project-root"
    assert Path(marker.read_text().strip()) == workspace.REPO_ROOT
    marker.write_text(str(tmp_path / "checkout-b"))
    with pytest.raises(ValueError, match="another checkout"):
        dev.environment()


def test_refuse_unowned_workspace(tmp_path, monkeypatch):
    monkeypatch.setenv("PROJECT_WORK_DIR", str(tmp_path))
    (tmp_path / "someone-else").touch()
    with pytest.raises(ValueError, match="unmanaged"):
        dev.environment()


def test_missing_or_changed_lock_never_starts_uv(tmp_path, monkeypatch):
    stamp = tmp_path / "local-cpu.json"
    monkeypatch.setattr(dev, "STAMP", stamp)
    for args in (["run", "python"], ["sync", "--extra", "dev"], ["check"], ["tree"]):
        with pytest.raises(SystemExit, match="stale"):
            dev.main(args)
    info = dev.contract()
    info["python"] = "3.12.0"
    stamp.write_text(json.dumps(info))
    with pytest.raises(SystemExit, match="stale"):
        dev.main(["tree"])


def test_current_lock_distinguishes_cpu_and_gpu():
    dev.validate_lock()
    pins = dev.pins()
    assert pins["torch"] == "2.12.0+cpu"
    assert pins["tabpfn"].startswith("git:")
    assert pins["tabpfn"][4:] in dev.SEALED.read_text(encoding="utf-8")
    assert pins["tabicl"] == "2.1.1"
