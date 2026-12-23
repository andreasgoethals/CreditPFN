"""The local CPU comparator must never silently become another environment."""

import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from src.utils import dev, workspace


@pytest.fixture(autouse=True)
def isolated_home(tmp_path, monkeypatch, bare_storage_env):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(workspace, "REPO_ROOT", tmp_path / "Main")
    monkeypatch.delenv("PROJECT_WORK_DIR", raising=False)


@pytest.mark.parametrize("kind", ["linked", "build", "clone"])
def test_secondary_checkout_routes_like_project_uv(tmp_path, monkeypatch, kind):
    if kind in {"linked", "clone"} and not shutil.which("git"):
        pytest.skip("Git metadata tests require a Git client")
    base = tmp_path / "Project Work"
    main = tmp_path / "Main"
    main.mkdir()
    parent = base / main.name
    parent.mkdir(parents=True)
    if kind == "linked":
        repo = tmp_path / "Linked"

        def git(*args):
            subprocess.run(["git", "-C", str(main), *args], check=True)

        git("init", "--quiet")
        git(
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.invalid",
            "-c",
            "commit.gpgSign=false",
            "commit",
            "--allow-empty",
            "-m",
            "fixture",
        )
        git("worktree", "add", "--detach", str(repo))
    elif kind == "clone":
        repo = tmp_path / "Copy"
        for directory in (main, repo):
            subprocess.run(["git", "init", "--quiet", str(directory)], check=True)
            subprocess.run(
                ["git", "-C", str(directory), "remote", "add", "origin", str(tmp_path / "origin")],
                check=True,
            )
    else:
        repo = parent / "build" / "Smoke"
        repo.mkdir(parents=True)
    monkeypatch.setattr(workspace, "REPO_ROOT", repo)
    if kind != "clone":
        with pytest.raises(ValueError, match="Register the main checkout"):
            dev.locations()
    if kind == "clone":
        parent = base / "CreditPFN"
        parent.mkdir()
    (parent / ".project-root").write_text(str(main), encoding="utf-8")
    key = hashlib.sha256(os.path.normcase(str(repo)).encode()).hexdigest()[:12]
    target = parent / "checkouts" / key
    assert workspace._checkout_location(base) == (target, parent)
    assert not target.exists()
    monkeypatch.setenv("PROJECT_WORK_DIR", str(parent))
    with pytest.raises(ValueError, match="secondary checkout"):
        dev.environment()
    monkeypatch.setenv("PROJECT_WORK_DIR", str(target))
    assert dev.environment()["UV_PROJECT_ENVIRONMENT"] == str(target / ".venv")
    assert Path((target / ".project-root").read_text("utf-8").strip()) == repo
    with pytest.raises(ValueError, match="registered work directory"):
        monkeypatch.setenv("PROJECT_WORK_DIR", str(tmp_path / "Unrelated"))
        dev.locations()
    monkeypatch.delenv("PROJECT_WORK_DIR")
    legacy = base / repo.name
    legacy.mkdir()
    (legacy / ".project-root").write_text(str(repo), encoding="utf-8")
    with pytest.raises(ValueError, match="top-level"):
        dev.locations()
    if kind == "linked":
        (parent / ".project-root").write_text(str(tmp_path), encoding="utf-8")
        with pytest.raises(ValueError, match="Register the main checkout"):
            dev.locations()


def test_ownership_marker_must_be_private(tmp_path, monkeypatch):
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.setenv("PROJECT_WORK_DIR", str(work))
    marker = work / ".project-root"
    marker.write_text(str(workspace.REPO_ROOT), encoding="utf-8")
    try:
        os.link(marker, tmp_path / "other-marker")
    except OSError:
        pytest.skip("File system has no hard links")
    with pytest.raises(ValueError, match="ownership marker"):
        dev.locations()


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
    work = tmp_path / "occupied"
    work.mkdir()
    monkeypatch.setenv("PROJECT_WORK_DIR", str(work))
    (work / "someone-else").touch()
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
