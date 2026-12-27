import errno
import json
import os
import tempfile

import pytest

from src.utils import job_cache


@pytest.fixture
def cache_environment(tmp_path, monkeypatch):
    for key in (
        "SLURM_JOB_ID",
        "CREDITPFN_OWNED_CACHE",
        "VSC_HOME",
        "VSC_DATA",
        "VSC_PROJECT_ROOT",
        "CREDITPFN_PROJECT_ROOT",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    for name in ("node", "gpfs", "lustre"):
        (tmp_path / name).mkdir()
    monkeypatch.setenv("VSC_SCRATCH_LUSTRE1", str(tmp_path / "lustre"))
    for key, value in dict(
        SLURM_JOB_ID="123",
        SLURM_RESTART_COUNT="0",
        SLURM_CLUSTER_NAME="mindwell",
        VSC_SCRATCH_NODE=str(tmp_path / "node"),
        VSC_SCRATCH_GPFS1=str(tmp_path / "gpfs"),
    ).items():
        monkeypatch.setenv(key, value)
    monkeypatch.delenv("CREDITPFN_CACHE_ROOT", raising=False)
    return tmp_path


def test_cache_uses_node_local_and_cleans_only_its_owner(cache_environment, monkeypatch):
    cache = job_cache.create()
    assert cache.is_relative_to(cache_environment / "node")
    (cache / "nv/kernel").write_bytes(b"regenerable")
    if os.name == "posix":
        assert cache.stat().st_mode & 0o777 == 0o700
    assert job_cache.create() != cache
    monkeypatch.setenv("CREDITPFN_CACHE_ROOT", str(cache))
    assert job_cache.create() == cache
    monkeypatch.delenv("CREDITPFN_CACHE_ROOT")
    monkeypatch.setenv("SLURM_JOB_ID", "124")
    peer = job_cache.create()
    with pytest.raises(ValueError, match="ownership"):
        job_cache.clean(cache)
    monkeypatch.setenv("SLURM_JOB_ID", "123")
    job_cache.clean(cache)
    assert not cache.exists() and peer.is_dir()


def test_restarts_get_separate_caches_and_unknown_directories_are_not_claimed(
    cache_environment, monkeypatch
):
    first = job_cache.create()
    monkeypatch.setenv("SLURM_RESTART_COUNT", "1")
    second = job_cache.create()
    assert first != second and first.is_dir()
    unknown = cache_environment / "node/unknown"
    unknown.mkdir()
    (unknown / "keep").write_text("important")
    monkeypatch.setenv("CREDITPFN_CACHE_ROOT", str(unknown))
    with pytest.raises(ValueError, match="ownership"):
        job_cache.create()
    assert (unknown / "keep").read_text() == "important"


def test_cache_fails_closed_outside_scratch(cache_environment, monkeypatch):
    monkeypatch.setenv("CREDITPFN_CACHE_ROOT", str(cache_environment / "project"))
    with pytest.raises(ValueError, match="approved scratch"):
        job_cache.create()
    with pytest.raises(ValueError, match="approved scratch"):
        job_cache.clean(cache_environment / "node")
    assert not (cache_environment / "project").exists()


@pytest.mark.parametrize("cluster,native", [("mindwell", "gpfs"), ("wice", "lustre")])
@pytest.mark.parametrize("reason", [errno.EACCES, errno.EROFS, errno.ENOSPC])
def test_native_fallback_is_owned_when_node_local_is_unavailable(
    cache_environment, monkeypatch, cluster, native, reason
):
    monkeypatch.setenv("SLURM_CLUSTER_NAME", cluster)
    original = tempfile.mkdtemp

    def mkdtemp(**kwargs):
        if kwargs["dir"] == cache_environment / "node":
            raise OSError(reason, "fixture node unavailable")
        return original(**kwargs)

    monkeypatch.setattr(tempfile, "mkdtemp", mkdtemp)
    cache = job_cache.create()
    assert cache.is_relative_to(cache_environment / native)
    assert json.loads((cache / job_cache.MARKER).read_text())["job"] == "123"


@pytest.mark.parametrize(
    "protected", ["HOME", "VSC_HOME", "VSC_DATA", "VSC_PROJECT_ROOT", "CREDITPFN_PROJECT_ROOT"]
)
def test_protected_roots_and_wrong_fabric_are_never_used(cache_environment, monkeypatch, protected):
    monkeypatch.setenv(protected, str(cache_environment / "node"))
    monkeypatch.setenv("VSC_SCRATCH_GPFS1", str(cache_environment / "absent"))
    with pytest.raises(RuntimeError, match="native scratch"):
        job_cache.create()
    assert not (cache_environment / "absent").exists()
    assert not list((cache_environment / "node").iterdir())
    assert not list((cache_environment / "lustre").iterdir())


def test_verify_rejects_misdirection_and_invisible_mounts(cache_environment, monkeypatch):
    path = job_cache.create()
    for name, relative in job_cache.CACHES.items():
        monkeypatch.setenv(name, (path / relative).as_posix())
    job_cache.verify(path)
    for name in job_cache.CACHES:
        with monkeypatch.context() as change:
            change.setenv(name, str(cache_environment / "home"))
            with pytest.raises(ValueError, match=name):
                job_cache.verify(path)
    (path / job_cache.MARKER).unlink()
    with pytest.raises(ValueError, match="marker"):
        job_cache.verify(path)
