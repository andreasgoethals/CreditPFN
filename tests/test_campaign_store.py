"""Closed studies can be inspected with no access to the original output or model files."""

import hashlib
import json
import os
import subprocess
from pathlib import Path

import pytest

from src.utils import campaign_launch as launch
from src.utils import campaign_store as campaign
from src.utils import paths, result_store
from src.utils.checkpoint_inventory import resolve_checkpoint


def put(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data if isinstance(data, bytes) else json.dumps(data).encode())


@pytest.fixture
def tiers(tmp_path, monkeypatch):
    for name in (
        "SLURM_JOB_ID",
        "CREDITPFN_REPORT_ONLY",
        "CREDITPFN_RELEASE_RUN",
        "CREDITPFN_PILOT_SET",
        "CREDITPFN_REQUIRE_STAGING",
    ):
        monkeypatch.delenv(name, raising=False)
    data = tmp_path / "data" / "CreditPFN"
    project = tmp_path / "project" / "CreditPFN"
    monkeypatch.setenv("CREDITPFN_OUTPUT_ROOT", str(data))
    monkeypatch.setenv("CREDITPFN_PROJECT_ROOT", str(project))
    monkeypatch.setenv("CREDITPFN_STAGING_ROOT", str(project))
    return data / "output", project / "output"


@pytest.mark.parametrize("group", paths.EXPERIMENTS)
def test_collect_all_experiments(tiers, group, tmp_path):
    data, project = tiers
    put(data / group / "logs/job.log", b"interrupted task")
    put(project / group / "results/a.csv", b"fold,status\n0,FAIL\n")
    put(project / "other-active-group/a.csv", b"not ours")
    put(data / "report.json", b"unchanged")
    result = campaign.collect(group, "wave1")
    root = Path(result["path"])
    assert root == project / "studies/cpt2/wave1"
    assert result["count"] == 2
    assert (data / "report.json").read_bytes() == b"unchanged"
    assert campaign.collect(group, "wave1") == result
    assert list(result_store.verify(root, expected=result["sha256"])["groups"]) == [group]
    restored = tmp_path / "restored"
    result_store.restore(root, restored, expected=result["sha256"], split_tiers=True)
    assert (restored / "data/output" / group / "logs/job.log").read_bytes() == b"interrupted task"
    assert (restored / "project/output" / group / "results/a.csv").read_bytes().endswith(b"FAIL\n")
    assert len(list(restored.rglob("*.csv"))) == 1
    with pytest.raises(FileExistsError):
        result_store.restore(root, restored, expected=result["sha256"], split_tiers=True)
    put(data / group / "logs/job.log", b"later")
    with pytest.raises(ValueError, match="Source differs"):
        campaign.collect(group, "wave1")


@pytest.mark.parametrize("competitor", [False, True])
def test_directory_publish_retries_indexer_contention_without_overwrite(
    tmp_path, monkeypatch, competitor
):
    original = Path.rename
    stage = tmp_path / "stage"
    target = tmp_path / "target"
    put(stage / "ready", b"all results")
    calls = []

    def blocked(self, dest):
        calls.append(dest)
        if len(calls) == 1:
            if competitor:
                put(dest / "winner", b"other release")
            exc = PermissionError("transient lock")
            exc.winerror = 5
            raise exc
        return original(self, dest)

    monkeypatch.setattr(Path, "rename", blocked)
    if competitor:
        with pytest.raises(FileExistsError):
            result_store._publish_directory(stage, target)
        assert (target / "winner").read_bytes() == b"other release"
        assert (stage / "ready").exists()
    else:
        result_store._publish_directory(stage, target)
        assert len(calls) == 2 and (target / "ready").read_bytes() == b"all results"


def test_failed_standalone_and_worker_boundary(tiers, monkeypatch):
    data, project = tiers
    put(data / "seed/logs/failed.log", b"fail")
    monkeypatch.setenv("CREDITPFN_EXPERIMENT", "seed")
    monkeypatch.setenv("SLURM_JOB_ID", "999")
    assert campaign.finish(1) == 1
    assert not project.exists()
    monkeypatch.delenv("SLURM_JOB_ID")
    with campaign.group_lock("seed", writer=True), pytest.raises(OSError):
        campaign.collect("seed")
    assert campaign.finish(1) == 1
    [manifest] = project.rglob("snapshot.json")
    assert result_store.verify(manifest.parent)["groups"]["seed"]["count"] == 1
    monkeypatch.setenv("CREDITPFN_REPORT_ONLY", "1")
    with pytest.raises(RuntimeError, match="Report kernels"):
        campaign.collect("seed")


def test_finish_does_not_publish_unrelated_or_empty_groups(tiers, monkeypatch, capsys):
    data, project = tiers
    put(data / "general/logs/other.log", b"earlier")
    monkeypatch.delenv("CREDITPFN_EXPERIMENT", raising=False)
    assert campaign.finish(1) == 1
    (data / "seed/logs").mkdir(parents=True)
    assert campaign.finish(75, group="seed") == 75
    assert not project.exists()
    put(data / "seed/logs/actual.log", b"interrupted")
    put(project / "seed/logs/actual.log", b"collision")
    assert campaign.finish(75, group="seed") == 75
    assert "worker status 75" in capsys.readouterr().err
    with pytest.raises(ValueError, match="Duplicate record"):
        campaign.finish(0, group="seed")


def test_selected_reports_use_one_snapshot_across_tiers(tiers):
    data, project = tiers
    put(data / "seed/manifests/ok.json", {"ok": True})
    key = project / "seed/results/a.csv"
    put(key, b"saved")
    root = result_store.publish(data, data / "studies", "cpt2", "both", project=project)
    result_store.select(root)
    key.write_bytes(b"loose, unrelated")
    reader = result_store.ReportFiles("seed", paths.results_dir(experiment="seed"))
    assert list(reader.files("*.csv")) == [key] and reader.read(key) == b"saved"
    with pytest.raises(ValueError, match="mix output roots"):
        result_store.ReportFiles("seed", project / "seed" / ".." / "other")


def test_collector_log_never_locks_general_and_eval_requires_release(tiers):
    from tests.test_eval_control_sharing import bash_path

    data, _ = tiers
    env = dict(
        os.environ,
        CREDITPFN_EXPERIMENT="general",
        SLURM_JOB_ID="123",
        SLURM_RESTART_COUNT="0",
        SLURM_ARRAY_TASK_ID="0",
        SLURM_SUBMIT_DIR=str(paths.REPO_ROOT),
        CREDITPFN_RUNTIME_VERSION="test",
    )
    for name in ("CREDITPFN_CONFIG", "CREDITPFN_RELEASE_RUN", "CREDITPFN_OWNED_CACHE"):
        env.pop(name, None)
    command = "set -eu; source scripts/slurm/_job_log.sh; start_job_log collect; echo collected"
    subprocess.run([bash_path(), "-c", command], cwd=paths.REPO_ROOT, env=env, check=True)
    assert not (data / "general").exists()
    assert not (data / "studies/.locks/general.lock").exists()
    assert "collected" in (data / "studies/.collect/logs/collect_123_r0.log").read_text()
    job = subprocess.run(
        [bash_path(), "scripts/slurm/campaign_eval_gpu.slurm", "context"],
        cwd=paths.REPO_ROOT,
        env=env,
    )
    assert job.returncode == 2
    [log] = (data / "context/logs").glob("*.log")
    assert "Missing release" in log.read_text()


def test_archive_is_history_and_never_permission(tiers, tmp_path):
    from src.utils.pilot_gate import require

    data, project = tiers
    run = "b" * 32
    pilot = data / "experiment0/manifests/pilots"
    e8 = "update_size_anchoring"
    ledger = data / e8 / "manifests"
    identity = {"code": "old"}
    put(pilot / "active.json", {"run": run})
    info = {"run": run, "identity": identity}
    put(pilot / "runs" / run / "request.json", info)
    put(pilot / "runs" / run / "summary.json", {**info, "passed": True})
    put(
        ledger / "submission.json",
        {"experiment0_identity": identity, "submitted": {"a": {}, "b": {}}},
    )
    key = f"cpt2_{e8}_a0_s00_lgd"
    trace = key + "_model"
    put(
        ledger / f"{key}.csv",
        f"status,track,final_ckpt_path\nOK,lgd,/old/{trace}.ckpt\nFAIL,lgd,\n".encode(),
    )
    put(project / e8 / "training/lgd" / f"{trace}.csv", b"step,loss\n0,0.5")
    root = result_store.publish(data, tmp_path / "closed", "cpt2", "pause", project=project)
    digest = hashlib.sha256((root / "snapshot.json").read_bytes()).hexdigest()
    data.rename(data.with_name("detached"))
    project.rename(project.with_name("detached"))
    report = campaign.history(root, digest)
    assert report["submitted_configs"] == 2
    assert report["training_rows"] == {"OK": 1, "FAIL": 1}
    assert len(report["successful_training_traces"]) == 1
    assert not report["authorizes_launch"]
    with pytest.raises(RuntimeError, match="has not passed"):
        require(pilot)
    with pytest.raises(ValueError, match="changed"):
        campaign.history(root, "0" * 64)
    result_store.restore(root, tmp_path / "fresh", expected=digest, split_tiers=True)


def test_checkpoint_collision_never_adopts_earlier_release(tiers, monkeypatch):
    rel = "checkpoints/trained/seed/lgd/cpt2_seed_a0_s00_lgd_example.ckpt"
    old = paths.resolve_staging_path(rel)
    put(old, b"old")
    release = "d" * 32
    monkeypatch.setenv("CREDITPFN_RELEASE_RUN", release)
    current = paths.resolve_staging_path(rel)
    assert current != old and release in current.parts
    assert resolve_checkpoint(str(current), "lgd") == (None, {})
    with pytest.raises(ValueError, match="outside"):
        resolve_checkpoint(str(old), "lgd")
    put(current, b"new")
    assert resolve_checkpoint(str(current), "lgd")[0].read_bytes() == b"new"
    assert old.read_bytes() == b"old"
    monkeypatch.setenv("CREDITPFN_RELEASE_RUN", "../legacy")
    with pytest.raises(ValueError, match="release"):
        paths.resolve_staging_path(rel)


def test_collection_dependencies_are_scoped(monkeypatch):
    calls = []
    monkeypatch.setattr(launch, "_sbatch", lambda args, env: calls.append((args, env)) or "77")
    monkeypatch.setenv("SLURM_JOB_ID", "10")
    monkeypatch.setenv("SLURM_RESTART_COUNT", "0")
    state = {
        "submitted": {"lgd": {"cost": 99, "train": ["11"], "evaluation": ["12"]}},
        "classical": {"pd": ["13"]},
        "matched_context": {"submitted": {"0-3": "14"}},
    }
    jobs = launch._wave_jobs(state)
    launch._queue_collection("episode_size", jobs, {})
    launch._queue_collection("context", set(), {})
    assert len(calls) == 1
    assert calls[0][0] == [
        "--dependency=afterany:10:11:12:13:14",
        "scripts/slurm/collect_results.slurm",
        "episode_size",
        "episode_size-10-r0",
    ]
    assert calls[0][1]["CREDITPFN_USE_SCRATCH"] == "0"


def test_real_e8_grid_fresh_receipt_and_one_collector(tiers, monkeypatch):
    monkeypatch.setenv("SLURM_JOB_ID", "21")
    monkeypatch.setenv("CREDITPFN_RUNTIME_VERSION", "tested")
    monkeypatch.setattr(launch, "prepare", lambda folder: [])
    monkeypatch.setattr(launch, "config_cost", lambda path: 40)
    monkeypatch.setattr(
        launch, "require_experiment0", lambda: {"run": "e" * 32, "identity": {"x": 1}}
    )
    calls = []
    monkeypatch.setattr(launch, "_sbatch", lambda args, env: calls.append(args) or "27")
    monkeypatch.setattr(
        launch,
        "_run_launcher",
        lambda path, env: "Submitted train array 22 on mindwell\n23;mindwell\n",
    )
    state = launch.submit_experiment("E8", budget=721, queued=lambda: 0, collect=True)
    assert len(state["submitted"]) == 18
    assert state["release_run"] == "e" * 32
    assert calls[0][0] == "--dependency=afterany:21:22:23"
    launch.submit_experiment("E8", budget=721, queued=lambda: 0, collect=True)
    assert len(calls) == 1
    state.pop("release_run")
    put(launch._receipt("update_size_anchoring"), state)
    with pytest.raises(RuntimeError, match="unverified"):
        launch.submit_experiment("E8", queued=lambda: 0, collect=True)


@pytest.mark.parametrize("collector_fails", [False, True])
def test_partial_wave_includes_observed_jobs_and_preserves_error(
    tiers, monkeypatch, collector_fails
):
    monkeypatch.setenv("SLURM_JOB_ID", "21")
    monkeypatch.setenv("CREDITPFN_RUNTIME_VERSION", "tested")
    monkeypatch.setattr(launch, "prepare", lambda folder: [])
    monkeypatch.setattr(launch, "config_cost", lambda path: 40)
    monkeypatch.setattr(
        launch, "require_experiment0", lambda: {"run": "e" * 32, "identity": {"x": 1}}
    )
    calls = []

    def launcher(path, env):
        if not calls:
            calls.append(path)
            return "Submitted train array 22 on mindwell\n23;mindwell\n"
        raise launch.UncertainSubmission("timed out", "Submitted train array 24 on mindwell\n")

    def collector(args, env):
        calls.append(args)
        if collector_fails:
            raise RuntimeError("collector also failed")
        return "25"

    monkeypatch.setattr(launch, "_run_launcher", launcher)
    monkeypatch.setattr(launch, "_sbatch", collector)
    with pytest.raises(launch.UncertainSubmission, match="timed out"):
        launch.submit_experiment("E8", queued=lambda: 0, collect=True)
    assert calls[-1][0] == "--dependency=afterany:21:22:23:24"
    state = json.loads(launch._receipt("update_size_anchoring").read_text())
    assert len(state["submitted"]) == 1 and len(state["uncertain"]) == 1
    assert launch._wave_jobs(
        {"pilots": {"a": ["31"]}, "benchmark": {"a": ["32"]}, "summary": "33", "recovery": "34"}
    ) == {"31", "32", "33", "34"}
