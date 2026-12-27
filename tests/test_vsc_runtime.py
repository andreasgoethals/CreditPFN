"""Operational regressions, using fake Slurm allocations and temporary storage."""
import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest


def test_batch_headers_follow_leuven_submission_requirements():
    """Bash syntax checks alone cannot catch missing Slurm/site options."""
    for path in Path("scripts/slurm").glob("*.slurm"):
        lines = path.read_text(encoding="utf-8").splitlines()
        assert lines[0] == "#!/bin/bash -l", path
        directives = []
        for line in lines[1:]:
            if line.strip() and not line.startswith("#"):
                break
            if line.startswith("#SBATCH "):
                directives.extend(shlex.split(line[len("#SBATCH "):]))
        opts = dict(item.split("=", 1) for item in directives if "=" in item)
        for key in ("--clusters", "--partition", "--account", "--time"):
            assert opts.get(key), (path, key)
        if opts["--partition"].startswith("gpu"):
            assert opts.get("--gpus-per-node") == "1", path
            cores, memory = {
                ("mindwell", "gpu_b200"): (24, 194400),
                ("wice", "gpu_a100"): (18, 126000),
                ("wice", "gpu_h100"): (16, 187200),
            }[opts["--clusters"], opts["--partition"]]
            assert int(opts["--cpus-per-task"]) <= cores, path
            if "--mem" in opts:  # Omission uses the verified partition memory per allocated CPU.
                assert int(opts["--mem"].removesuffix("G")) * 1024 <= memory, path
        # All compute runs on Mindwell; vsc-library guides/SLURM.md: memory follows the
        # per-core default, so --mem is not combined with --cpus-per-task. data.slurm keeps
        # its documented, measured 64 GB margin.
        assert opts["--clusters"] == "mindwell", path
        assert opts["--partition"] in ("batch_graniterapids", "gpu_b200"), path
        if path.name != "data.slurm":
            assert not ("--mem" in opts and "--cpus-per-task" in opts), path


def test_every_requeue_names_its_cluster_and_is_bounded():
    for path in Path("scripts/slurm").glob("*"):
        text = path.read_text(encoding="utf-8")
        for line in text.splitlines():
            if "scontrol" in line and "requeue" in line:
                assert '--clusters="${SLURM_CLUSTER_NAME:?}"' in line, (path, line)
        if "scontrol" in text and "requeue" in text:
            assert "CREDITPFN_MAX_REQUEUES:-20" in text, path


def test_evaluation_waits_for_successful_training():
    text = Path("scripts/slurm/run_experiment.sh").read_text(encoding="utf-8")
    assert 'DEP=(--dependency="afterok:${DEP_JOBS[$k]}" --kill-on-invalid-dep=yes)' in text
    assert "dependency=\"afterany" not in text
    assert "${EVAL_DEST:-wice" not in text


@pytest.mark.parametrize("requested,expected", [(None, 2), (-1, 2), (0, 2), (9, 2), (1, 1)])
def test_boosting_threads_obey_the_task_allocation(monkeypatch, requested, expected):
    from src.model.boosting import CatBoostModel, XGBoostModel
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "2")
    for cls, key in ((XGBoostModel, "n_jobs"), (CatBoostModel, "thread_count")):
        params = {} if requested is None else {key: requested}
        model = cls(task_type="classification", params=params)
        assert model._params[key] == expected


def test_catboost_pool_and_prediction_do_not_default_back_to_all_cores(monkeypatch):
    from src.model.boosting import CatBoostModel
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "2")
    calls = []
    def record(*args, **kwargs):
        calls.append(kwargs["thread_count"])
        return np.ones((2, 2))
    monkeypatch.setitem(sys.modules, "catboost", NS(Pool=record))
    model = CatBoostModel(task_type="classification")
    model._model = NS(predict=record, predict_proba=record)
    model.predict(np.ones((2, 2)))
    model.predict_proba(np.ones((2, 2)))
    assert calls == [2, 2, 2, 2]


def test_training_native_pools_leave_room_for_workers(monkeypatch):
    import torch
    from threadpoolctl import threadpool_info, threadpool_limits

    from src.utils.cpu import configure_training_threads
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "2")
    previous = torch.get_num_threads()
    try:
        with threadpool_limits(limits=None):
            assert configure_training_threads(workers=1) == 1
            assert torch.get_num_threads() == 1
            assert all(p["num_threads"] <= 1 for p in threadpool_info())
    finally:
        torch.set_num_threads(previous)


def test_worker_budget_respects_a_narrower_cpu_affinity(monkeypatch):
    from src.train.loop import _resolve_dataloader_workers
    from src.utils.cpu import allocated_cpus
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "24")
    monkeypatch.delenv("CREDITPFN_DATALOADER_WORKERS", raising=False)
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: {2, 3}, raising=False)
    assert allocated_cpus() == 2
    assert _resolve_dataloader_workers(NS(train=NS(dataloader_workers=4))) == 1


@pytest.mark.parametrize("cluster,site", [("mindwell", "gpfs"), ("wice", "lustre")])
def test_job_setup_replaces_inherited_threads_and_uses_cluster_local_inputs(tmp_path, cluster, site):
    bash = shutil.which("bash") or str(Path(os.environ.get("LOCALAPPDATA", "")) /
                                       "Programs/Git/bin/bash.exe")
    if not Path(bash).is_file():
        pytest.skip("Bash required")
    fake = tmp_path / "conda"
    (fake / "bin").mkdir(parents=True)
    hook = fake / "etc/profile.d/conda.sh"
    hook.parent.mkdir(parents=True)
    python = fake / "bin/python"
    python.write_text('''#!/usr/bin/env bash
if [[ "$1" == -IBS ]]; then exec "$CREDITPFN_SYSTEM_PYTHON" "$@"; fi
[[ "$CUDA_CACHE_PATH" == "$CREDITPFN_OWNED_CACHE/nv" && "$TRITON_CACHE_DIR" == "$CREDITPFN_OWNED_CACHE/triton" ]] || exit 74
if [[ "$*" == *--resolve* ]]; then echo "${@: -1}"; fi
''', encoding="utf-8", newline="\n")
    python.chmod(0o755)
    activator = Path("scripts/slurm/_activate_env.sh").resolve()
    # Source our fake Conda hook, so no installed environment is activated.
    script = '''set -euo pipefail
FAKE_PREFIX="$(cd "$FAKE_PREFIX" && pwd)"
source "$2"
source "$1"
printf '%s\\n' "$OMP_NUM_THREADS" "$MKL_NUM_THREADS" "$OPENBLAS_NUM_THREADS" "$CREDITPFN_DATA_ROOT"
'''
    env = dict(os.environ, FAKE_PREFIX=fake.as_posix(), CONDA_EXE="", VIRTUAL_ENV="",
        CREDITPFN_LEGACY_RUNTIME_COMPARISON="1", CREDITPFN_RUNTIME_VERSION="",
        VSC_DATA=(tmp_path / "data").as_posix(), CREDITPFN_CACHE_ROOT="", SLURM_JOB_ID="123",
        VSC_SCRATCH_NODE=tmp_path.as_posix(), CREDITPFN_SYSTEM_PYTHON=sys.executable,
        HOME=(tmp_path / "home").as_posix(),
        CREDITPFN_USE_SCRATCH="1", SLURM_CPUS_PER_TASK="2", SLURM_CLUSTER_NAME=cluster,
        OMP_NUM_THREADS="96", MKL_NUM_THREADS="96", OPENBLAS_NUM_THREADS="96",
        VSC_SCRATCH_GPFS1=(tmp_path / "gpfs").as_posix(),
        VSC_SCRATCH_LUSTRE1=(tmp_path / "lustre").as_posix(), CREDITPFN_INPUT_POINTER="")
    # The activator finds conda on PATH and requests its hook. Return the hook
    # from the fake function, while subsequent activation sets the fake prefix.
    hook.write_text('''conda() {
    if [[ "$*" == 'shell.bash hook' ]]; then echo 'conda() { export CONDA_PREFIX="$FAKE_PREFIX" CUDA_CACHE_PATH="$HOME" TRITON_CACHE_DIR="$HOME"; }';
    else export CONDA_PREFIX="$FAKE_PREFIX"; fi
}
''', encoding="utf-8", newline="\n")
    result = subprocess.run([bash, "--noprofile", "--norc", "-c", script, "test",
        activator.as_posix(), hook.as_posix()], env=env, capture_output=True, text=True, timeout=20)
    assert result.returncode == 0, result.stderr
    assert "Verified private caches" in result.stdout
    assert result.stdout.splitlines()[-4:] == ["2", "2", "2",
        (tmp_path / site / "CreditPFN/ACTIVE_INPUTS.json").as_posix()]


@pytest.mark.parametrize("version,comparison,message", [
    ("", "", "refusing implicit Conda fallback"),
    ("", "yes", "refusing implicit Conda fallback"),
    ("recorded1", "1", "Cannot select both"),
])
def test_runtime_activation_fails_before_creating_caches_for_ambiguous_selection(
        tmp_path, version, comparison, message):
    from tests.test_eval_control_sharing import bash_path
    activator = Path("scripts/slurm/_activate_env.sh").resolve()
    cache = tmp_path / "cache"
    env = dict(os.environ, CREDITPFN_RUNTIME_VERSION=version,
               CREDITPFN_LEGACY_RUNTIME_COMPARISON=comparison,
               CREDITPFN_CACHE_ROOT=cache.as_posix())
    result = subprocess.run([bash_path(), "--noprofile", "--norc", "-c", 'source "$1"',
                             "test", activator.as_posix()], env=env,
                            capture_output=True, text=True, timeout=20)
    assert result.returncode == 2
    assert message in result.stderr
    assert not cache.exists()


def test_explicit_runtime_uses_container_branch_without_conda(tmp_path):
    from tests.test_eval_control_sharing import bash_path
    activator = Path("scripts/slurm/_activate_env.sh").resolve()
    scripts = tmp_path / "scripts/slurm"
    scripts.mkdir(parents=True)
    (scripts / "_activate_runtime.sh").write_text(
        "printf 'SEALED_BRANCH\\n'\npython() { :; }\n", encoding="utf-8", newline="\n")
    env = dict(os.environ, CREDITPFN_RUNTIME_VERSION="recorded1",
               CREDITPFN_SYSTEM_PYTHON=sys.executable,
               VSC_SCRATCH_NODE=tmp_path.as_posix(),
               CREDITPFN_LEGACY_RUNTIME_COMPARISON="", CREDITPFN_USE_SCRATCH="0",
               SLURM_JOB_ID="123", SLURM_CLUSTER_NAME="mindwell", SLURM_CPUS_PER_TASK="2",
               CREDITPFN_CACHE_ROOT="", HOME=(tmp_path / "home").as_posix(),
               VSC_SCRATCH_GPFS1=(tmp_path / "scratch").as_posix(), VIRTUAL_ENV="")
    result = subprocess.run([bash_path(), "--noprofile", "--norc", "-c",
        'conda() { echo UNEXPECTED_CONDA >&2; return 77; }; source "$1"',
        "test", activator.as_posix()], cwd=tmp_path, env=env,
        capture_output=True, text=True, timeout=20)
    assert result.returncode == 0, result.stderr
    assert "SEALED_BRANCH" in result.stdout
    assert "UNEXPECTED_CONDA" not in result.stderr


@pytest.mark.parametrize("drop", ["", "CUDA_CACHE_PATH", "TRITON_CACHE_DIR", "CONDA_PREFIX"])
def test_container_checks_injected_paths_before_acceptance_and_imports(tmp_path, drop):
    """Run the actual activation scripts with an offline clean-environment wrapper."""
    from tests.test_eval_control_sharing import bash_path

    scripts = tmp_path / "scripts/slurm"
    scripts.mkdir(parents=True)
    shutil.copy("scripts/slurm/_activate_runtime.sh", scripts)
    utils = tmp_path / "src/utils"
    utils.mkdir(parents=True)
    (utils / "runtime_cache.py").write_text('print("runtime")\n')
    binary = tmp_path / "runtime/bin/python"
    binary.parent.mkdir(parents=True)
    binary.write_text('''#!/usr/bin/env bash
set -eu
if [[ "$1" == -IBS ]]; then
    [[ ",$APPTAINER_BINDPATH," == *,"$CREDITPFN_OWNED_CACHE",* ]] || exit 73
    [[ "$APPTAINERENV_CONDA_ENVS_PATH" == /LOCAL_TYKKY_test/miniforge/envs ]] || exit 74
    [[ "$SINGULARITYENV_CONDA_ENVS_PATH" == "$APPTAINERENV_CONDA_ENVS_PATH" ]] || exit 75
    # Discard every ordinary variable. Only explicit injection survives.
    prefix=$("$CREDITPFN_SYSTEM_PYTHON" -IBS -c 'import sys; print(sys.prefix, end="")')
    if [[ "$DROP" == CONDA_PREFIX ]]; then prefix=/host/envs/env1; fi
    injected=("APPTAINER_CONTAINER=/test.sif" "CONDA_PREFIX=$prefix")
    for key in "${!APPTAINERENV_@}"; do
        name="${key#APPTAINERENV_}"
        if [[ "$name" != "$DROP" ]]; then injected+=("$name=${!key}"); fi
    done
    exec env -i "SYSTEMROOT=${SYSTEMROOT-}" "${injected[@]}" "$CREDITPFN_SYSTEM_PYTHON" "$@"
fi
echo "$*" >> calls.txt
''', encoding="utf-8", newline="\n")
    binary.chmod(0o755)
    home = tmp_path / "home"
    home.mkdir()
    env = dict(os.environ, CREDITPFN_RUNTIME_VERSION="sealed", CREDITPFN_LEGACY_RUNTIME_COMPARISON="",
               CREDITPFN_RUNTIME_ACCEPTANCE="0", CREDITPFN_USE_SCRATCH="0", CREDITPFN_CACHE_ROOT="",
               VSC_SCRATCH_GPFS1=tmp_path.as_posix(), VSC_SCRATCH_NODE="", VIRTUAL_ENV="",
               HOME=home.as_posix(), SLURM_JOB_ID="333", SLURM_CLUSTER_NAME="mindwell",
               APPTAINER_BINDPATH="/site", DROP=drop, APPTAINERENV_CONDA_ENVS_PATH="/host/envs",
               CREDITPFN_SYSTEM_PYTHON=sys.executable, APPTAINERENV_CUDA_CACHE_PATH=home.as_posix(),
               TRITON_CACHE_DIR=home.as_posix(), CUDA_CACHE_PATH=home.as_posix())
    activator = Path("scripts/slurm/_activate_env.sh").resolve()
    result = subprocess.run([bash_path(), "--noprofile", "--norc", "-c",
                             'set -euo pipefail; '
                             'readlink() { [[ "$1" == runtime/_bin/python ]] || return 1; '
                             'echo /LOCAL_TYKKY_test/miniforge/envs/env1/bin//python; }; '
                             'source "$1"', "test", activator.as_posix()],
                            cwd=tmp_path, env=env, capture_output=True, text=True, timeout=30)
    calls = tmp_path / "calls.txt"
    if drop:
        assert result.returncode != 0 and drop in result.stderr, result.stderr
        assert not calls.exists()
    else:
        assert result.returncode == 0, result.stderr
        assert "Verified private caches" in result.stdout
        assert "runtime_validation require" in calls.read_text()
        assert "import os,torch" in calls.read_text()
    assert not list(home.iterdir())


def test_training_evaluation_and_pilots_route_before_python():
    scripts = Path("scripts/slurm")
    for job in scripts.glob("*.slurm"):
        source = job.read_text(encoding="utf-8")
        for body in ("_train_job.sh", "_eval_job.sh"):
            source = source.replace("source scripts/slurm/" + body, (scripts / body).read_text(encoding="utf-8"))
        if job.stem in ("runtime_build", "runtime_cpu"):
            assert "source scripts/slurm/_job_cache.sh" in source
            continue
        assert "source scripts/slurm/_activate_env.sh" in source, job
        before = source.split("source scripts/slurm/_activate_env.sh", 1)[0]
        before = "\n".join(line for line in before.splitlines() if not line.lstrip().startswith("#"))
        assert "python " not in before and "python3 " not in before, job
    gpu = (scripts / "runtime_gpu.slurm").read_text(encoding="utf-8")
    assert gpu.count("source scripts/slurm/_activate_env.sh") == 2


@pytest.mark.parametrize("stage", ["train", "eval"])
def test_cache_routing_is_part_of_the_source_identity(tmp_path, stage):
    from src.utils.experiment import code_identity

    route = tmp_path / "scripts/slurm/_job_cache.sh"
    route.parent.mkdir(parents=True)
    route.write_text("before")
    original = code_identity(tmp_path, stage=stage)
    route.write_text("after")
    assert code_identity(tmp_path, stage=stage) != original


def test_children_cannot_reuse_parent_cache_or_container_overrides(monkeypatch):
    from src.utils.campaign_launch import submission_environment

    keys = ("CREDITPFN_OWNED_CACHE", "CREDITPFN_CACHE_ROOT", "APPTAINER_BINDPATH",
            "APPTAINERENV_CUDA_CACHE_PATH", "SINGULARITYENV_TRITON_CACHE_DIR")
    for key in keys:
        monkeypatch.setenv(key, "parent")
    assert not set(keys).intersection(submission_environment())


def test_diagnostics_use_gpfs_and_publish_even_on_graceful_interruption(tmp_path, monkeypatch):
    from src.utils.training_files import TrainingFiles
    monkeypatch.setenv("SLURM_CLUSTER_NAME", "mindwell")
    monkeypatch.setenv("VSC_SCRATCH_GPFS1", str(tmp_path / "gpfs"))
    destination = tmp_path / "project/output/experiment0/training/pd"
    destination.mkdir(parents=True)
    (destination / "trial.resources.csv").write_text("old sample\n")
    files = TrainingFiles(destination, "trial")
    with pytest.raises(RuntimeError, match="interrupted"), files:
        (files.directory / "trial.csv").write_text("complete epoch\n")
        with (files.directory / "trial.resources.csv").open("a") as stream:
            stream.write("new sample\n")
        assert not (destination / "trial.csv").exists()
        assert files.directory.is_relative_to(tmp_path / "gpfs")
        raise RuntimeError("interrupted")
    assert (destination / "trial.csv").read_text() == "complete epoch\n"
    assert (destination / "trial.resources.csv").read_text() == "old sample\nnew sample\n"
    assert not files.directory.exists()


def test_failed_publication_keeps_working_diagnostics_and_previous_file(tmp_path, monkeypatch):
    import src.utils.training_files as module
    monkeypatch.setenv("SLURM_CLUSTER_NAME", "mindwell")
    monkeypatch.setenv("VSC_SCRATCH_GPFS1", str(tmp_path / "gpfs"))
    destination = tmp_path / "project"
    destination.mkdir()
    (destination / "trial.csv").write_text("previous\n")
    files = module.TrainingFiles(destination, "trial")
    def fail(*args):
        raise OSError("synthetic publication failure")
    monkeypatch.setattr(module.os, "replace", fail)
    with pytest.raises(OSError, match="publication failure"), files:
        (files.directory / "trial.csv").write_text("new\n")
    assert (files.directory / "trial.csv").read_text() == "new\n"
    assert (destination / "trial.csv").read_text() == "previous\n"
    assert not list(destination.glob("*.tmp"))


def test_submission_timeout_never_allows_an_automatic_duplicate(tmp_path, monkeypatch):
    import src.utils.submit_bounded as module
    monkeypatch.setitem(sys.modules, "fcntl", NS(LOCK_EX=1, flock=lambda *a: None))
    monkeypatch.setenv("USER", "test-user")
    calls = []
    def run(command, **kwargs):
        assert kwargs.get("timeout") == 45
        calls.append(command[0])
        if command[0] == "sbatch":
            raise subprocess.TimeoutExpired(command, 45)
        return NS(stdout="", stderr="", returncode=0)
    monkeypatch.setattr(module.subprocess, "run", run)
    pool = tmp_path / "pool.json"
    command = ["sbatch", "--array=0-1%2", "job.slurm"]
    with pytest.raises(subprocess.TimeoutExpired):
        module.submit(command, slots=2, limit=2, cluster="mindwell", pool_path=pool)
    assert json.loads(pool.read_text())["pending_submission"]
    with pytest.raises(RuntimeError, match="Uncertain"):
        module.submit(command, slots=2, limit=2, cluster="mindwell", pool_path=pool)
    assert calls.count("sbatch") == 1


def test_queue_timeout_stops_launcher_before_any_submission(tmp_path):
    bash = shutil.which("bash") or str(Path(os.environ.get("LOCALAPPDATA", "")) /
                                       "Programs/Git/bin/bash.exe")
    if not Path(bash).is_file():
        pytest.skip("Bash required")
    config = tmp_path / "phase config.yaml"
    config.write_text("track: pd\n", encoding="utf-8")
    launcher = Path("scripts/slurm/run_experiment.sh").resolve()
    script = '''python() {
    if [[ "$1" != - ]]; then echo 'UNEXPECTED_SUBMISSION' >&2; return 31; fi
    cat >/dev/null
    printf '%s\\n' pd cpt2e0_synthetic 1 2 4 False 'base.ckpt one_sample'
}
timeout() {
    [[ "$1 $2 $3" == '--kill-after=5s 45s squeue' ]] || return 32
    return 124
}
export -f python timeout
bash "$1" "$2"
'''
    env = dict(os.environ, DRY="", STAGES="train", TRIALS_PER_TASK="1", SPLITS="1",
               SPLIT_START="0", SEGMENT_MINUTES="0", GLOBAL_CONCURRENCY="16",
               THROTTLE="4", EVAL_CONCURRENCY="4", USER="test-user")
    result = subprocess.run([bash, "--noprofile", "--norc", "-c", script, "test",
        launcher.as_posix(), config.as_posix()], env=env, capture_output=True, text=True, timeout=20)
    assert result.returncode == 124, result.stderr
    assert "UNEXPECTED_SUBMISSION" not in result.stderr
