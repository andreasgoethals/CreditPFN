"""Scientific records stay byte-exact, independently verifiable and versioned."""

import hashlib
import io
import json
import zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from src.utils import result_store as store


@pytest.fixture
def saved(tmp_path, monkeypatch):
    folder = tmp_path / "live"
    base = tmp_path / "output"
    metric = folder / "seed/results/PD/method/run.csv"
    metric.parent.mkdir(parents=True)
    metric.write_bytes(
        b"test_dataset_id,fold_idx,status,auc\r\nPD0004,0,OK,0.75000000000001\r\nPD0004,1,FAILED,\r\n"
    )
    pred = metric.with_suffix(".npz")
    np.savez_compressed(
        pred, y=np.array([0, 1], dtype="i1"), p=np.array([np.nan, -0.0], dtype=">f8")
    )
    receipt = folder / "experiment0/manifests/pilots/active.json"
    receipt.parent.mkdir(parents=True)
    receipt.write_text(json.dumps({"run": "a" * 32}))
    monkeypatch.setattr(store, "outputs_dir", lambda: base)
    return folder, base, metric


def test_publish_restore_and_read_without_loose_files(saved):
    folder, base, metric = saved
    known = {
        p.relative_to(folder).as_posix(): (
            p.stat().st_size,
            hashlib.sha256(p.read_bytes()).hexdigest(),
        )
        for p in folder.rglob("*")
        if p.is_file()
    }
    root = store.publish(folder, base / "studies", "cpt2", "run1", known=known)
    assert store.verify(root, source=folder, known=known)["groups"]["seed"]["count"] == 2
    assert store.publish(folder, base / "studies", "cpt2", "run1") == root
    with (
        zipfile.ZipFile(root / "seed.zip") as z,
        np.load(io.BytesIO(z.read("seed/results/PD/method/run.npz"))) as results,
    ):
        assert results["p"].dtype.str == ">f8"
        assert np.isnan(results["p"][0]) and np.signbit(results["p"][1])
        assert results["y"].tolist() == [0, 1]
    store.select(root)
    directory = base / "seed/results/PD"
    source = store.ReportFiles("seed", directory)
    [path] = source.files("*.csv", recursive=True)
    assert source.csv(path).status.tolist() == ["OK", "FAILED"]
    assert source.read(path) == metric.read_bytes()
    with ThreadPoolExecutor(max_workers=2) as pool:
        assert list(pool.map(source.read, [path] * 4)) == [metric.read_bytes()] * 4
    other = base / "transfer/results/PD"
    other.mkdir(parents=True)
    (other / "extra.csv").write_bytes(b"partial")
    assert not list(store.ReportFiles("transfer", other).files("*.csv"))
    metric.write_bytes(b"conflict")
    with pytest.raises(ValueError, match="Source differs"):
        store.publish(folder, base / "studies", "cpt2", "run1")
    assert source.read(path) != metric.read_bytes()


def test_interrupted_publish_is_invisible_and_retry_is_complete(saved, monkeypatch):
    folder, base, _ = saved
    original = store._write_batch

    def fail(*args):
        original(*args)
        raise InterruptedError

    with monkeypatch.context() as patch:
        patch.setattr(store, "_write_batch", fail)
        with pytest.raises(InterruptedError):
            store.publish(folder, base / "studies", "cpt2", "run1")
    assert not (base / "studies/cpt2/run1").exists()
    assert not (base / "report.json").exists()
    root = store.publish(folder, base / "studies", "cpt2", "run1")
    assert store.verify(root)["groups"]["experiment0"]["count"] == 1
    (root / "seed.zip").write_bytes(b"truncated")
    with pytest.raises(ValueError, match="Partition changed"):
        store.select(root)
    assert not (base / "report.json").exists()


def test_reject_unverified_or_duplicate_sources(saved):
    folder, base, _ = saved
    with pytest.raises(ValueError, match="recovery inventory"):
        store.publish(folder, base, "cpt2", "run1", known={})
    with pytest.raises(ValueError, match="Duplicate"):
        store._json('{"sample": 1, "sample": 2}')
    with pytest.raises(ValueError):
        store.publish(folder, base, "../campaign", "run1")
    (folder / "orphan.log").write_bytes(b"retain")
    with pytest.raises(ValueError, match="Unclassified"):
        store.publish(folder, base, "cpt2", "run1")


def test_reproducible_batches_have_stable_hashes(saved, monkeypatch):
    folder, base, metric = saved
    one = store.publish(folder, base / "studies", "cpt2", "run1")
    two = store.publish(folder, base / "studies", "cpt2", "run2")
    assert (one / "seed.zip").read_bytes() == (two / "seed.zip").read_bytes()
    monkeypatch.setenv("CREDITPFN_REPORT_SHA256", "0" * 64)
    with pytest.raises(FileNotFoundError):
        store.ReportFiles("seed", base / "seed")
    with pytest.raises(ValueError, match="manifest changed"):
        store.select(one, expected="0" * 64)
    store.select(one)
    with pytest.raises(ValueError, match="Unexpected report digest"):
        store.ReportFiles("seed", base / "seed")
    with pytest.raises(ValueError, match="mix output roots"):
        store.ReportFiles("seed", folder / "seed")
    with pytest.raises(FileExistsError):
        store.select(two)
    metric.with_suffix(".new").write_bytes(b"extra")
    with pytest.raises(ValueError, match="coverage"):
        store.verify(one, source=folder)
    (one / "extra").write_bytes(b"ambiguous")
    with pytest.raises(ValueError, match="Unexpected"):
        store.verify(one)


def test_closed_tiers_keep_identity_and_reject_overlap(saved):
    project, base, metric = saved
    data = base.parent / "data-output"
    receipt = data / "seed/manifests/receipt.json"
    receipt.parent.mkdir(parents=True)
    receipt.write_text("{}")
    root = store.publish(data, base / "studies", "cpt2", "paired", project=project)
    store.verify(root, source=data, project=project)
    with pytest.raises(ValueError, match="tier differs"):
        store.verify(root, source=project, project=data)
    with pytest.raises(ValueError, match="both DATA"):
        store.verify(root, project=project)
    fresh = base.parent / "fresh"
    store.restore(root, fresh, expected=store._file(root / "snapshot.json")[1])
    assert (fresh / receipt.relative_to(data)).read_bytes() == receipt.read_bytes()
    assert (fresh / metric.relative_to(project)).read_bytes() == metric.read_bytes()
    extra = data / metric.relative_to(project)
    extra.parent.mkdir(parents=True)
    extra.write_bytes(metric.read_bytes())
    with pytest.raises(ValueError, match="Duplicate record across tiers"):
        store.publish(data, base / "studies", "cpt2", "overlap", project=project)
    assert not (base / "studies/cpt2/overlap").exists()


def test_restore_needs_external_digest_and_empty_destination(saved):
    folder, base, metric = saved
    root = store.publish(folder, base / "studies", "cpt2", "run1")
    digest = hashlib.sha256((root / "snapshot.json").read_bytes()).hexdigest()
    fresh = base.parent / "restored"
    with pytest.raises(ValueError, match="manifest"):
        store.restore(root, fresh, expected="0" * 64)
    assert not fresh.exists()
    store.restore(root, fresh, expected=digest)
    assert (fresh / metric.relative_to(folder)).read_bytes() == metric.read_bytes()
    with pytest.raises(FileExistsError):
        store.restore(root, fresh, expected=digest)


@pytest.mark.parametrize("split_tiers", [False, True], ids=["local", "vsc"])
def test_consumer_replays_exact_metrics_manifest_and_failed_fold(
    tmp_path, monkeypatch, bare_storage_env, split_tiers
):
    import pandas as pd

    from src.utils import paths
    from src.visualize import campaign2

    # Clearing just the staging overrides on a compute node selects the real
    # PROJECT default. Isolate both roots before writing any synthetic output.
    data = tmp_path / "data" / "CreditPFN"
    project = tmp_path / "project" / "CreditPFN" if split_tiers else data
    monkeypatch.setenv(paths.OUTPUT_ROOT_ENV, str(data))
    if split_tiers:
        monkeypatch.setenv("VSC_DATA", str(data.parent))
        monkeypatch.setenv("CREDITPFN_PROJECT_ROOT", str(project))
    base = paths.outputs_dir()
    folder = paths.results_dir("PD", experiment="reference") / "m"
    assert base == data / "output"
    assert folder == project / "output/reference/results/PD/m"
    folder.mkdir(parents=True)
    file = folder / "test_20261222_120000.csv"
    file.write_bytes(
        b"model_name,test_dataset_id,fold_idx,status,roc_auc\n"
        b"m,PD0001,0,OK,0.75000000000001\nm,PD0001,1,FAILED,\n"
    )
    marker = file.with_suffix(".csv.evaluation.json")
    marker.write_text(
        json.dumps(
            {
                "__metrics_sha256__": hashlib.sha256(file.read_bytes()).hexdigest(),
                "PD0001": "a" * 64,
            }
        )
    )
    pilot = base / "experiment0/manifests/pilots"
    run = "b" * 32
    (pilot / "runs" / run).mkdir(parents=True)
    (pilot / "active.json").write_text(json.dumps({"run": run}))
    (pilot / "runs" / run / "summary.json").write_text(json.dumps({"run": run, "passed": False}))
    before = campaign2._read_results_frames("reference", "pd")
    assert before.fold_idx.tolist() == [0]
    snapshot = store.publish(
        base,
        base / "studies",
        "cpt2",
        "published",
        project=project / "output" if split_tiers else None,
    )
    store.select(snapshot)
    file.write_bytes(b"partial")
    (pilot / "active.json").write_text("{}")
    after = campaign2._read_results_frames("reference", "pd")
    pd.testing.assert_frame_equal(before, after, check_exact=True)
    assert campaign2.experiment0_summary() == {"run": run, "passed": False}
