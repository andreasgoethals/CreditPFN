"""Research-validity regressions that can be checked without pretrained GPU models."""
import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest


@pytest.mark.usefixtures("bare_storage_env")
def test_eval_resume_does_not_borrow_another_split(tmp_path, monkeypatch):
    from src.eval.benchmark import _method_dirname, find_existing_results
    from src.model.base import ModelHandle
    monkeypatch.setenv("CREDITPFN_OUTPUT_ROOT", str(tmp_path))
    h = ModelHandle(name="xgboost", track="pd", source="baseline", task_type="classification")
    folder = tmp_path / "output/general/results/PD" / _method_dirname(h)
    folder.mkdir(parents=True)
    pd.DataFrame([dict(test_dataset_id="demo", fold_idx=0, status="OK")]).to_csv(
        folder / "exp1v2_s00_20260922_120000.csv", index=False)
    assert not find_existing_results(h, "demo", track="pd", results_base_dir="output/general/results",
                                     n_folds_required=1, run_name="exp1v2_s01")
    assert find_existing_results(h, "demo", track="pd", results_base_dir="output/general/results",
                                 n_folds_required=1, run_name="exp1v2_s00")


def test_corpus_guard_refuses_silent_dataset_omission(monkeypatch):
    import src.train.corpus as corpus
    monkeypatch.setattr("src.data.preprocessing.DATASET_METADATA", {
        "one": {"track": "pd"}, "two": {"track": "pd"}})
    monkeypatch.setattr(corpus, "build_dataset_pool", lambda track: [SimpleNamespace(dataset_id="one")])
    with pytest.raises(ValueError, match="Incomplete pd corpus"):
        corpus.split_corpus(track="pd", require_complete_registry=True)


def test_trained_eval_rejects_real_provenance_train_test_overlap(tmp_path):
    from src.eval.benchmark import resolve_test_datasets
    from src.model.base import ModelHandle
    path = tmp_path / "model.ckpt"
    Path(str(path) + ".provenance.json").write_text(json.dumps({
        "training_datasets": ["demo"], "test_datasets": ["demo"]}))
    handle = ModelHandle(name="trained", track="pd", source="tabpfn-trained", task_type="classification", base_path=path)
    with pytest.raises(ValueError, match="overlaps"):
        resolve_test_datasets(handle, cfg_test_dataset_ids=["demo"])


def test_test_monitor_cannot_change_training_divergence_decision():
    from src.train.loop import EpochRecord, _divergence_reason
    rows = [EpochRecord(epoch=i, train_loss=1 / (i + 1), elapsed_sec=i, lr=1e-6) for i in range(5)]
    for test_score in (.5, .9, float("nan")):
        assert _divergence_reason(rows, [(test_score, .75)] * 5, 5, "roc_auc", 1) is None
        assert _divergence_reason(rows, [(test_score, .5)] * 5, 5, "roc_auc", 1) == "auc_random"


def test_structured_logger_preserves_traceback():
    import logging
    import sys

    from src.utils.logging_setup import _StructuredFormatter
    try:
        raise RuntimeError("diagnostic marker")
    except RuntimeError:
        record = logging.LogRecord("test", logging.ERROR, "test.py", 1, "trial failed", (), sys.exc_info())
    text = _StructuredFormatter(use_color=False).format(record)
    assert "Traceback" in text and "RuntimeError: diagnostic marker" in text


@pytest.mark.parametrize("header", ["infer", None])
def test_streamed_raw_inventory_matches_whole_csv(tmp_path, header):
    from src.data.exploration import _raw_dimensions

    table = tmp_path / "example.csv"
    table.write_text(('x,y\n' if header else '') + '1,01\n,1\n"3,4",red\n4,\n5,red\n')
    expected = pd.read_csv(table, header=header, low_memory=False)
    stats = _raw_dimensions(table, {"target_column": "y", "header": header}, chunk_rows=2)
    assert (stats["raw_rows"], stats["raw_cols"]) == expected.shape
    assert stats["missing_cells_rate"] == expected.isna().to_numpy().mean()
    assert stats["target_in_raw"] == ("y" in expected)
    if "y" in expected:
        assert stats["raw_target_unique"] == expected.y.nunique() == 3
    else:
        assert pd.isna(stats["raw_target_unique"])


def test_exploration_reconstructs_missing_manifest_without_writing(isolated_output, tmp_path, monkeypatch):
    from src.data import exploration, preprocessing, register
    metadata = {"demo": dict(track="pd", task_type="classification", target_column="y",
                             source="test", source_url="", categorical_columns=[])}
    monkeypatch.setattr(preprocessing, "DATASET_METADATA", metadata)
    monkeypatch.setattr(register, "DATASET_METADATA", metadata)
    monkeypatch.setattr(preprocessing, "apply_dataset_specific_fixes", lambda frame, _: frame)
    raw = tmp_path / "raw" / "pd"
    raw.mkdir(parents=True)
    pd.DataFrame({"x": [1, 2, 3], "y": [0, 0, 1]}).to_csv(raw / "demo.csv", index=False)
    cfg = SimpleNamespace(paths=SimpleNamespace(raw=str(raw.parent), processed=str(tmp_path / "processed"),
        manifest_pd=str(tmp_path / "pd.csv"), manifest_lgd=str(tmp_path / "lgd.csv")))
    exploration.clear_summary_cache()
    result = exploration.load_manifests(cfg)
    assert result["pd"].iloc[0]["n_rows"] == 3
    assert result["pd"].iloc[0]["n_cols"] == 1
    assert float(result["pd"].iloc[0]["minority_class_ratio"]) == pytest.approx(1 / 3, abs=1e-6)
    assert result["lgd"].empty
    assert not Path(cfg.paths.manifest_pd).exists()
    exploration.clear_summary_cache()
