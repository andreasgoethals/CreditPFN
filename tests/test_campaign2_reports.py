"""Second-campaign report helpers on synthetic evidence (no cluster output needed)."""
import json

import numpy as np
import pandas as pd
import pytest

from src.visualize import campaign2 as c2


def test_missing_evidence_gives_empty_frames():
    assert c2.gain_summary(pd.DataFrame()).empty
    assert c2.pages(None, "n", "c") == []


def test_lgd_density_aggregates_fold_counts_and_weights_tables_equally(monkeypatch):
    rows = []
    for table, folds, size in (("large", range(5), 100), ("small", range(5), 1), ("partial", range(4), 1)):
        for fold in folds:
            failed = int(table == "small" and fold == 0)
            rows.append(dict(model_source="tabpfn-untuned", model_name="tabpfn-untuned[tabpfn-v2-regressor]",
                             fold_idx=fold, test_dataset_id=table, nll=np.nan if failed else 1.,
                             nll_capped100=100. if failed else 1., nll_rows=size + fold,
                             nll_nonfinite_rows=failed, nll_clipped_rows=failed + int(table == "large")))
    monkeypatch.setattr(c2, "_results_frames", lambda *_: pd.DataFrame(rows))
    per_table, summary = c2.lgd_density_tables()
    tables = per_table.set_index("test_dataset_id")
    assert set(tables.index) == {"large", "small"}
    assert tables.loc["small", "nll_rows"] == 15 and np.isnan(tables.loc["small", "nll"])
    assert tables.loc["small", "nll_capped100"] == pytest.approx((100 + 14) / 15)
    row = summary.iloc[0]
    assert row.tables_with_finite_nll == 1 and np.isnan(row.equal_table_nll)
    assert row.equal_table_nll_nonfinite_rate == pytest.approx(1 / 30)
    assert row.pooled_nll_nonfinite_rate == pytest.approx(1 / 525)
    assert row.pooled_nll_clipped_rate == pytest.approx(6 / 525)


def test_seed_noise_uses_three_seeds_and_flags_only_consistent_gains(monkeypatch):
    base = dict(model="TabPFN v2", credit=True, original=0.7)

    def row(arm, table, gain):
        return dict(arm=arm, test_dataset_id=table, gain=gain, **base)
    e1 = pd.DataFrame([row(0, "a", 0.010), row(0, "b", 0.004), row(0, "c", 0.003)])
    e2 = pd.DataFrame([row(0, "a", 0.009), row(1, "a", 0.008), row(0, "b", -0.002), row(1, "b", 0.003),
                       row(0, "c", 0.0005), row(1, "c", 0.003)])
    monkeypatch.setattr(c2, "endpoint_gains", lambda slug, track: e1 if slug == "reference" else e2)
    out = c2.seed_noise("pd").set_index("test_dataset_id")
    assert list(out.filter(like="gain_seed").columns) == ["gain_seed42", "gain_seed43", "gain_seed44"]
    assert out.loc["a", "beyond_noise"] and not out.loc["b", "beyond_noise"] and not out.loc["c", "beyond_noise"]
    assert np.isclose(out.loc["a", "seed_range"], 0.002)


def test_gain_correlations_use_credit_tables_only():
    gains = pd.DataFrame(dict(arm=0, model="m", test_dataset_id=list("abcde") + ["openml_1"],
                              credit=[True] * 5 + [False], gain=[0.1, 0.2, 0.3, 0.4, 0.5, -9.0],
                              original=[0.9, 0.8, 0.7, 0.6, 0.5, 0.1]))
    props = pd.DataFrame(dict(test_dataset_id=list("abcde"), rows=[10, 20, 30, 40, 50]))
    out = c2.gain_correlations(gains, props).set_index("property")
    assert np.isclose(out.loc["rows", "spearman"], 1.0) and out.loc["rows", "tables"] == 5


def test_design_table_counts_match_the_design():
    table = c2.design_table()
    assert table.runs.sum() == 900
    assert set(table.experiment) == {f"E{i}" for i in range(1, 13)}


def test_endpoint_gains_read_metric_csvs_and_require_all_five_folds(isolated_output, monkeypatch, tmp_path):
    from src.utils import paths
    from src.utils.experiment import file_digest
    monkeypatch.setattr(paths, "results_dir", lambda experiment=None: tmp_path / experiment)
    def rows(name, source, auc, folds, status="OK"):
        return pd.DataFrame(dict(model_name=name, model_source=source, test_dataset_id="0001.t",
                                 fold_idx=folds, roc_auc=auc, status=status))
    def publish(frame, path, key="a" * 64):
        frame.to_csv(path, index=False)
        path.with_suffix(".csv.evaluation.json").write_text(json.dumps(
            {"0001.t": key, "__metrics_sha256__": file_digest(path)}))
    ref = tmp_path / "reference" / "PD"
    (ref / "u").mkdir(parents=True)
    (ref / "t").mkdir(parents=True)
    publish(rows("tabpfn-untuned[tabpfn-v2-classifier]", "tabpfn-untuned", 0.70, range(5)), ref / "u/r_1.csv")
    trained = "tabpfn-trained[cpt2_reference_a0_pd_tabpfn-v2-classifier]"
    publish(rows(trained, "tabpfn-trained", 0.72, range(5)), ref / "t/r_1.csv")
    # Predictions beside the metrics have the same key columns and must be ignored.
    rows(trained, "tabpfn-trained", 0.0, range(5)).to_csv(ref / "t/r_1.csv.gz", index=False)
    gains = c2.endpoint_gains("reference", "pd")
    assert len(gains) == 1 and np.isclose(gains.gain.iloc[0], 0.02) and gains.complete.iloc[0]
    # A failed fold (newer file) makes the comparison incomplete and drops it from summaries.
    publish(rows(trained, "tabpfn-trained", np.nan, [4], status="FAIL"), ref / "t/r_2.csv")
    publish(rows(trained, "tabpfn-trained", 0.72, range(4)), ref / "t/r_1.csv")
    gains = c2.endpoint_gains("reference", "pd")
    assert gains.folds.iloc[0] == 4 and not gains.complete.iloc[0]
    summary = c2.gain_summary(gains)
    assert summary.incomplete_tables.iloc[0] == 1 and "mean_gain" not in summary
    # A newer evaluation identity cannot borrow four folds from the historical evaluation.
    publish(rows(trained, "tabpfn-trained", 0.75, [4]), ref / "t/r_3.csv", key="b" * 64)
    gains = c2.endpoint_gains("reference", "pd")
    assert gains.folds.iloc[0] == 1 and np.isclose(gains.gain.iloc[0], 0.05)
    rows(trained, "tabpfn-trained", 0.88, [4]).to_csv(ref / "t/r_3.csv", index=False)
    with pytest.raises(ValueError, match="checksum"):
        c2.endpoint_gains("reference", "pd")


def test_task_summaries_pair_rows_and_need_all_five_folds():
    rows = []
    for table, folds in (("a", range(5)), ("b", range(3))):           # b misses two folds
        for fold in folds:
            for start in ("original", "cpt"):
                for tuned, auc in ((False, .70), (True, .73)):
                    rows.append(dict(track="pd", model="TabPFN v2", start=start, dataset_id=table,
                                     fold=fold, finetuned=tuned, roc_auc=auc))
    out = c2.finetune_summary(pd.DataFrame(rows)).set_index("start")
    assert (out.tables == 1).all() and np.allclose(out.mean_finetune_gain, 0.03)


def test_retention_requires_every_partition_per_fold_and_one_original(monkeypatch):
    original = pd.DataFrame(dict(model_name="tabpfn-untuned[tabpfn-v2-classifier]",
                                 model_source="tabpfn-untuned", test_dataset_id="openml_1",
                                 fold_idx=range(5), roc_auc=.7, brier_score=.2))
    trained = []
    for partition in range(4):
        name = f"tabpfn-trained[cpt2_scope_a0_s{partition:02d}_pd_tabpfn-v2-classifier]"
        rows = original.assign(model_name=name, model_source="tabpfn-trained", roc_auc=.8)
        if partition == 3:
            rows.loc[rows.fold_idx == 1, "brier_score"] = np.inf
            rows = rows[rows.fold_idx != 4]
        trained.append(rows)
    # Missing local control for fold 0 is supplied by E1. Other local controls take precedence.
    local = pd.concat([*trained, original[original.fold_idx > 0].assign(roc_auc=.71)], ignore_index=True)
    monkeypatch.setattr(c2, "_results_frames", lambda slug, track: original if slug == "reference" else local)
    paired = c2._paired("scope", "pd", ["roc_auc", "brier_score"])
    assert len(paired) == 19
    assert paired[paired.fold_idx == 0].roc_auc_original.eq(.7).all()
    assert paired[paired.fold_idx == 1].roc_auc_original.eq(.71).all()
    assert paired[paired.fold_idx == 4].roc_auc.isna().all()
    metrics = c2.endpoint_metrics("scope", "pd", ["roc_auc", "brier_score"]).set_index("metric")
    assert metrics.loc["roc_auc", "folds"] == 4
    assert metrics.loc["brier_score", "folds"] == 3
    assert not metrics.complete.any()


def test_episode_full_context_includes_fixed_size_at_the_exact_limit():
    episode = pd.DataFrame(dict(track="pd", model="v2", dataset_id="loan", fold=range(5),
                                context_rows=[2048, 2048, 2048, 2048, 2047],
                                available_context=[2048, 2048, 2048, 2048, 2047],
                                start="cpt", arm=0, roc_auc=.7))
    original = episode.assign(start="original", roc_auc=.6)
    result = c2.episode_context_gains(episode, original)
    # All folds have a full-pool result. The last one cannot supply 2,048 rows.
    assert result.context.tolist() == ["full"]
    assert result.gain.iloc[0] == pytest.approx(.1)
    episode.loc[4, ["context_rows", "available_context"]] = 2048
    summary = c2.episode_context_summary(episode)
    assert set(summary.context) == {"2048", "full"}
    invalid = episode.assign(roc_auc=[.7, .7, .7, .7, np.nan])
    assert c2.episode_context_summary(invalid).empty


def test_episode_compute_budget_uses_all_monitors_and_equal_hardware_and_tables(monkeypatch):
    tables = {f"pd_{part}" for part in range(4)}
    monkeypatch.setattr(c2, "_primary_tables", lambda track: tables)
    rows = []
    for arm in (0, 1, 2, 4):  # E12 arms that include TabPFN v2
        for part in range(4):
            spent = 0
            for step, kind in [(0, "trajectory"), (400, "trajectory"), (900, "rows_milestone"),
                               (2500, "trajectory")]:
                # Each monitor takes ten seconds. The fastest arm spends
                # 1,000 non-monitor seconds in total and all others spend 2,500.
                spent += 10
                elapsed = step * (.4 if arm == 0 else 1) + spent if step else 0
                rows.append(dict(model="TabPFN v2", gpu_name="NVIDIA B200", track="pd",
                                 slug="episode_size", arm=arm, partition=part, run=f"a{arm}p{part}",
                                 record_type=kind, successful_updates=step, monitor_seconds=10,
                                 elapsed_sec=elapsed, **{f"score__test__pd_{part}__roc_auc": .6 + step / 10000}))
    frame = pd.DataFrame(rows)
    summary = c2.episode_compute_comparison(frame).set_index("arm")
    assert set(summary.index) == {0, 1, 2, 4}
    assert np.allclose(summary.budget_hours, 1000 / 3600)
    assert summary.at[0, "most_updates"] == 2500
    assert np.allclose(summary.loc[[1, 2, 4], "mean_auc_change"], .09)
    assert (summary.tables == 4).all() and summary.at[1, "latest_hours"] == pytest.approx(900 / 3600)
    partial = frame[~((frame.arm == 0) & (frame.partition == 1) & (frame.successful_updates == 2500))]
    assert c2.episode_compute_comparison(partial).empty
    frame.loc[(frame.arm == 0) & (frame.successful_updates == 2500), "gpu_name"] = "A100"
    assert c2.episode_compute_comparison(frame).empty
    frame["gpu_name"] = "NVIDIA B200"
    frame.loc[(frame.arm == 1) & (frame.successful_updates == 900), "score__test__pd_0__roc_auc"] = np.nan
    assert c2.episode_compute_comparison(frame).empty
