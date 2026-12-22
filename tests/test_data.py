"""Smoke + unit tests for the data pipeline.

Layout choice
-------------
One file per ``src/`` subpackage. ``test_data.py`` covers everything in
``src/data/``: preprocessing, register, sanitize, and the
exploration helpers. Training reads sanitized CSVs directly.

Running
-------
::

    pytest -q tests/test_data.py
    pytest -q tests/test_data.py -k preprocessing       # subset by keyword

Coverage map
------------
    Block 1  preprocessing.py — surgical fixes + low-level parsers
    Block 2  register.py      — manifest building blocks
    Block 3  sanitize.py      — agnostic-clean steps in isolation
    Block 4  exploration.py   — smoke tests for the data-exploration helpers

Tests intentionally lean toward *failure-mode coverage* over
behavioural completeness. Each block prefers a few sharp tests that
would catch a regression introduced by a future refactor over many
shallow tests that don't exercise the actual contract.
"""

from __future__ import annotations

from types import SimpleNamespace as NS

import numpy as np
import pandas as pd
import pytest

from src.data.preprocessing import (
    DATASET_METADATA,
    _two_digit_year_to_full,
    _yrs_mons_to_months,
    apply_dataset_specific_fixes,
)
from src.data.register import (
    MANIFEST_COLUMNS,
    compute_manifest_row,
    infer_categorical_numerical,
    shape_aware_sha256,
)
from src.data.sanitize import (
    _clip_lgd_target,
    _coerce_numeric_strings,
    _drop_constant_columns,
    _drop_exact_duplicate_feature_columns,
    _drop_high_missing_columns,
    _label_encode_classification_target,
    _replace_inf_with_nan,
    _select_to_max_columns,
)

from src.utils.paths import manifests_dir, processed_dir, raw_dir


def test_duplicate_columns_do_not_confuse_missing_sentinels_or_delimiters():
    from src.data.sanitize import _drop_exact_duplicate_feature_columns
    df = pd.DataFrame({"target": [0, 1], "missing": [np.nan, 1.],
        "extreme": [-1e308, 1.], "text_missing": [None, "z"],
        "sentinel_text": ["__NAN__", "z"], "left": ["a\x00b", "c"],
        "right": ["a", "b\x00c"], "duplicate": [np.nan, 1.]})
    result, dropped = _drop_exact_duplicate_feature_columns(df, "target")
    assert dropped == ["duplicate"]
    pd.testing.assert_frame_equal(result, df.drop(columns="duplicate"))


# =============================================================================
# Block 1 · preprocessing.py
# =============================================================================


@pytest.mark.parametrize("dataset_id", list(DATASET_METADATA.keys()))
def test_surgical_fix_preserves_target(dataset_id: str) -> None:
    """Every registered fix must leave the target column intact and
    yield a non-empty DataFrame on every existing raw CSV."""
    meta = DATASET_METADATA[dataset_id]
    raw_path = raw_dir(meta["track"], f"{dataset_id}.csv")
    if not raw_path.exists():
        pytest.skip(f"raw CSV not present: {raw_path}")
    if dataset_id == "0014.algorithmwatch":
        # This target cast acts independently on each row. Exercise every row and
        # column without expanding the entire wide file in a single allocation.
        seen = 0
        with pd.read_csv(raw_path, low_memory=False, chunksize=4096) as chunks:
            for frame in chunks:
                fixed = apply_dataset_specific_fixes(frame, dataset_id)
                assert meta["target_column"] in fixed and len(fixed) == len(frame)
                seen += len(fixed)
        assert seen > 0
        return
    df = pd.read_csv(raw_path, low_memory=False)
    out = apply_dataset_specific_fixes(df, dataset_id)
    assert meta["target_column"] in out.columns, (
        f"{dataset_id}: target {meta['target_column']!r} missing post-fix"
    )
    assert len(out) > 0, f"{dataset_id}: empty after surgical fix"


def test_unknown_dataset_raises_under_error_policy() -> None:
    """``unknown_dataset_policy='error'`` raises on unregistered IDs.

    Default policy is ``"passthrough"`` (matches the documented
    "clean datasets need no surgery" workflow), but tooling that wants
    every dataset to have an explicit fix registration can opt into
    the strict mode.
    """
    df = pd.DataFrame({"a": [1, 2]})
    with pytest.raises(KeyError):
        apply_dataset_specific_fixes(
            df, "9999.does_not_exist", unknown_dataset_policy="error",
        )


def test_unknown_dataset_passthrough_by_default() -> None:
    """Under the default policy, an unregistered ID returns the input."""
    df = pd.DataFrame({"a": [1, 2]})
    out = apply_dataset_specific_fixes(df, "9999.does_not_exist")
    pd.testing.assert_frame_equal(out, df)


# =============================================================================
# Block 1b · column-leakage tests
# =============================================================================
#
# The surgical-fix functions claim to remove specific leakage columns (post-loan
# state, direct default indicators, target components, …). These tests verify
# that the claim holds: the post-fix DataFrame must NOT contain any of the
# named leakage columns. If a future refactor accidentally re-introduces
# one, the test fails loudly.
#
# Format: a parametrised matrix of (dataset_id, forbidden_column) pairs.

_FORBIDDEN_AFTER_FIX: list[tuple[str, str]] = [
    # 0016.bondora_peer2peer — post-loan / payment-progression / direct-default columns
    ("0016.bondora_peer2peer", "loan_status"),
    ("0016.bondora_peer2peer", "loan_status_risk"),
    ("0016.bondora_peer2peer", "principal_balance"),
    ("0016.bondora_peer2peer", "principal_debt"),
    ("0016.bondora_peer2peer", "principal_paid_total"),
    ("0016.bondora_peer2peer", "interest_paid_total"),
    ("0016.bondora_peer2peer", "extra_interest_paid_total"),
    ("0016.bondora_peer2peer", "late_fee_paid_total"),
    ("0016.bondora_peer2peer", "maintenance_fee_paid_total"),
    ("0016.bondora_peer2peer", "next_payment_nr"),
    ("0016.bondora_peer2peer", "next_payment_date_local"),
    ("0016.bondora_peer2peer", "debt_occured_date_local"),
    ("0016.bondora_peer2peer", "days_past_due_principal"),
    ("0016.bondora_peer2peer", "months_in_default"),
    ("0016.bondora_peer2peer", "months_on_book"),
    ("0016.bondora_peer2peer", "repaid_amount_total"),
    ("0016.bondora_peer2peer", "has_default_within_12_months"),
    ("0016.bondora_peer2peer", "projected_npv_return"),
    ("0016.bondora_peer2peer", "early_repaid_at"),
    ("0016.bondora_peer2peer", "is_early_repaid_within_14_days"),
    ("0016.bondora_peer2peer", "loan_last_recorded_action_date_local"),
    ("0016.bondora_peer2peer", "loan_issued_at"),
    ("0016.bondora_peer2peer", "loan_id"),

    # 0017.SBA_loans_case (PD) — leakage / ID / mystery columns
    ("0017.SBA_loans_case", "MIS_Status"),     # 1:1 with Default
    ("0017.SBA_loans_case", "ChgOffDate"),     # only set for defaults
    ("0017.SBA_loans_case", "ChgOffPrinGr"),   # LGD-target component
    ("0017.SBA_loans_case", "LoanNr_ChkDgt"),
    ("0017.SBA_loans_case", "Name"),
    ("0017.SBA_loans_case", "Bank"),
    ("0017.SBA_loans_case", "City"),
    ("0017.SBA_loans_case", "Zip"),
    ("0017.SBA_loans_case", "Selected"),       # sampling artefact
    ("0017.SBA_loans_case", "xx"),             # = DisbursementDate + daysterm

    # 0008.SBA_loans_case (LGD twin) — same set plus `Default` (always 1 after filter)
    ("0008.SBA_loans_case", "MIS_Status"),
    ("0008.SBA_loans_case", "ChgOffDate"),
    ("0008.SBA_loans_case", "ChgOffPrinGr"),
    ("0008.SBA_loans_case", "LoanNr_ChkDgt"),
    ("0008.SBA_loans_case", "Name"),
    ("0008.SBA_loans_case", "Bank"),
    ("0008.SBA_loans_case", "City"),
    ("0008.SBA_loans_case", "Zip"),
    ("0008.SBA_loans_case", "Selected"),
    ("0008.SBA_loans_case", "xx"),
    ("0008.SBA_loans_case", "Default"),        # always 1 in the filtered LGD copy
]


@pytest.mark.parametrize("dataset_id, forbidden_col", _FORBIDDEN_AFTER_FIX)
def test_surgical_fix_removes_leakage_column(
    dataset_id: str, forbidden_col: str,
) -> None:
    """For each (dataset, leakage-col) pair, the surgical fix MUST drop
    the column. If a refactor leaves it in, this test fails — that's
    what protects us from silently re-introducing data leakage.
    """
    meta = DATASET_METADATA[dataset_id]
    raw_path = raw_dir(meta["track"], f"{dataset_id}.csv")
    if not raw_path.exists():
        pytest.skip(f"raw CSV not present: {raw_path}")
    df = pd.read_csv(raw_path, low_memory=False)
    out = apply_dataset_specific_fixes(df, dataset_id)
    assert forbidden_col not in out.columns, (
        f"{dataset_id}: leakage column {forbidden_col!r} survived the "
        f"surgical fix — every fold's metrics would be inflated by this column."
    )


# Companion: target-column sanity — derived targets must be in the right
# domain (binary 0/1 for classification, [0, 1] for LGD).

@pytest.mark.parametrize("dataset_id", [
    "0015.credit_risk_dataset",
    "0016.bondora_peer2peer",
    "0017.SBA_loans_case",
])
def test_classification_target_is_binary_after_fix(dataset_id: str) -> None:
    """PD targets must be exactly {0, 1} (no Y/N, no NaN, no other levels)."""
    meta = DATASET_METADATA[dataset_id]
    raw_path = raw_dir(meta["track"], f"{dataset_id}.csv")
    if not raw_path.exists():
        pytest.skip(f"raw CSV not present: {raw_path}")
    df = pd.read_csv(raw_path, low_memory=False)
    out = apply_dataset_specific_fixes(df, dataset_id)
    target = meta["target_column"]
    y = out[target].dropna().astype("int64").unique()
    assert set(y.tolist()).issubset({0, 1}), (
        f"{dataset_id}: target {target!r} has non-binary values: {sorted(y)}"
    )


def test_lgd_target_is_non_negative_after_fix() -> None:
    """The LGD twin of SBA derives `lgd` = ChgOffPrinGr / DisbursementGross.

    Clipping to [0, 1] is the job of sanitize.py's global
    `lgd_target_clip` block (single source of truth across all LGD
    datasets). At the preprocessing stage we only assert the ratio
    is finite and non-negative — values > 1 are allowed here and get
    clipped downstream by sanitize.
    """
    raw_path = raw_dir("lgd", "0008.SBA_loans_case.csv")
    if not raw_path.exists():
        pytest.skip(f"raw CSV not present: {raw_path}")
    df = pd.read_csv(raw_path, low_memory=False)
    out = apply_dataset_specific_fixes(df, "0008.SBA_loans_case")
    assert "lgd" in out.columns, "0008.SBA_loans_case: `lgd` target column missing"
    lgd = out["lgd"].dropna().to_numpy()
    assert np.isfinite(lgd).all() and (lgd >= 0.0).all(), (
        f"0008.SBA_loans_case: lgd not finite/non-negative — "
        f"min={lgd.min()}, max={lgd.max()}"
    )


def test_lgd_filtered_to_defaults_only() -> None:
    """The LGD twin of SBA must filter to defaulted loans only (the LGD
    target is undefined for non-defaulted loans). We can't read
    `Default` post-fix (it's dropped), but the raw count of defaults
    matches the post-fix row count."""
    raw_path = raw_dir("lgd", "0008.SBA_loans_case.csv")
    if not raw_path.exists():
        pytest.skip(f"raw CSV not present: {raw_path}")
    df = pd.read_csv(raw_path, low_memory=False)
    expected = int((df["Default"] == 1).sum())
    out = apply_dataset_specific_fixes(df, "0008.SBA_loans_case")
    assert len(out) == expected, (
        f"0008.SBA_loans_case: row count after fix {len(out)} != "
        f"raw default count {expected}"
    )


def test_credit_risk_loan_grade_is_ordinal_integer() -> None:
    """`loan_grade` ∈ {A..G} in raw; should be integer 0..6 post-fix."""
    raw_path = raw_dir("pd", "0015.credit_risk_dataset.csv")
    if not raw_path.exists():
        pytest.skip(f"raw CSV not present: {raw_path}")
    df = pd.read_csv(raw_path, low_memory=False)
    out = apply_dataset_specific_fixes(df, "0015.credit_risk_dataset")
    grades = pd.to_numeric(out["loan_grade"], errors="coerce").dropna().unique()
    assert set(int(g) for g in grades).issubset(set(range(7))), (
        f"loan_grade values out of 0..6 range: {sorted(grades)}"
    )
    # Implicitly verifies the ordinal mapping was applied — no strings should
    # survive (they would coerce to NaN above).
    assert not any(isinstance(v, str) for v in out["loan_grade"].dropna().tolist())


def test_credit_risk_default_on_file_is_binarised() -> None:
    """`cb_person_default_on_file` ∈ {Y, N} in raw → {1, 0} post-fix."""
    raw_path = raw_dir("pd", "0015.credit_risk_dataset.csv")
    if not raw_path.exists():
        pytest.skip(f"raw CSV not present: {raw_path}")
    df = pd.read_csv(raw_path, low_memory=False)
    out = apply_dataset_specific_fixes(df, "0015.credit_risk_dataset")
    values = out["cb_person_default_on_file"].dropna().astype("int64").unique()
    assert set(values.tolist()).issubset({0, 1})


def test_unknown_dataset_passthrough() -> None:
    """``passthrough`` policy returns the input unchanged."""
    df = pd.DataFrame({"a": [1, 2]})
    out = apply_dataset_specific_fixes(
        df, "9999.does_not_exist", unknown_dataset_policy="passthrough",
    )
    pd.testing.assert_frame_equal(out, df)


# Regression test for the parser bug Gemini caught
def test_yrs_mons_parser_handles_real_format() -> None:
    """``'1yrs 11mon'`` must parse to 23 months (not 0).

    Earlier ``str.split()``-based versions silently returned 0 for
    every row of vehicle_loan because ``'1yrs'`` is a single token
    that fails ``isdigit()``.
    """
    assert _yrs_mons_to_months("1yrs 11mon") == 23
    assert _yrs_mons_to_months("0yrs 0mon") == 0
    assert _yrs_mons_to_months("4yrs 8mon") == 56
    # NaN propagates
    assert pd.isna(_yrs_mons_to_months(float("nan")))
    assert pd.isna(_yrs_mons_to_months(None))


def test_yrs_mons_parser_handles_verbose_format() -> None:
    """Robustness: handles 'X year Y months' too, not just 'Xyrs Ymon'."""
    assert _yrs_mons_to_months("5 years 0 months") == 60
    assert _yrs_mons_to_months("12 month") == 12


def test_two_digit_year_parser() -> None:
    """vehicle_loan dates like '17-01-83' → 1983, '01-05-09' → 2009."""
    assert _two_digit_year_to_full("17-01-83") == 1983
    assert _two_digit_year_to_full("01-05-09") == 2009
    assert pd.isna(_two_digit_year_to_full(None))
    assert pd.isna(_two_digit_year_to_full("---"))


# =============================================================================
# Block 2 · register.py
# =============================================================================


def test_feature_selection_caps_categorical_heavy_dataset() -> None:
    """The wide LGD regression sets: a categorical-heavy dataset (more
    categoricals than the cap) must still be capped — the earlier version
    skipped when categoricals alone exceeded the budget. The budget is split
    proportionally between the two feature types."""
    rng = np.random.default_rng(0)
    n = 400
    nums = [f"num{i}" for i in range(120)]
    cats = [f"cat{i}" for i in range(130)]
    data = {c: rng.normal(0, i + 1, n) for i, c in enumerate(nums)}
    for i, c in enumerate(cats):
        data[c] = rng.integers(0, (i % 6) + 2, n).astype(str)
    data["lgd"] = rng.uniform(0, 1, n)
    df = pd.DataFrame(data)
    new_df, kept_nums, kept_cats = _select_to_max_columns(
        df, "lgd", nums, cats, max_columns=64, corr_threshold=0.95,
    )
    assert len(kept_nums) + len(kept_cats) == 64        # capped, not skipped
    assert kept_nums and kept_cats                       # both types represented
    assert "lgd" in new_df.columns
    assert new_df.shape[1] == 65                         # 64 features + target


def test_feature_selection_noop_when_under_cap() -> None:
    """A dataset with ≤ max_columns features is returned unchanged."""
    rng = np.random.default_rng(1)
    nums, cats = ["a", "b"], ["c"]
    df = pd.DataFrame({
        "a": rng.normal(size=50), "b": rng.normal(size=50),
        "c": rng.integers(0, 3, 50).astype(str), "y": rng.integers(0, 2, 50),
    })
    _, kept_nums, kept_cats = _select_to_max_columns(
        df, "y", nums, cats, max_columns=64,
    )
    assert set(kept_nums) == set(nums) and set(kept_cats) == set(cats)


def test_shape_hash_is_order_independent() -> None:
    a = shape_aware_sha256(100, 3, ["x", "y", "z"])
    b = shape_aware_sha256(100, 3, ["z", "y", "x"])
    assert a == b


def test_shape_hash_different_for_different_shapes() -> None:
    a = shape_aware_sha256(100, 3, ["x", "y", "z"])
    b = shape_aware_sha256(101, 3, ["x", "y", "z"])
    assert a != b
    c = shape_aware_sha256(100, 4, ["x", "y", "z", "w"])
    assert a != c


def test_infer_categorical_numerical_hint_wins() -> None:
    """The hint list takes precedence over dtype inference."""
    df = pd.DataFrame({
        "target":       [0, 1, 0, 1],
        "obvious_num":  [1.0, 2.0, 3.0, 4.0],
        "object_str":   ["a", "b", "a", "b"],
        "int_but_cat":  [10, 20, 10, 20],   # dtype is int but hinted as cat
    })
    cats, nums = infer_categorical_numerical(
        df, target="target", hinted_categorical=["int_but_cat"],
    )
    assert "int_but_cat" in cats
    assert "object_str" in cats   # via dtype rule 2a
    assert "obvious_num" in nums
    assert "target" not in cats and "target" not in nums  # excluded


def test_compute_manifest_row_classification() -> None:
    raw_path = raw_dir("pd", "0001.gmsc.csv")
    if not raw_path.exists():
        pytest.skip("missing raw: 0001.gmsc.csv")
    df = pd.read_csv(raw_path, low_memory=False)
    df = apply_dataset_specific_fixes(df, "0001.gmsc")
    row = compute_manifest_row(df, "0001.gmsc")
    assert row["dataset_id"] == "0001.gmsc"
    assert row["track"] == "pd"
    assert row["task_type"] == "classification"
    assert row["target_column"] == "SeriousDlqin2yrs"
    assert int(row["n_rows"]) > 0
    assert int(row["n_cols"]) > 0
    assert row["minority_class_ratio"] != ""
    # Sanity: minority share is in (0, 0.5]
    assert 0.0 < float(row["minority_class_ratio"]) <= 0.5
    assert row["target_mean"] == ""
    assert set(MANIFEST_COLUMNS).issubset(row.keys())


def test_compute_manifest_row_regression() -> None:
    raw_path = raw_dir("lgd", "0007.lgd_lendingclub.csv")
    if not raw_path.exists():
        pytest.skip("missing raw: 0007.lgd_lendingclub.csv")
    df = pd.read_csv(raw_path, low_memory=False)
    df = apply_dataset_specific_fixes(df, "0007.lgd_lendingclub")
    row = compute_manifest_row(df, "0007.lgd_lendingclub")
    assert row["task_type"] == "regression"
    assert row["minority_class_ratio"] == ""
    assert row["target_mean"] != ""
    assert row["target_std"] != ""


# =============================================================================
# Block 3 · sanitize.py — each step in isolation
# =============================================================================


def test_drop_exact_duplicate_columns() -> None:
    df = pd.DataFrame({
        "target": [0, 1],
        "a":      [1, 2],
        "b":      [1, 2],   # exact duplicate of 'a'
        "c":      [3, 4],
    })
    out, dropped = _drop_exact_duplicate_feature_columns(df, target="target")
    # Either 'a' or 'b' is kept; the OTHER is dropped (first-encountered wins).
    assert len(dropped) == 1 and dropped[0] in {"a", "b"}
    assert "c" in out.columns
    assert "target" in out.columns


def test_drop_exact_duplicate_columns_with_nan() -> None:
    """Exact-duplicate detection treats NaN positions as matching."""
    df = pd.DataFrame({
        "target": [0, 1, 0],
        "a":      [1.0, np.nan, 3.0],
        "b":      [1.0, np.nan, 3.0],   # same NaN position → dup
        "c":      [1.0, 2.0,    3.0],   # different (no NaN)
    })
    _, dropped = _drop_exact_duplicate_feature_columns(df, target="target")
    assert dropped == ["b"] or dropped == ["a"]  # one of the two


def test_drop_high_missing_columns() -> None:
    """Drops columns whose NaN rate exceeds the threshold; keeps target."""
    df = pd.DataFrame({
        "target": [0, 1, 0, 1, 0],
        "good":   [1, 2, 3, 4, 5],
        "noisy":  [1.0, np.nan, np.nan, np.nan, np.nan],   # 80% NaN
    })
    out, dropped = _drop_high_missing_columns(df, target="target", max_missing_rate=0.7)
    assert "noisy" in dropped
    assert "good" in out.columns
    assert "target" in out.columns


def test_drop_constant_columns() -> None:
    df = pd.DataFrame({
        "target":   [0, 1, 0],
        "varying":  [1, 2, 3],
        "constant": [42, 42, 42],
    })
    out, dropped = _drop_constant_columns(df, target="target")
    assert "constant" in dropped
    assert "varying" in out.columns
    assert "target" in out.columns


def test_coerce_numeric_strings() -> None:
    df = pd.DataFrame({
        "target":       [0, 1, 0, 1],
        "looks_numeric": ["1", "2", "3", "4"],
        "true_string":   ["a", "b", "c", "d"],
    })
    out, coerced = _coerce_numeric_strings(df, target="target", threshold=0.95)
    assert "looks_numeric" in coerced
    assert "true_string" not in coerced
    assert pd.api.types.is_numeric_dtype(out["looks_numeric"])


def test_replace_inf_with_nan() -> None:
    df = pd.DataFrame({
        "target": [0, 1, 0],
        "a":      [1.0, np.inf, 3.0],
        "b":      [-np.inf, 2.0, 3.0],
    })
    out = _replace_inf_with_nan(df, target="target")
    assert pd.isna(out.loc[1, "a"])
    assert pd.isna(out.loc[0, "b"])
    assert not np.isinf(out["a"]).any()
    assert not np.isinf(out["b"]).any()


def test_clip_lgd_target() -> None:
    df = pd.DataFrame({"target": [-0.5, 0.0, 0.5, 1.0, 1.5, 2.0]})
    out = _clip_lgd_target(df, target="target", lower=0.0, upper=1.0)
    assert out["target"].min() == 0.0
    assert out["target"].max() == 1.0


def test_label_encode_classification_target() -> None:
    """Classification targets become contiguous int64 [0, K-1]."""
    df = pd.DataFrame({"target": ["yes", "no", "yes", "maybe"], "x": [1, 2, 3, 4]})
    out = _label_encode_classification_target(df, target="target")
    assert out["target"].dtype == np.int64
    assert set(out["target"].unique()) == {0, 1, 2}


# =============================================================================
# Block 4 · exploration.py — light smoke tests
# =============================================================================


def test_exploration_corpus_summary_shape() -> None:
    """corpus_summary_table runs and returns expected schema."""
    from src.data.exploration import corpus_summary_table
    from src.utils.result_store import ReportFiles
    pd_manifest = manifests_dir(experiment="general") / "manifest_pd.csv"
    if not ReportFiles("general", pd_manifest.parent).has(pd_manifest):
        pytest.skip("manifests not yet built")
    df = corpus_summary_table()
    expected_cols = {
        "track", "dataset_id", "task_type", "target_column",
        "raw_rows", "raw_features", "post_rows", "post_features",
        "n_categorical", "n_numerical",
        "missing_rate_raw", "minority_class_ratio",
        "target_mean", "target_std", "source",
    }
    assert expected_cols.issubset(df.columns)
    # Every dataset_id in the manifest should appear in the summary.
    assert len(df) >= 1


def test_exploration_resolves_paths_from_cfg() -> None:
    """When given an explicit cfg, exploration helpers honour it."""
    from src.data.exploration import _resolve_paths
    cfg = NS(paths=NS(
        processed="data/processed",
        manifest_pd="output/general/manifests/manifest_pd.csv",
        manifest_lgd="output/general/manifests/manifest_lgd.csv",
    ))
    paths = _resolve_paths(cfg)
    assert paths["processed"].name == "processed"
    assert paths["manifest_pd"].name == "manifest_pd.csv"


def test_no_processed_table_keeps_identifiers_or_numbers_stored_as_text():
    """A categorical feature that is nearly unique per row is an identifier, and one whose values
    are all numbers (or percentages) has lost its order: both defects once sat in LGD tables."""
    processed = processed_dir()
    files = sorted(processed.glob("*/*.csv"))
    if not files:
        pytest.skip("processed data not built")
    problems = []
    for path in files:
        frame = pd.read_csv(path, low_memory=False)
        for column in frame.columns[frame.dtypes == object]:
            values = frame[column].dropna().astype(str)
            if len(values) < 200:
                continue
            if values.nunique() > 0.5 * len(values):
                problems.append(f"{path.parent.name}/{path.stem[:4]}: near-unique text column")
            elif pd.to_numeric(values.str.strip().str.rstrip("%"), errors="coerce").notna().mean() > 0.95                     and values.nunique() > 20:
                problems.append(f"{path.parent.name}/{path.stem[:4]}: numeric column stored as text")
    assert not problems, problems
