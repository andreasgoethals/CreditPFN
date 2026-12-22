"""Verify the mapping from table means to the central transfer figure."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from src.visualize import campaign2, primary, results2, style


def test_gains_and_retentions_use_distinct_rows_even_at_zero():
    credit = pd.DataFrame(
        [
            dict(
                model=style.MODEL_ORDER[0],
                track="pd",
                metric="brier_score",
                mean=0.0,
                low=-0.005,
                high=0.003,
                decision="not significant",
            )
        ]
    )
    retention = pd.concat([credit.assign(credit=True), credit.assign(credit=False, mean=-0.004)])
    control = credit.assign(mean=0.002)
    fig = results2.primary_forest(credit, retention, control, title="Held-out Brier gain")
    try:
        ax = fig.axes[0]
        points = np.array([c.get_offsets()[0] for c in ax.collections if len(c.get_offsets())])
        np.testing.assert_array_equal(points[:, 0], [0.0, 0.002, -0.004])
        assert len(set(points[:, 1])) == 3
        assert ax.get_xlim()[0] < -0.005 < 0 < 0.003 < ax.get_xlim()[1]
        assert ax.get_xscale() == "asinh"
        assert "Brier reduction" in ax.get_title()
        assert 0 in ax.get_xticks()
        assert list(fig._report_tables) == ["primary endpoint", "retention", "domain contrast"]
        pd.testing.assert_frame_equal(fig._report_tables["domain contrast"], control)
    finally:
        plt.close(fig)


def test_scope_and_magnitude_labels_distinguish_public_sensitivity():
    assert primary.tick_label(-0.002) == "−2"
    assert primary.tick_label(0.0) == "0"
    assert len(primary.effect_ticks(-0.003, 0.0007)) >= 3
    labels = results2._sparse_ticks(-0.54, 0.025)
    assert min(labels) <= -0.1 and -0.01 in labels and 0 in labels and max(labels) > 0
    assert "Holm" in primary.primary_caption(17, 8)
    sensitivity = primary.primary_caption(17, 3)
    assert "3 LGD" in sensitivity and "descriptive" in sensitivity
    assert "Holm" not in sensitivity


def test_public_subset_shows_incomplete_coverage_without_decisions():
    credit = pd.DataFrame(
        [
            dict(
                model=style.MODEL_ORDER[0],
                track="lgd",
                metric="r2",
                mean=0.01,
                low=-0.01,
                high=0.03,
                tables=2,
                expected_tables=3,
            )
        ]
    )
    fig = results2.primary_forest(credit, title="Subset")
    try:
        assert "2/3" in [t.get_text() for t in fig.axes[0].texts]
    finally:
        plt.close(fig)


def test_restricted_episode_size_control_keeps_its_identity():
    from src.visualize.campaign2 import arm_settings

    controls = arm_settings("episode_size", "pd")
    styled = results2.arm_styles(controls, color_by="episode_rows")
    reference = styled.loc[styled.episode_rows.isna()]
    assert reference.label.tolist() == ["Reference size, large tables"]
    assert not styled.label.str.contains("E1", regex=False).any()
    assert arm_settings("update_size_anchoring", "pd").learning_rate.notna().all()


def test_precision_connectors_use_pairs_and_keep_negative_extremes():
    data = pd.DataFrame(
        dict(
            track="pd",
            model="TabPFN v3",
            policy="BF16",
            test_dataset_id=["a", "b"],
            gain_reference=[-0.39, 0.012],
            gain_alternative=[0.001, -0.003],
        )
    )
    fig = results2.precision_effect(data, title="Paired changes")
    try:
        ax = fig.axes[0]
        assert ax.get_xscale() == "asinh" and ax.get_xlim()[0] < -0.39
        lines = [
            line.get_xdata()
            for line in ax.lines
            if line.get_transform() == ax.transData and len(line.get_xdata()) == 2
        ]
        np.testing.assert_allclose(lines, [[-0.39, 0.001], [0.012, -0.003]])
        row = fig._report_tables["precision means"].iloc[0]
        assert row.tables == 2 and row.alternative == pytest.approx(-0.001)
        pd.testing.assert_frame_equal(data, fig._report_tables["paired table gains"])
    finally:
        plt.close(fig)
    with pytest.raises(ValueError, match="Duplicate"):
        results2.precision_effect(pd.concat([data, data]), title="Duplicate")
    with pytest.raises(ValueError, match="finite"):
        results2.precision_effect(data.assign(gain_alternative=np.nan), title="Missing")


def test_table_gain_axes_include_seed_extremes_and_preserve_id_order():
    data = pd.DataFrame(
        dict(
            credit=True,
            complete=True,
            arm=0,
            model=np.repeat(style.MODEL_ORDER[:2], 2),
            test_dataset_id=["b", "a"] * 2,
            gain=[0.02, -0.01, 0.003, 0.002],
            original=0.5,
            folds=5,
        )
    )
    seeds = data.assign(
        gain_seed42=data.gain,
        gain_seed43=[0.25, -0.01, 0.003, 0.002],
        gain_seed44=data.gain,
        beyond_noise=[False, True, True, True],
    )
    fig = results2.table_gains(data, seeds, track="pd", title="Repeated")
    try:
        left, right = fig.axes
        assert left.get_xlim() == right.get_xlim()
        assert left.get_xscale() == "asinh" and left.get_xlim()[1] > 0.25
        assert [x.get_text() for x in left.get_yticklabels()] == [
            style.table_axis_label(i) for i in ["a", "b"]
        ]
        assert left.yaxis_inverted()
    finally:
        plt.close(fig)


def test_full_context_requires_the_same_portfolios_in_both_arms():
    grid = pd.DataFrame(
        dict(
            track="pd",
            model="model",
            dataset_id=["a", "b"],
            full=False,
            gain=[0.01, 0.03],
            noncredit_gain=[-0.01, 0.02],
        )
    )
    pools = grid.assign(full=True, gain=[0.03, 0.04])
    table = pd.concat([grid, pools], ignore_index=True)
    row = campaign2.context_endpoint_summary(table).iloc[0]
    assert row.tables == row.paired == 2 and row.gain == pytest.approx(0.035)
    assert row.credit_minus_noncredit == pytest.approx(0.03)
    for partial in (table.iloc[:-1], table.assign(noncredit_gain=[0.0, 0.0, 0.01, np.nan])):
        row = campaign2.context_endpoint_summary(partial).iloc[0]
        assert row.tables == 2 and row.paired == 1 and pd.isna(row.credit_minus_noncredit)
        assert pd.isna(row.gain) and pd.isna(row.noncredit_gain)
    with pytest.raises(ValueError, match="Duplicate"):
        campaign2.context_endpoint_summary(pd.concat([table, pools]))
    assert campaign2.context_endpoint_summary(grid).empty
