"""Verify the mapping from table means to the central transfer figure."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.visualize import primary, results2, style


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
