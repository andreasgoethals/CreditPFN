"""Figures for the credit vs non-credit comparison (notebooks/general/03_domain_comparison)."""
from __future__ import annotations

import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data import domain_comparison as dc
from src.visualize import style


def property_table(tables: list[dict], track: str) -> pd.DataFrame:
    """Report pairwise Spearman correlations for predictors with missing observations.

    The campaign's descriptive inventory ranks the target once per table. For a
    predictor with missing rows, Spearman's rho requires reranking the target
    on the observed pairs. All other inventory properties keep their definitions.
    """
    with warnings.catch_warnings():
        # A constant column has an undefined correlation; the inventory drops those NaNs.
        warnings.filterwarnings("ignore", message="invalid value encountered in divide",
                                category=RuntimeWarning, module=r"numpy\.lib\._function_base_impl")
        frame = dc.property_table(tables, track)
    for i, table in enumerate(tables):
        numeric = table["X"].drop(columns=table["categorical"], errors="ignore").select_dtypes(include=np.number)
        target = pd.Series(table["y"], index=numeric.index)
        if not numeric.isna().any().any() and not target.isna().any():
            continue
        coefficients = []
        for _, predictor in numeric.items():
            observed = predictor.notna() & target.notna()
            x, y = predictor[observed], target[observed]
            if x.nunique() > 1 and y.nunique() > 1:
                coefficients.append(abs(x.corr(y, method="spearman")))
        strongest = pd.Series(coefficients, dtype=float).nlargest(5)
        frame.loc[i, ["max_abs_spearman", "top5_abs_spearman"]] = [strongest.max(), strongest.mean()]
    return frame


def _scatter(ax, frame, x, y):
    for group in style.DOMAIN_MARKERS:
        sub = frame[frame.group == group]
        if sub.empty:
            continue
        ax.scatter(sub[x], sub[y], s=style.POINT_SIZE, color=style.DOMAIN_COLORS[group],
                   marker=style.DOMAIN_MARKERS[group], alpha=style.POINT_ALPHA,
                   label=style.DOMAIN_LABELS[group], edgecolors="none")


def embedding_figure(embeddings: dict, title: str):
    """One panel per task: first two principal components of the standardised feature and
    target properties of every table, coloured by table group."""
    tracks = [t for t in ("pd", "lgd") if t in embeddings and not embeddings[t].empty]
    fig, axes = plt.subplots(1, len(tracks), squeeze=False, figsize=style.figsize(style.WIDTH_FULL, 0.45))
    for ax, track in zip(axes[0], tracks):
        emb = embeddings[track]
        _scatter(ax, emb, "pc1", "pc2")
        ax.set_xlabel(f"PC1 ({emb.pc1_explained.iloc[0]:.0%} of variance)")
        ax.set_ylabel(f"PC2 ({emb.pc2_explained.iloc[0]:.0%})")
        ax.set_title("PD and binary tables" if track == "pd" else "LGD and regression tables")
    axes[0, 0].legend()
    fig.suptitle(title)
    return fig


def property_figure(properties: dict[str, pd.DataFrame]):
    """Compare size matching, missingness and univariate signal on common scales by task."""
    names = {"log10_rows": "Rows (log10)", "missing_share": "Missing fraction",
             "max_abs_spearman": "Max. |Spearman ρ|"}
    fig, axes = plt.subplots(2, len(names), sharey="col", figsize=style.rows_figsize(2))
    rng = np.random.default_rng(0)
    medians = []
    for row, track in enumerate(("pd", "lgd")):
        frame = properties[track]
        axes[row, 0].set_ylabel(track.upper())
        for ax, (name, label) in zip(axes[row], names.items()):
            if row == 0:
                ax.set_title(label)
            for i, group in enumerate(style.DOMAIN_MARKERS):
                values = frame.loc[frame.group == group, name].astype(float).dropna()
                if values.empty:
                    continue
                ax.scatter(i + rng.uniform(-style.JITTER_WIDTH, style.JITTER_WIDTH, len(values)), values,
                           s=style.TABLE_POINT_SIZE, color=style.DOMAIN_COLORS[group],
                           marker=style.DOMAIN_MARKERS[group], alpha=style.POINT_ALPHA,
                           label=style.DOMAIN_LABELS[group])
                medians.append(dict(track=track, group=group, property=name, tables=len(values),
                                    median=values.median()))
                ax.hlines(values.median(), i - 0.3, i + 0.3, color=style.DOMAIN_COLORS[group],
                          lw=style.MEAN_CURVE_LINE)
            ax.set_xticks([])
            ax.set_xlim(-0.6, len(style.DOMAIN_MARKERS) - 0.4)
    axes[0, 0].legend()
    fig._report_tables = {"Property medians": pd.DataFrame(medians),
                          "Individual properties": pd.concat([frame.assign(track=track)
                              for track, frame in properties.items()], ignore_index=True)[
                              ["track", "dataset_id", "group", *names]]}
    fig.suptitle("Credit tables, matched controls and retention tables")
    return fig


def target_figure(tables_lgd: list[dict], properties_lgd: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=style.figsize(style.WIDTH_FULL, 0.45))
    grid = np.linspace(0, 1, 201)
    summaries = []
    for group in style.DOMAIN_MARKERS:
        curves = []
        for table in tables_lgd:
            if table["group"] != group:
                continue
            z = np.sort(dc.normalised_target(table["y"]))
            if not len(z) or not np.isfinite(z).all():
                raise ValueError("The sampled regression target must contain finite values")
            curves.append(np.searchsorted(z, grid, side="right") / len(z))
        if not curves:
            continue
        median = np.median(curves, axis=0)
        summaries.append(pd.DataFrame(dict(group=group, tables=len(curves), value=grid, median_cdf=median)))
        axes[0].plot(grid, median, color=style.DOMAIN_COLORS[group], linestyle=style.DOMAIN_LINES[group],
                     marker=style.DOMAIN_MARKERS[group], markevery=40, markersize=style.CONTEXT_MARKER_SIZE,
                     linewidth=style.MEAN_CURVE_LINE)
    axes[0].set_xlabel("Target, rescaled to [0, 1]")
    axes[0].set_ylabel("Cumulative share of rows")
    axes[0].set_xticks([0, 0.5, 1])
    axes[0].set_yticks([0, 0.5, 1])
    axes[0].set_title("Median cumulative share")
    # Each finite sample contains at least one observation at each observed bound.
    # Percentages span four orders of magnitude, so a linear scale hides the controls.
    mass = properties_lgd[["dataset_id", "group", "share_at_min", "share_at_max"]].copy()
    mass["min_pct"] = mass.share_at_min * 100
    mass["max_pct"] = mass.share_at_max * 100
    if not mass[["min_pct", "max_pct"]].gt(0).all().all():
        raise ValueError("Both observed target bounds must have positive mass")
    _scatter(axes[1], mass, "min_pct", "max_pct")
    axes[1].set_xscale("log")
    axes[1].set_yscale("log")
    # Use the same feasible range on both axes. Values are percentages, bounded by 100.
    lower = mass[["min_pct", "max_pct"]].min().min()
    low = 10. ** np.floor(np.log10(lower * .8))
    limits = (low, 100.)
    axes[1].set_xlim(*limits)
    axes[1].set_ylim(*limits)
    ticks = [v for v in (.01, .1, 1, 10, 100) if v >= low]
    for setter in (axes[1].set_xticks, axes[1].set_yticks):
        setter(ticks, [f"{value:g}" for value in ticks])
    axes[1].minorticks_off()
    axes[1].set_xlabel("At minimum (%, log scale)")
    axes[1].set_ylabel("At maximum (%, log scale)")
    axes[1].set_title("Point masses at the bounds")
    axes[1].legend(frameon=False, fontsize=style.ANNOTATION_SIZE, loc="upper right")
    fig._report_tables = {"Median cumulative shares": pd.concat(summaries, ignore_index=True),
                          "Target boundary mass": mass}
    fig.suptitle("LGD targets versus non-credit regression targets")
    return fig
