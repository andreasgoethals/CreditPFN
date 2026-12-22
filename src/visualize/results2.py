"""Second-campaign publication figures (RQ1-RQ3).

Every function takes the frames produced by ``src.visualize.campaign2`` and returns a matplotlib
figure, or ``None`` when its evidence does not exist yet, so a notebook states "no results yet"
instead of drawing an empty or partial figure. Colours, sizes and markers come from
``src.visualize.style``; each figure attaches the exact plotted values as ``_report_tables`` so the
notebook summary repeats every plotted number.

Units of analysis: a five-fold result is one value per held-out table (folds are averaged first,
and only tables with all five paired folds enter); seeds and partitions are never pooled as if
they were tables. Monitor curves are equal-table means of one fixed context/query split.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import AsinhNorm
from matplotlib.ticker import MaxNLocator, NullLocator

from src.data.dataset_names import display_name
from src.visualize import style
from src.visualize.campaign2 import (
    METRIC_LABELS,
    MONITOR_SCOPES,
    PROFILE_METRICS,
    SEED_LIST,
    SLOPE_QUANTITIES,
)
from src.visualize.primary import _limits, _position, effect_ticks, tick_label
from src.visualize.primary import primary_forest as primary_forest

TRACKS = ("pd", "lgd")
TRACK_NAME = {"pd": "PD", "lgd": "LGD"}
SCORE = {"pd": "AUC", "lgd": "R²"}


# ----------------------------------------------------------------------------- helpers
def _empty(frame) -> bool:
    return frame is None or not isinstance(frame, pd.DataFrame) or frame.empty


def _models(frame: pd.DataFrame, column: str = "model") -> list[str]:
    present = list(dict.fromkeys(frame[column].dropna()))
    return [m for m in style.MODEL_ORDER if m in present] + sorted(m for m in present
                                                                   if m not in style.MODEL_ORDER)


def _tracks(frames: dict) -> list[str]:
    return [t for t in TRACKS if not _empty(frames.get(t))]


def _report(fig, **tables):
    fig._report_tables = {name.replace("_", " "): frame.reset_index(drop=True)
                          for name, frame in tables.items() if not _empty(frame)}
    return fig


def _seed_text() -> str:
    return ", ".join(str(s) for s in SEED_LIST)


def _zero(ax, axis: str = "y") -> None:
    (ax.axhline if axis == "y" else ax.axvline)(0, **style.ZERO_LINE)


def _proxy_line(ax, label, **kwargs) -> None:
    """A legend entry without data (``finish_figure`` gathers labelled artists)."""
    ax.plot([], [], label=label, **kwargs)


def _proxy_point(ax, label, **kwargs) -> None:
    ax.scatter([], [], label=label, **kwargs)


def _jitter(n: int, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).uniform(-style.JITTER_WIDTH / 2, style.JITTER_WIDTH / 2, n)


def _model_proxies(ax, models) -> None:
    for model in models:
        _proxy_point(ax, model, color=style.model_color(model), s=style.POINT_SIZE)


def _height(rows: int, per_row: float) -> float:
    return min(style.MAX_HEIGHT, style.FIGURE_BAND + rows * per_row)


def _rows_axis(ax) -> None:
    """Log axis of processed rows with decade ticks only (milestones span less than 2 decades)."""
    from matplotlib.ticker import FixedLocator, LogFormatterSciNotation, NullFormatter
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator([1e6, 1e7, 1e8]))
    ax.xaxis.set_major_formatter(LogFormatterSciNotation())
    ax.xaxis.set_minor_formatter(NullFormatter())


def _plain_log_axis(ax, values) -> None:
    """Log axis of hours with plain 1-2-5 tick labels inside the data range."""
    from matplotlib.ticker import FixedLocator, FormatStrFormatter, NullFormatter
    ax.set_xscale("log")
    low, high = float(np.nanmin(values)), float(np.nanmax(values))
    ticks = [m * 10 ** e for e in range(-2, 5) for m in (1, 2, 5) if low / 1.5 <= m * 10 ** e <= high * 1.5]
    if len(ticks) > 4:
        ticks = ticks[::2]
    ax.xaxis.set_major_locator(FixedLocator(ticks or [low]))
    ax.xaxis.set_major_formatter(FormatStrFormatter("%g"))
    ax.xaxis.set_minor_formatter(NullFormatter())


# --------------------------------------------------------------- training monitor figures
def monitor_development(curves: pd.DataFrame, band: pd.DataFrame | None = None, *, title: str,
                        x: str = "successful_updates"):
    """Rows: task; columns: model. Change of the equal-table mean monitor score from update 0 on
    the held-out credit tables (solid), the run's own training tables (dashed) and the non-credit
    retention panel (dotted); optional band: range over three training seeds (held-out credit)."""
    if _empty(curves):
        return None
    tracks = [t for t in TRACKS if t in set(curves.track)]
    models = _models(curves)
    fig, axes = plt.subplots(len(tracks), len(models), sharex=True, sharey="row", squeeze=False,
                             figsize=(style.WIDTH_FULL, _height(len(tracks), style.ROW_HEIGHT * 1.2)))
    for r, track in enumerate(tracks):
        for c, model in enumerate(models):
            ax = axes[r, c]
            color = style.model_color(model)
            if not _empty(band):
                b = band[(band.track == track) & (band.model == model)].sort_values(x)
                if len(b):
                    ax.fill_between(b[x], b.low, b.high, color=color, alpha=style.SEED_BAND_ALPHA,
                                    linewidth=0)
            for scope in MONITOR_SCOPES:
                s = curves[(curves.track == track) & (curves.model == model) & (curves.scope == scope)]
                s = s.sort_values(x)
                if len(s):
                    ax.plot(s[x], s.change, color=color, linestyle=style.SCOPE_LINESTYLES[scope],
                            alpha=style.SCOPE_ALPHA[scope], linewidth=style.MEAN_CURVE_LINE * 0.7)
            _zero(ax)
            if r == 0:
                ax.set_title(model)
            if c == 0:
                ax.set_ylabel(f"{TRACK_NAME[track]} · Δ {SCORE[track]} × 10³")
                ax.yaxis.set_major_formatter(lambda value, _: tick_label(value))
            if r == len(tracks) - 1:
                if x == "successful_updates" and curves[x].max() > 0:
                    last = int(curves[x].max())
                    ax.set_xticks(sorted({0, last // 2, last}))
                ax.set_xlabel("Successful updates" if x == "successful_updates" else "Rows processed")
    for scope in MONITOR_SCOPES:
        if scope in set(curves.scope):
            _proxy_line(axes[0, 0], style.SCOPE_LABELS[scope], color=style.COLORS["mean"],
                        linestyle=style.SCOPE_LINESTYLES[scope])
    if not _empty(band):
        axes[0, 0].fill_between([], [], [], color=style.COLORS["untuned"], alpha=style.SEED_BAND_ALPHA * 2,
                                linewidth=0, label=f"Range over seeds {_seed_text()} (held-out credit)")
    axes[0, 0].legend()
    fig.suptitle(title)
    return _report(fig, monitor_curves=curves, seed_range=band)


def arm_styles(settings: pd.DataFrame, *, color_by: str = "label", linestyle_by: str | None = None,
               ordered: bool = True) -> pd.DataFrame:
    """Colour and line style per arm. The reference arm is always black and solid. Other arms are
    coloured by ``color_by``: the trainable-scope colours for ``trainable``, an ordered ramp
    (``ordered``) or the arm palette, which avoids the model hues. ``linestyle_by``:
    ``l2sp_lambda`` (E8) or ``rate_within_scope`` (E9: lower rate dashed, higher solid)."""
    if _empty(settings):
        return pd.DataFrame()
    arms = settings.copy()
    is_ref = arms.slug.eq("reference")
    # An arm without a value for ``color_by`` keeps the reference setting (E12's reference
    # episode size) and is drawn like the reference.
    is_ref = is_ref | arms[color_by].isna()
    keys = list(dict.fromkeys(arms.loc[~is_ref, color_by]))
    if color_by == "trainable":
        palette = {k: style.SCOPE_COLORS.get(k, style.color(k)) for k in keys}
    elif ordered:
        palette = style.ordered(sorted(keys))
    else:
        palette = {k: style.ARM_PALETTE[i % len(style.ARM_PALETTE)] for i, k in enumerate(keys)}
    arms["color"] = [style.COLORS["reference"] if ref else palette[key] for ref, key in zip(is_ref, arms[color_by])]
    if linestyle_by == "l2sp_lambda":
        arms["linestyle"] = [style.LAMBDA_LINESTYLES.get(float(v), "-") for v in arms.l2sp_lambda]
    elif linestyle_by == "rate_within_scope":
        rank = arms.groupby("trainable").learning_rate.rank(method="dense").astype(int) - 1
        arms["linestyle"] = [style.RATE_LINESTYLES[min(r, 1)] for r in rank]
    else:
        arms["linestyle"] = "-"
    arms.loc[is_ref, "linestyle"] = "-"
    # E12 has a reference episode size on a restricted corpus, distinct from E1.
    arms.loc[arms.slug.eq("reference"), "label"] = "Reference (E1)"
    return arms


def arm_trajectories(rows: list[dict], arms: pd.DataFrame, *, title: str):
    """Rows: the given panels (each a curve frame, x column and y label); columns: model. One line
    per arm, coloured and styled by ``arms`` (``arm_styles``)."""
    rows = [r for r in rows if not _empty(r.get("curves"))]
    if not rows or _empty(arms) or all(r["curves"].slug.eq("reference").all() for r in rows):
        return None
    models = _models(pd.concat([r["curves"] for r in rows]))
    same_x = len({r["x"] for r in rows}) == 1
    fig, axes = plt.subplots(len(rows), len(models), sharey="row", sharex=same_x, squeeze=False,
                             figsize=(style.WIDTH_FULL, _height(len(rows), style.ROW_HEIGHT * 1.2)))
    seen = set()
    for i, row in enumerate(rows):
        x = row["x"]
        for j, model in enumerate(models):
            ax = axes[i, j]
            sub = row["curves"][row["curves"].model == model]
            for spec in arms.itertuples():
                s = sub[(sub.slug == spec.slug) & (sub.arm == spec.arm)].sort_values(x)
                if s.empty:
                    continue
                seen.add((spec.slug, spec.arm))
                ax.plot(s[x], s.change, color=spec.color, linestyle=spec.linestyle,
                        linewidth=style.MEAN_CURVE_LINE * (0.85 if spec.slug == "reference" else 0.6),
                        marker="o" if x != "successful_updates" else None, markersize=2.5)
            if row.get("log_y"):
                ax.set_yscale("log")
            else:
                _zero(ax)
            if x != "successful_updates":
                _rows_axis(ax)
            if i == 0:
                ax.set_title(model)
            if j == 0:
                ax.set_ylabel(row["ylabel"])
            if not same_x or i == len(rows) - 1:
                ax.set_xlabel(row.get("xlabel", "Successful updates" if x == "successful_updates"
                                      else "Rows processed"))
    for spec in arms.itertuples():
        if (spec.slug, spec.arm) in seen:
            _proxy_line(axes[0, 0], spec.label, color=spec.color, linestyle=spec.linestyle)
    axes[0, 0].legend()
    fig.suptitle(title)
    return _report(fig, **{f"panel {i + 1} {r['ylabel']}": r["curves"] for i, r in enumerate(rows)})


# ------------------------------------------------------------------- RQ1 endpoint figures
#: Marker per training policy. Squares are reserved for the non-credit control (E4).
REFERENCE_MARKER = style.POLICY_MARKERS["FP16"]
ALTERNATIVE_MARKER = style.POLICY_MARKERS["BF16"]


def _sparse_ticks(low: float, high: float) -> list[float]:
    """Thin the project's effect ticks for a narrow panel, keeping zero and the outer values."""
    gap = float(_position(high) - _position(low)) / (style.CONTINUOUS_TICKS + 1)
    kept = [0.0]
    for value in sorted((v for v in effect_ticks(low, high) if v != 0), key=abs, reverse=True):
        # A one-digit positive label fits closer to zero than a long negative label.
        if all(abs(float(_position(value) - _position(tick))) >=
               (gap / 2 if tick == 0 and len(tick_label(value)) == 1 else gap) for tick in kept):
            kept.append(value)
    return sorted(kept)


def _effect_axis(ax, low: float, high: float, ticks: list[float]) -> None:
    """Asinh axis of score changes, labelled in thousandths."""
    ax.set_xscale("asinh", linear_width=style.EFFECT_LINEAR_WIDTH)
    ax.set_xlim(low, high)
    ax.set_xticks(ticks, [tick_label(v) for v in ticks])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.grid(axis="x", alpha=0.25)


def _finite(values) -> np.ndarray:
    values = np.asarray(values, dtype=float).ravel()
    return values[np.isfinite(values)]


def table_gains(gains: pd.DataFrame, seeds: pd.DataFrame | None = None, *, track: str, title: str):
    """Columns: model; rows: held-out credit tables in table-ID order. Five-fold gain of CPT over
    the original model per table (seed 42, E1) on one asinh axis shared by all models. With E2, a
    line spans the seeds' gains and a filled marker means that all seeds agree in sign and that
    the smallest absolute gain exceeds their range. Without complete seeds a marker stays open."""
    if _empty(gains):
        return None
    g = gains[gains.credit & gains.complete & (gains.arm == 0)]
    if g.empty:
        return None
    if g.duplicated(["model", "test_dataset_id"]).any() or not np.isfinite(g.gain).all():
        raise ValueError("Expected one finite E1 change per model and held-out table")
    models = _models(g)
    order = sorted(g.test_dataset_id.unique())
    ypos = {t: i for i, t in enumerate(order)}
    has_seeds = not _empty(seeds)
    columns = [c for c in seeds.columns if c.startswith("gain_seed")] if has_seeds else []
    used, spans = [], {}
    plotted = list(_finite(g.gain))
    partial = False
    for model in models:
        spans[model] = []
        if not has_seeds:
            continue
        ids = g.loc[g.model == model, "test_dataset_id"]
        s = seeds[(seeds.model == model) & seeds.credit & seeds.test_dataset_id.isin(ids)]
        if s.test_dataset_id.duplicated().any():
            raise ValueError("Duplicate E2 seed range for a held-out table")
        partial = partial or len(s) != len(ids)
        used.append(s.assign(panel=model))
        stable = s.beyond_noise.isin([True])
        for table, beyond, row in zip(s.test_dataset_id, stable, s[columns].to_numpy(dtype=float)):
            values = _finite(row)
            if table not in ypos or not len(values):
                continue
            complete = len(values) == len(SEED_LIST)
            partial = partial or not complete
            spans[model].append((table, values.min(), values.max(), bool(beyond) and complete))
            plotted += [values.min(), values.max()]
    low, high = _limits(plotted)
    ticks = _sparse_ticks(low, high)
    # One extra row of height holds the second line of the axis label.
    fig, axes = plt.subplots(1, len(models), sharex=True, sharey=True, squeeze=False,
                             figsize=(style.WIDTH_FULL, _height(len(order) + 1, style.TABLE_ROW_HEIGHT)))
    for ax, model in zip(axes[0], models):
        color = style.model_color(model)
        sub = g[g.model == model]
        _zero(ax, "x")
        for table, start, end, _ in spans[model]:
            ax.hlines(ypos[table], start, end, color=color, linewidth=style.INTERVAL_LINE)
        filled = sub.test_dataset_id.isin({table for table, _, _, beyond in spans[model] if beyond})
        y = sub.test_dataset_id.map(ypos)
        ax.scatter(sub.gain[filled], y[filled], s=style.POINT_SIZE, facecolors=color,
                   edgecolors=color, linewidths=0.8, zorder=3)
        ax.scatter(sub.gain[~filled], y[~filled], s=style.POINT_SIZE, facecolors=style.HOLLOW_FACE,
                   edgecolors=color, linewidths=0.8, zorder=3)
        ax.axvline(sub.gain.mean(), **{**style.BASELINE_LINE, "color": color})
        ax.set_title(model)
        ax.set_xlabel(f"Δ {SCORE[track]} × 10³\n(asinh scale)")
    for ax in axes[0]:
        _effect_axis(ax, low, high, ticks)
    first = axes[0, 0]
    first.set_yticks(range(len(order)),
                     [style.table_axis_label(t).removesuffix(" (LGD)") for t in order])
    first.set_ylim(len(order) - 0.3, -0.7)
    ink = style.COLORS["mean"]
    if has_seeds:
        _proxy_point(first, "Consistent beyond seed spread", color=ink, s=style.POINT_SIZE)
        _proxy_point(first, "Other seed patterns", facecolors=style.HOLLOW_FACE, edgecolors=ink,
                     linewidths=0.8, s=style.POINT_SIZE)
        _proxy_line(first, "Range over available seeds" if partial else f"Range over seeds {_seed_text()}",
                    color=ink, linewidth=style.INTERVAL_LINE)
    else:
        _proxy_point(first, "Seed 42 (E1), stability not assessed", facecolors=style.HOLLOW_FACE,
                     edgecolors=ink, linewidths=0.8, s=style.POINT_SIZE)
    _proxy_line(first, "Equal-table mean (seed 42)", **{**style.BASELINE_LINE, "color": ink})
    first.legend()
    fig.suptitle(title)
    return _report(fig, per_table_gain=g[["model", "test_dataset_id", "gain", "original", "folds"]],
                   seed_gains=pd.concat(used) if used else None)


OUTCOME_LABELS = {"roc_auc": "AUC", "brier_score": "Brier score", "r2": "R²", "crps": "CRPS"}


ADAPTATION_ROWS = (("cpt_change", "CPT − original"), ("finetune_change", "FT − original"),
                   ("cpt_after_finetune", "CPT+FT − FT"))


def precision_effect(paired: pd.DataFrame, *, title: str):
    """Columns: task; rows: model. Five-fold credit gains under the two matched training policies.
    Small markers joined by a thin line show one table under both policies. Larger outlined
    markers show the equal-table means, E1 above and E3 below the tables."""
    if _empty(paired):
        return None
    if paired.duplicated(["track", "model", "policy", "test_dataset_id"]).any():
        raise ValueError("Duplicate E3 table and policy")
    if not np.isfinite(paired[["gain_reference", "gain_alternative"]].to_numpy(dtype=float)).all():
        raise ValueError("E3 requires two finite gains for each paired table")
    if (paired.groupby(["track", "model"]).policy.nunique() != 1).any():
        raise ValueError("Expected one E3 alternative per model and task")
    summary = (paired.groupby(["track", "model", "policy"])
               .agg(reference=("gain_reference", "mean"), alternative=("gain_alternative", "mean"),
                    tables=("test_dataset_id", "nunique")).reset_index())
    tracks = [track for track in TRACKS if track in set(summary.track)]
    if not tracks:
        return None
    models = _models(summary)
    fig, axes = plt.subplots(1, len(tracks), squeeze=False, sharey=True,
                             figsize=(style.WIDTH_FULL, _height(len(models), style.ROW_HEIGHT / 2)))
    ink = style.COLORS["mean"]
    for ax, track in zip(axes[0], tracks):
        _zero(ax, "x")
        for boundary in range(len(models) - 1):
            ax.axhline(boundary + 0.5, color=style.CONNECTOR_COLOR, linewidth=style.CONNECTOR_LINE)
        plotted, drawn = [], set()
        for row in summary[summary.track == track].itertuples():
            y = models.index(row.model)
            color = style.model_color(row.model)
            tables = paired[(paired.track == track) & (paired.model == row.model)
                            & (paired.policy == row.policy)]
            pairs = tables[["gain_reference", "gain_alternative"]].to_numpy(dtype=float)
            drawn.add(row.model)
            plotted += list(pairs.ravel())
            top, bottom = y - style.POLICY_OFFSET, y + style.POLICY_OFFSET
            ax.plot(pairs.T, [top, bottom], color=style.CONNECTOR_COLOR, linewidth=style.CONNECTOR_LINE,
                    zorder=1)
            for column, lane, marker in ((0, top, REFERENCE_MARKER), (1, bottom, ALTERNATIVE_MARKER)):
                ax.scatter(pairs[:, column], np.full(len(pairs), lane), s=style.TABLE_MARKER_SIZE,
                           color=color, marker=marker, alpha=style.POINT_ALPHA, linewidths=0, zorder=2)
            for mean, lane, marker in (
                (row.reference, y - style.STRIP_MEAN_OFFSET, REFERENCE_MARKER),
                (row.alternative, y + style.STRIP_MEAN_OFFSET, ALTERNATIVE_MARKER),
            ):
                ax.scatter([mean], [lane], s=style.POINT_SIZE, color=color, marker=marker,
                           edgecolors=ink, linewidths=style.CONNECTOR_LINE, zorder=3)
        for y, model in enumerate(models):
            if model not in drawn:
                ax.text(0.5, y, "no paired estimate", transform=ax.get_yaxis_transform(), ha="center",
                        va="center", fontsize=style.ANNOTATION_SIZE, color=style.COLORS["annotation"])
        low, high = _limits(plotted)
        _effect_axis(ax, low, high, effect_ticks(low, high))
        ax.set_yticks(range(len(models)), models)
        ax.set_ylim(len(models) - 0.5, -0.5)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="y", visible=False)
        ax.set_title(TRACK_NAME[track])
        ax.set_xlabel(f"Δ {SCORE[track]} × 10³ (asinh scale)")
    first = axes[0, 0]
    for label, marker in (("E1 mean (FP16)", REFERENCE_MARKER),
                          ("E3 mean (BF16 or FP32)", ALTERNATIVE_MARKER)):
        _proxy_point(first, label, color=ink, marker=marker, s=style.POINT_SIZE)
    _proxy_line(first, "One table under both policies", color=style.CONNECTOR_COLOR,
                linewidth=style.CONNECTOR_LINE, marker=REFERENCE_MARKER,
                markersize=style.TABLE_MARKER_SIZE ** 0.5, markerfacecolor=ink, markeredgewidth=0)
    first.legend()
    fig.suptitle(title)
    return _report(fig, precision_means=summary, paired_table_gains=paired)


def adaptation_by_size(table: pd.DataFrame, *, title: str):
    """E5, with a separate strip per model. Keep every portfolio and give its mean a separate lane.

    The labelled-pool size bands remain in the accompanying table. The horizontal asinh scale
    preserves the sign and zero while keeping both small differences and large losses visible.
    """
    if _empty(table) or "context_rows" not in table:
        return None
    tracks = [t for t in TRACKS if t in set(table.track)]
    models = _models(table)
    if table.duplicated(["track", "model", "dataset_id"]).any():
        raise ValueError("Expected one E5 contrast per held-out table and model")
    columns = [column for column, _ in ADAPTATION_ROWS]
    means = table.groupby(["track", "model"])[columns].mean().reset_index()
    fig, axes = plt.subplots(len(ADAPTATION_ROWS), len(tracks), squeeze=False, sharex="col", sharey=True,
                             figsize=style.rows_figsize(len(ADAPTATION_ROWS)))
    for c, track in enumerate(tracks):
        sub = table[table.track == track]
        for r, (column, label) in enumerate(ADAPTATION_ROWS):
            ax = axes[r, c]
            _zero(ax, "x")
            ax.set_xscale("asinh", linear_width=style.EFFECT_LINEAR_WIDTH)
            ax.set_yticks(range(len(models)), models)
            ax.set_ylim(len(models) - .35, -.6)
            ax.grid(axis="y", visible=False)
            ax.set_title(f"{TRACK_NAME[track]} · {label}")
            for k, model in enumerate(models):
                values = sub.loc[sub.model == model, column].dropna().sort_values().to_numpy()
                if not len(values):
                    continue
                # Cycle through three vertical positions so close neighbours stay distinct.
                offsets = np.resize(np.linspace(*style.STRIP_OFFSETS, 3), len(values))
                color = style.model_color(model)
                ax.scatter(values, k + offsets, s=style.TABLE_MARKER_SIZE, color=color,
                           alpha=style.POINT_ALPHA, linewidths=0)
                ax.scatter(values.mean(), k + style.STRIP_MEAN_OFFSET, color=color, marker=style.MEAN_MARKER,
                           edgecolors=style.COLORS["mean"], linewidths=style.CONNECTOR_LINE, s=style.POINT_SIZE)
        bottom = axes[-1, c]
        low, high = bottom.get_xlim()
        ticks = [v for v in style.EFFECT_TICKS if low <= v <= high]
        bottom.set_xticks(ticks, [f"{v*1000:g}" for v in ticks])
        bottom.xaxis.set_minor_locator(NullLocator())
        bottom.set_xlabel(f"Δ {SCORE[track]} × 10³ (asinh scale)")
    ink = style.COLORS["mean"]
    _proxy_point(axes[0, 0], "Held-out table", color=ink, s=style.TABLE_MARKER_SIZE)
    _proxy_point(axes[0, 0], "Equal-table mean", color=ink, marker=style.MEAN_MARKER, s=style.POINT_SIZE)
    axes[0, 0].legend()
    fig.suptitle(title)
    return _report(fig, per_table=table, equal_table_means=means)


def leaderboard(board: pd.DataFrame, *, track: str, title: str):
    """Three panels sharing the method rows (sorted by Elo): TabArena-style Elo with its 95%
    table-bootstrap interval (anchor = 1000, dotted), the normalized score (1 = best method on
    every table, 0 = at or below the median method) and improvability (mean relative error gap to
    the best method of each fold, with its 95% interval). Colour: base model or baseline; marker:
    adaptation (hollow without CPT, filled with CPT; circle without and square with fine-tuning)."""
    if _empty(board):
        return None
    from src.visualize.campaign2 import LEADERBOARD_ANCHOR, LEADERBOARD_ERROR
    board = board.sort_values("elo", ascending=False).reset_index(drop=True)
    n = len(board)
    fig, axes = plt.subplots(1, 3, sharey=True, squeeze=False, gridspec_kw=dict(width_ratios=[1.5, 1, 1]),
                             figsize=(style.WIDTH_FULL, _height(n, style.LEADERBOARD_ROW) + 0.35))
    y = np.arange(n)
    for row in board.itertuples():
        variant = row.variant if row.variant in style.VARIANT_MARKERS else "baseline"
        color = style.BASELINE_COLORS.get(row.method, style.model_color(row.base))
        face = color if style.VARIANT_FILLED[variant] else style.HOLLOW_FACE
        marker = dict(marker=style.VARIANT_MARKERS[variant], s=style.POINT_SIZE, facecolors=face,
                      edgecolors=color, linewidths=0.8, zorder=3)
        i = row.Index
        axes[0, 0].plot([row.elo_low, row.elo_high], [i, i], color=color, linewidth=style.INTERVAL_LINE)
        axes[0, 0].scatter([row.elo], [i], **marker)
        axes[0, 1].scatter([row.normalized_score], [i], **marker)
        axes[0, 2].plot([100 * row.improvability_low, 100 * row.improvability_high], [i, i], color=color,
                        linewidth=style.INTERVAL_LINE)
        axes[0, 2].scatter([100 * row.improvability], [i], **marker)
    axes[0, 0].axvline(1000, **style.ZERO_LINE)
    axes[0, 0].set_yticks(y, board.method)
    axes[0, 0].set_ylim(n - 0.5, -0.5)
    axes[0, 0].set_xlabel(f"Elo ({LEADERBOARD_ANCHOR[track].lower()} = 1000)")
    axes[0, 1].set_xlabel("Normalized score")
    axes[0, 1].set_xlim(-0.05, 1.05)
    axes[0, 2].set_xlabel("Improvability (%)")
    axes[0, 2].set_xlim(left=0)
    for ax in axes[0]:
        ax.grid(axis="x", alpha=0.25)
    variants = [v for v in style.VARIANT_LABELS if v in set(board.variant) or (v == "baseline")]
    for v in variants:
        _proxy_point(axes[0, 0], style.VARIANT_LABELS[v], marker=style.VARIANT_MARKERS[v], s=style.POINT_SIZE,
                     facecolors=style.COLORS["mean"] if style.VARIANT_FILLED[v] else style.HOLLOW_FACE,
                     edgecolors=style.COLORS["mean"], linewidths=0.8)
    _proxy_line(axes[0, 0], "95% table-bootstrap interval", color=style.COLORS["mean"], linewidth=style.INTERVAL_LINE)
    axes[0, 0].legend()
    fig.suptitle(title)
    return _report(fig, leaderboard=board.assign(error=LEADERBOARD_ERROR[track][1]))


def metric_profile_heatmap(profiles: dict, *, title: str):
    """One panel per task: models (rows) × metrics (columns). Colour and text: share and count of
    complete held-out tables on which CPT improved the metric. The mean improvements, whose scales
    differ by orders of magnitude between metrics, are in the attached table."""
    tracks = _tracks(profiles)
    if not tracks:
        return None
    fig, axes = plt.subplots(len(tracks), 1, squeeze=False,
                             figsize=(style.WIDTH_FULL, _height(len(tracks), style.ROW_HEIGHT * 1.15)))
    cmap = plt.get_cmap(style.CMAP_SHARE)
    image = None
    for ax, track in zip(axes[:, 0], tracks):
        p = profiles[track]
        models = _models(p)
        metrics = [m for m in PROFILE_METRICS.get(track, METRIC_LABELS) if m in set(p.metric)]
        share = np.full((len(models), len(metrics)), np.nan)
        for i, model in enumerate(models):
            for j, metric in enumerate(metrics):
                row = p[(p.model == model) & (p.metric == metric)]
                if row.empty:
                    continue
                row = row.iloc[0]
                share[i, j] = row.tables_improved / row.tables
                red, green, blue, _ = cmap(share[i, j])
                ink = style.GRID_TEXT_LIGHT if .299 * red + .587 * green + .114 * blue < .5 else style.GRID_TEXT_DARK
                ax.text(j, i, f"{int(row.tables_improved)}/{int(row.tables)}",
                        ha="center", va="center", fontsize=style.ANNOTATION_SIZE, color=ink)
        image = ax.imshow(np.ma.masked_invalid(share), cmap=cmap, vmin=0, vmax=1, aspect="auto")
        ax.set_xticks(range(len(metrics)), [METRIC_LABELS[m] for m in metrics])
        ax.set_yticks(range(len(models)), models)
        ax.tick_params(length=0)
        ax.grid(False)
        ax.set_title(TRACK_NAME[track])
    fig.colorbar(image, ax=axes[:, 0].tolist(), label="Share of tables improved", shrink=0.85)
    fig.suptitle(title)
    return _report(fig, **{f"{TRACK_NAME[t]} metric profile": profiles[t] for t in tracks})


def precision_agreement(agreement: pd.DataFrame, *, title: str, threshold: float = 0.9):
    """Median and range of update-zero gradient cosines per measured policy and model."""
    if _empty(agreement) or not np.isfinite(agreement.gradient_cosine.to_numpy(dtype=float)).any():
        return None
    tracks = [t for t in TRACKS if t in set(agreement.track)]
    precisions = sorted(agreement.precision.unique())
    palette = style.ordered(list(style.POLICY_MARKERS))
    markers = style.POLICY_MARKERS
    fig, axes = plt.subplots(1, len(tracks), squeeze=False, sharex=True, sharey=True,
                             figsize=style.figsize(style.WIDTH_FULL, 0.52))
    models = _models(agreement)
    offsets = np.linspace(-0.24, 0.24, len(precisions)) if len(precisions) > 1 else [0.0]
    for ax, track in zip(axes[0], tracks):
        sub = agreement[agreement.track == track].dropna(subset=["gradient_cosine"])
        for i, model in enumerate(models):
            for offset, precision in zip(offsets, precisions):
                v = sub[(sub.model == model) & (sub.precision == precision)].gradient_cosine.to_numpy()
                if len(v):
                    color = palette.get(precision, style.color(precision))
                    ax.hlines(i + offset, v.min(), v.max(), color=color, linewidth=style.INTERVAL_LINE)
                    ax.scatter(np.median(v), i + offset, s=style.POINT_SIZE, color=color,
                               marker=markers.get(precision, "D"), linewidths=0, zorder=3)
        ax.axvline(threshold, color=style.COLORS["mean"], linestyle="--", linewidth=0.8)
        ax.axvline(1.0, **style.ZERO_LINE)
        ax.set_yticks(range(len(models)), models)
        ax.set_ylim(len(models) - 0.5, -0.5)
        ax.set_xlim(min(-0.05, float(agreement.gradient_cosine.min()) - 0.05), 1.04)
        ax.set_title(TRACK_NAME[track])
        ax.set_xlabel("Cosine with the FP32 gradient")
    for precision in precisions:
        _proxy_point(axes[0, 0], precision, color=palette.get(precision, style.color(precision)),
                     marker=markers.get(precision, "D"), s=style.POINT_SIZE)
    _proxy_line(axes[0, 0], f"Cosine {threshold:g}", color=style.COLORS["mean"], linestyle="--", linewidth=0.8)
    axes[0, 0].legend()
    fig.suptitle(title)
    summary = (agreement.groupby(["track", "model", "precision", "role"]).gradient_cosine
               .agg(tables="size", compared="count", minimum="min", median="median", maximum="max",
                    below_threshold=lambda v: int((v < threshold).sum())).reset_index())
    return _report(fig, precision_summary=summary, precision_agreement=agreement)


# ------------------------------------------------------------------- RQ2 figures
def tradeoff(overview: pd.DataFrame, *, track: str, title: str):
    """One panel per model. Equal-table mean five-fold gain on the non-credit retention panel against
    the gain on held-out credit tables, per arm of E1, E8 and E9. Colour: trainable scope; marker:
    L2-SP strength (squares: adapter or frozen scopes); size grows with the learning rate; lines
    join the learning rates of one scope and strength."""
    if _empty(overview):
        return None
    o = overview.dropna(subset=["credit_mean", "retention_mean"])
    if o.slug.isin(["update_size_anchoring", "scope"]).sum() == 0:
        return None
    models = _models(o)
    rates = sorted(o.learning_rate.unique())
    size = dict(zip(rates, np.linspace(*style.SIZE_RANGE, len(rates)))) if len(rates) > 1 else {rates[0]: 20}
    ncols = 2 if len(models) > 1 else 1
    nrows = int(np.ceil(len(models) / ncols))
    fig, axes = plt.subplots(nrows, ncols, squeeze=False,
                             figsize=(style.WIDTH_FULL, _height(nrows, style.ROW_HEIGHT * 1.25)))
    for ax in axes.ravel()[len(models):]:
        ax.set_visible(False)
    for ax, model in zip(axes.ravel(), models):
        sub = o[o.model == model]
        for (scope, lam), s in sub.groupby(["trainable", "l2sp_lambda"]):
            s = s.sort_values("learning_rate")
            color = style.SCOPE_COLORS.get(scope, style.color(scope))
            marker = style.LAMBDA_MARKERS.get(lam, "o") if scope == "all" else "s"
            ax.plot(s.credit_mean, s.retention_mean, color=color, linewidth=0.6, alpha=0.7)
            ax.scatter(s.credit_mean, s.retention_mean, s=[size[v] for v in s.learning_rate], color=color,
                       marker=marker, edgecolors="none", alpha=style.FILLED_ALPHA, zorder=3)
        _zero(ax)
        _zero(ax, "x")
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.set_title(model)
    for k, ax in enumerate(axes.ravel()[:len(models)]):
        if k + ncols >= len(models):
            ax.set_xlabel(f"Held-out credit Δ {SCORE[track]}")
        if k % ncols == 0:
            ax.set_ylabel(f"Retention Δ {SCORE[track]}")
    for scope in [s for s in style.SCOPE_COLORS if s in set(o.trainable)]:
        _proxy_point(axes[0, 0], style.SCOPE_NAMES[scope], color=style.SCOPE_COLORS[scope], marker="s"
                     if scope != "all" else "o", s=20)
    for lam in sorted(o[o.trainable == "all"].l2sp_lambda.unique()):
        _proxy_point(axes[0, 0], f"L2-SP λ = {lam:g}", color=style.COLORS["untuned"],
                     marker=style.LAMBDA_MARKERS.get(lam, "o"), s=20)
    if len(rates) > 1:
        _proxy_point(axes[0, 0], f"Learning rate {min(rates):.0e} (smallest marker)", color=style.COLORS["untuned"],
                     s=min(size.values()))
        _proxy_point(axes[0, 0], f"Learning rate {max(rates):.0e} (largest marker)", color=style.COLORS["untuned"],
                     s=max(size.values()))
    axes[0, 0].legend()
    fig.suptitle(title)
    return _report(fig, arms=o[["slug", "arm", "label", "model", "trainable", "learning_rate", "l2sp_lambda",
                                "credit_mean", "retention_mean", "credit_tables", "retention_tables"]])


# ------------------------------------------------------------------- RQ3 figures
def arm_gains(table: pd.DataFrame, order: list[str], *, track: str, title: str):
    """Rows: arms (in ``order``); panels: held-out credit tables and non-credit retention panel.
    Per model, the equal-table mean five-fold gain (marker) and the interquartile range over
    tables (line)."""
    if _empty(table):
        return None
    order = [label for label in order if label in set(table.label)]
    if len(order) < 2:
        return None
    panels = [(True, "Held-out credit tables")] + ([(False, "Non-credit retention panel")]
                                                   if (~table.credit).any() else [])
    models = _models(table)
    ypos = {label: len(order) - 1 - i for i, label in enumerate(order)}
    fig, axes = plt.subplots(1, len(panels), sharey=True, squeeze=False,
                             figsize=(style.WIDTH_FULL, _height(max(len(order), 5), style.ARM_ROW_HEIGHT)))
    rows = []
    for ax, (credit, name) in zip(axes[0], panels):
        sub = table[table.credit == credit]
        for model in models:
            color = style.model_color(model)
            stats = (sub[sub.model == model].groupby("label").gain
                     .agg(mean="mean", q1=lambda g: g.quantile(.25), q3=lambda g: g.quantile(.75),
                          tables="size", improved=lambda g: int((g > 0).sum())).reset_index())
            stats = stats[stats.label.isin(ypos)]
            y = stats.label.map(ypos) - style.MODEL_DODGE.get(model, 0)   # first model on top
            ax.hlines(y, stats.q1, stats.q3, color=color, linewidth=1.0)
            ax.scatter(stats["mean"], y, color=color, s=style.POINT_SIZE * 0.8, zorder=3)
            rows.append(stats.assign(model=model, tables_group=name))
        _zero(ax, "x")
        ax.set_title(name)
        ax.set_xlabel(f"Δ {SCORE[track]} (CPT − original)")
        ax.grid(axis="x", alpha=0.25)
    axes[0, 0].set_yticks([ypos[label] for label in order], order)
    for y in range(len(order) - 1):
        for ax in axes[0]:
            ax.axhline(y + 0.5, color=style.CONNECTOR_COLOR, linewidth=0.4)
    _model_proxies(axes[0, 0], models)
    _proxy_line(axes[0, 0], "Interquartile range over tables", color=style.COLORS["untuned"], linewidth=1.0)
    axes[0, 0].legend()
    fig.suptitle(title)
    return _report(fig, arm_summary=pd.concat(rows) if rows else None)


def episode_matched_context(gains: pd.DataFrame, *, title: str):
    """Columns: model. Equal-table mean gain over the original model at the same inference context
    (2,048 rows, 8,192 rows, the full pool) against the training-episode size of E12."""
    if _empty(gains):
        return None
    models = _models(gains)
    contexts = [c for c in ("2048", "8192", "full") if c in set(gains.context)]
    palette = style.ordered(contexts)
    names = {"2048": "2,048 context rows", "8192": "8,192 context rows", "full": "Full context pool"}
    fig, axes = plt.subplots(1, len(models), sharey=True, sharex=True, squeeze=False,
                             figsize=style.figsize(style.WIDTH_FULL, 0.36))
    summary = (gains.groupby(["model", "episode_rows", "context"]).gain
               .agg(mean="mean", tables="size", improved=lambda g: int((g > 0).sum())).reset_index())
    for ax, model in zip(axes[0], models):
        for context in contexts:
            s = summary[(summary.model == model) & (summary.context == context)].sort_values("episode_rows")
            ax.plot(s.episode_rows, s["mean"], color=palette[context], marker="o", markersize=3, linewidth=1.0)
        _zero(ax)
        ax.set_xscale("log", base=2)
        ticks = [v for v in sorted(gains.episode_rows.unique()) if float(np.log2(v)).is_integer()]
        ax.set_xticks(ticks, [f"{int(v) // 1024}k" for v in ticks])
        ax.minorticks_off()
        ax.set_title(model)
        ax.set_xlabel("Episode rows")
    axes[0, 0].set_ylabel("Δ AUC (CPT − original)")
    for context in contexts:
        _proxy_line(axes[0, 0], names[context], color=palette[context], marker="o", markersize=3)
    axes[0, 0].legend()
    fig.suptitle(title)
    return _report(fig, summary=summary)


def context_curves(table: pd.DataFrame, curve: pd.DataFrame, *, title: str):
    """Compare E1 and E4 against the original on the common E6 grid used for slopes."""
    if _empty(table) or _empty(curve):
        return None
    cv = curve[curve.fixed_cohort]
    tracks = [k for k in TRACKS if k in set(cv.track)]
    if not tracks:
        return None
    models = _models(cv)
    fig, axes = plt.subplots(len(tracks), len(models), sharex="row", sharey="row", squeeze=False,
                             figsize=style.rows_figsize(len(tracks)))
    ink = style.COLORS["mean"]
    for r, track in enumerate(tracks):
        for c, model in enumerate(models):
            ax = axes[r, c]
            m = cv[(cv.track == track) & (cv.model == model)].sort_values("context_rows")
            if m.empty:
                ax.set_visible(False)
                continue
            x = m.context_rows.to_numpy()
            color = style.model_color(model)
            _zero(ax)
            ax.fill_between(x, m.q25, m.q75, color=color, alpha=style.SEED_BAND_ALPHA, linewidth=0)
            ax.plot(x, m.gain, color=color, linewidth=style.MEAN_CURVE_LINE, marker="o",
                    markersize=style.CONTEXT_MARKER_SIZE)
            if "noncredit_gain" in m and m.noncredit_gain.notna().any():
                ax.plot(x, m.noncredit_gain, color=ink, linewidth=style.INTERVAL_LINE,
                        linestyle=style.START_LINESTYLES["noncredit_cpt"], marker=style.CONTRAST_MARKER,
                        markersize=style.CONTEXT_MARKER_SIZE, markerfacecolor=style.HOLLOW_FACE)
            ax.set_xscale("log", base=2)
            loc = np.unique(np.linspace(0, len(x) - 1, min(len(x), 3)).round().astype(int))
            ax.set_xticks(x[loc], [f"{v:g}" for v in x[loc]])
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
            ax.yaxis.set_major_formatter(lambda value, _: f"{1000 * value:g}")
            if r == 0:
                ax.set_title(model)
        axes[r, 0].set_ylabel(f"{TRACK_NAME[track]} · Δ {SCORE[track]} × 10³")
    for ax in axes[-1]:
        ax.set_xlabel("Context rows")
    first = next(ax for ax in axes.flat if ax.get_visible())
    _proxy_line(first, "Credit CPT", color=ink, marker="o", markersize=style.CONTEXT_MARKER_SIZE,
                linewidth=style.MEAN_CURVE_LINE)
    if "noncredit_gain" in cv and cv.noncredit_gain.notna().any():
        _proxy_line(first, "Non-credit CPT", color=ink, marker=style.CONTRAST_MARKER,
                    markerfacecolor=style.HOLLOW_FACE, markersize=style.CONTEXT_MARKER_SIZE,
                    linewidth=style.INTERVAL_LINE, linestyle=style.START_LINESTYLES["noncredit_cpt"])
    first.fill_between([], [], [], color=ink, linewidth=0, alpha=style.SEED_BAND_ALPHA,
                       label="Credit CPT, middle 50% of tables")
    first.legend()
    fig.suptitle(title)
    return _report(fig, fixed_cohort_curve=cv)


def context_slopes(summary: pd.DataFrame, *, title: str):
    """One panel per task: per model, the equal-table mean slope of the gain per doubling of the
    labelled context, with its 95% bootstrap interval over tables, for each E6 quantity (marker)."""
    if _empty(summary):
        return None
    tracks = [t for t in TRACKS if t in set(summary.track)]
    quantities = [q for q in SLOPE_QUANTITIES if q in set(summary.quantity)]
    fig, axes = plt.subplots(1, len(tracks), squeeze=False, sharey=True,
                             figsize=style.figsize(style.WIDTH_FULL, 0.42))
    models = _models(summary)
    offsets = dict(zip(quantities, np.linspace(-0.27, 0.27, len(quantities)) if len(quantities) > 1 else [0.0]))
    markers = dict(zip(quantities, style.CONDITION_MARKERS.values()))
    for ax, track in zip(axes[0], tracks):
        frame = summary[summary.track == track]
        for i, model in enumerate(models):
            color = style.model_color(model)
            for _, row in frame[frame.model == model].iterrows():
                y = i + offsets[row.quantity]
                ax.plot([row.low, row.high], [y, y], color=color, linewidth=style.INTERVAL_LINE)
                ax.scatter([row["mean"]], [y], s=style.POINT_SIZE, color=color, marker=markers[row.quantity],
                           zorder=3)
        _zero(ax, "x")
        ax.set_yticks(range(len(models)), models)
        ax.set_ylim(len(models) - 0.5, -0.5)
        ax.set_title(TRACK_NAME[track])
        ax.set_xlabel(f"Δ {SCORE[track]} per doubling of context")
    for quantity in quantities:
        _proxy_point(axes[0, 0], SLOPE_QUANTITIES[quantity], color=style.COLORS["mean"], s=style.POINT_SIZE,
                     marker=markers[quantity])
    _proxy_line(axes[0, 0], "95% bootstrap interval over tables", color=style.COLORS["mean"],
                linewidth=style.INTERVAL_LINE)
    axes[0, 0].legend()
    fig.suptitle(title)
    return _report(fig, slopes=summary)

PROPERTY_LABELS = {"original": "Original model score", "rows": "Rows (log scale)", "features": "Features",
                   "categorical_share": "Categorical share", "missing_share": "Missing share",
                   "default_rate": "PD class-1 share", "zero_share": "Share of LGD = 0",
                   "one_share": "Share of LGD = 1", "nearest": "Distance to nearest\ntraining table"}


def gain_vs_properties(merged: pd.DataFrame, *, track: str, title: str, properties=None):
    """Panels: table properties. Per held-out credit table and model, the five-fold E1 gain against
    the property (rows on a log scale)."""
    if _empty(merged):
        return None
    properties = [p for p in (properties or ("original", "rows", "features", "categorical_share",
                                             "default_rate" if track == "pd" else "zero_share", "nearest"))
                  if p in merged and merged[p].notna().any()]
    if not properties:
        return None
    columns = 3 if len(properties) == 3 or len(properties) > 4 else min(2, len(properties))
    nrows = int(np.ceil(len(properties) / columns))
    fig, axes = plt.subplots(nrows, columns, sharey=True, squeeze=False,
                             figsize=(style.WIDTH_FULL, _height(nrows, style.ROW_HEIGHT * 1.25)))
    models = _models(merged)
    for ax, prop in zip(axes.ravel(), properties):
        for model in models:
            s = merged[merged.model == model]
            ax.scatter(s[prop], s.gain, s=style.TABLE_MARKER_SIZE * 1.5, color=style.model_color(model),
                       alpha=style.FILLED_ALPHA, linewidths=0)
        _zero(ax)
        if prop == "rows":
            ax.set_xscale("log")
        ax.set_xlabel(PROPERTY_LABELS.get(prop, prop))
    for ax in axes.ravel()[len(properties):]:
        ax.set_visible(False)
    for r in range(nrows):
        axes[r, 0].set_ylabel(f"Δ {SCORE[track]}")
    _model_proxies(axes[0, 0], models)
    axes[0, 0].legend()
    fig.suptitle(title)
    return _report(fig, per_table=merged[["model", "test_dataset_id", "gain", *properties]])


def transfer_similarity(frames: dict, *, title: str):
    """Rows: task; columns: model. E7 monitor change of each target against its property distance
    to the source, one point per eligible source-target pair. The
    Spearman correlation and Mantel p-value sit in headroom reserved above the points.
    ``frames[track]`` holds ``pairs`` and ``tests`` (``campaign2.transfer_pairs``/``transfer_similarity``)."""
    tracks = [t for t in TRACKS if t in frames and not _empty(frames[t].get("pairs"))]
    if not tracks:
        return None
    models = _models(pd.concat([frames[t]["pairs"] for t in tracks]))
    fig, axes = plt.subplots(len(tracks), len(models), squeeze=False, sharex="row", sharey="row",
                             figsize=(style.WIDTH_FULL, _height(len(tracks), style.ROW_HEIGHT * 1.15)))
    reports = {}
    for r, track in enumerate(tracks):
        pairs, tests = frames[track]["pairs"], frames[track].get("tests")
        low, high = float(pairs.change.min()), float(pairs.change.max())
        pad = (high - low) or 1.0
        for c, model in enumerate(models):
            ax = axes[r, c]
            s = pairs[pairs.model == model]
            ax.scatter(s.distance, s.change, s=style.TABLE_POINT_SIZE, color=style.model_color(model),
                       alpha=style.POINT_ALPHA, linewidths=0)
            _zero(ax)
            ax.set_ylim(low - 0.05 * pad, high + 0.30 * pad)      # headroom for the test result
            test = tests[tests.model == model] if not _empty(tests) else pd.DataFrame()
            if not test.empty:
                ax.text(0.04, 0.96, f"ρ = {test.iloc[0].spearman:.2f}\np = {test.iloc[0].p_value:.3f}",
                        transform=ax.transAxes, ha="left", va="top", fontsize=style.ANNOTATION_SIZE)
            if r == 0:
                ax.set_title(model)
            if r == len(tracks) - 1:
                ax.set_xlabel("Source–target\ndistance")
        axes[r, 0].set_ylabel(f"{TRACK_NAME[track]}: Δ {SCORE[track]}")
        reports[f"{TRACK_NAME[track]} similarity test"] = tests
        reports[f"{TRACK_NAME[track]} pairs"] = pairs
    fig.suptitle(title)
    return _report(fig, **{k.replace(" ", "_"): v for k, v in reports.items() if not _empty(v)})


def transfer_heatmaps(long: pd.DataFrame, *, track: str, title: str):
    """Panels: model. Monitor change of each held-out target table (columns) after CPT on one
    source table (rows), first to last monitor point; one symmetric colour scale for all panels."""
    if _empty(long):
        return None
    sub = long[long.scope == "test"]
    if sub.empty:
        return None
    models = _models(sub)
    sources = sorted(sub.source.unique())
    targets = sorted(sub.target.unique())
    values = sub.change.to_numpy(dtype=float)
    extent = max(float(np.nanmax(np.abs(values))) if np.isfinite(values).any() else 0.0, 1e-6)
    # Tables are numbered in id order; the key travels with the figure's report tables.
    codes = {t: str(i + 1) for i, t in enumerate(sorted(set(sources) | set(targets)))}
    ncols = 2 if len(models) > 1 else 1
    nrows = int(np.ceil(len(models) / ncols))
    fig, axes = plt.subplots(nrows, ncols, squeeze=False, figsize=(style.WIDTH_FULL, style.MAX_HEIGHT))
    cmap = plt.get_cmap(style.CMAP_DIVERGING).copy()
    cmap.set_bad(style.MISSING_CELL)
    norm = AsinhNorm(linear_width=style.EFFECT_LINEAR_WIDTH, vmin=-extent, vmax=extent)
    image = None
    for k, model in enumerate(models):
        ax = axes.ravel()[k]
        matrix = (sub[sub.model == model].pivot(index="source", columns="target", values="change")
                  .reindex(index=sources, columns=targets))
        image = ax.imshow(np.ma.masked_invalid(matrix.to_numpy(dtype=float)), cmap=cmap, norm=norm,
                          interpolation="nearest", aspect="auto")
        if max(matrix.shape) <= style.MAX_LABELLED_MATRIX:
            for (i, j), change in np.ndenumerate(matrix.to_numpy(dtype=float)):
                if np.isfinite(change):
                    ax.text(j, i, f"{1000 * change:+.2f}", ha="center", va="center",
                            fontsize=style.ANNOTATION_SIZE,
                            color=style.contrast_ink(cmap(norm(change))))
        ax.grid(False)
        ax.set_title(model)
        row, col = divmod(k, ncols)
        ax.set_yticks(range(len(sources)), [codes[s] for s in sources] if col == 0 else [])
        if len(sources) > style.MAX_PANELS and col == 0:
            ax.set_yticks(range(0, len(sources), 2), [codes[s] for s in sources[::2]])
        ax.set_xticks(range(len(targets)), [codes[t] for t in targets] if row == nrows - 1 or
                      k + ncols >= len(models) else [])
        ax.tick_params(length=0, labelsize=style.ANNOTATION_SIZE)
        if len(targets) > style.MAX_PANELS and row == nrows - 1:
            ax.set_xticks(range(0, len(targets), 2), [codes[t] for t in targets[::2]])
        if col == 0:
            ax.set_ylabel("Source table (number)")
        if row == nrows - 1:
            ax.set_xlabel("Target table (number)")
    for ax in axes.ravel()[len(models):]:
        ax.set_visible(False)
    ticks = [v for v in style.EFFECT_TICKS if abs(v) < extent]
    if len(ticks) < 3:
        ticks = [-extent, 0., extent]
    elif _position(extent) - _position(ticks[-1]) >= _position(style.EFFECT_LINEAR_WIDTH):
        ticks = [-extent, *ticks, extent]
    bar = fig.colorbar(image, ax=axes.ravel().tolist(), label=f"Δ {SCORE[track]} × 10³ (asinh scale)",
                       shrink=0.9, ticks=ticks, format=lambda v, _: f"{v * 1000:.4g}")
    bar.minorticks_off()
    fig.suptitle(title)
    key = pd.DataFrame([dict(number=int(n), table=display_name(t)) for t, n in codes.items()])
    return _report(fig, table_numbers=key, transfer=sub[["model", "source", "target", "change"]])
