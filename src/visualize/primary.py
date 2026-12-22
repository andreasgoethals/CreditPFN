"""The central RQ1 figure: credit adaptation against the original model and a generic corpus.

Three comparisons share each panel. Two use the held-out credit tables (credit CPT against the
original checkpoint, and against CPT on the matched non-credit corpus) and one uses the non-credit
retention tables. Every outcome keeps its own axis because the units differ. ``results2``
re-exports this module, so it must not import ``results2``.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import NullLocator

from src.visualize import style

__all__ = ["effect_ticks", "primary_caption", "primary_forest", "tick_label"]

TRACK_NAME = {"pd": "PD", "lgd": "LGD"}
#: Estimates arrive oriented (positive = better), so the title names the beneficial direction.
OUTCOME_TITLES = {
    "roc_auc": "AUC increase",
    "brier_score": "Brier reduction",
    "r2": "R² increase",
    "crps": "CRPS reduction",
}
#: Lane order within a model: both comparisons on the credit tables first, then retention.
COMPARISON_LABELS = {
    "credit": "Credit CPT vs original, held-out credit",
    "contrast": "Credit CPT vs non-credit CPT, held-out credit",
    "retention": "Credit CPT vs original, non-credit retention",
}
#: Share of the plotted range left free on both sides, measured on the asinh scale.
RANGE_MARGIN = 0.12
#: Held-out (PD, LGD) table counts of the main analysis and of the public sensitivity.
MAIN_POOL = (17, 8)
PUBLIC_POOL = (17, 3)


def _empty(frame) -> bool:
    return frame is None or not isinstance(frame, pd.DataFrame) or frame.empty


def _models(frame: pd.DataFrame) -> list[str]:
    present = list(dict.fromkeys(frame.model.dropna()))
    return [m for m in style.MODEL_ORDER if m in present] + sorted(
        m for m in present if m not in style.MODEL_ORDER
    )


def _position(value):
    """Location of a score change on the asinh axis."""
    return np.arcsinh(np.asarray(value, dtype=float) / style.EFFECT_LINEAR_WIDTH)


def _limits(values) -> tuple[float, float]:
    """Axis limits around all plotted values and zero, padded evenly on the asinh scale."""
    edges = _position([0.0, *values])
    low, high = float(edges.min()), float(edges.max())
    span = (high - low) or float(_position(style.EFFECT_LINEAR_WIDTH))
    pad = RANGE_MARGIN * span
    return (
        float(np.sinh(low - pad)) * style.EFFECT_LINEAR_WIDTH,
        float(np.sinh(high + pad)) * style.EFFECT_LINEAR_WIDTH,
    )


def effect_ticks(low: float, high: float) -> list[float]:
    """Zero, the project's effect ticks and one outer 1-2-5 value per side, kept only where
    neighbouring labels stay apart on the asinh scale."""
    gap = float(_position(high) - _position(low)) / (style.CONTINUOUS_TICKS + 3)
    standard = sorted(
        (v for v in style.EFFECT_TICKS if v != 0 and low <= v <= high), key=abs, reverse=True
    )
    steps = [m * 10.0**e for e in range(-7, 1) for m in (1, 2, 5)]
    outer = []
    for sign, bound in ((-1, -low), (1, high)):
        inside = [v for v in steps if v <= bound]
        if inside:
            outer.append(sign * max(inside))
    ticks = [0.0]
    for value in [*standard, *outer]:
        if min(abs(float(_position(value) - _position(tick))) for tick in ticks) >= gap:
            ticks.append(value)
    # The public LGD range can fall almost entirely between the standard ticks.
    if len(ticks) < 3:
        for value in (sign * step for step in reversed(steps) for sign in (-1, 1)):
            if (
                low <= value <= high
                and min(abs(float(_position(value) - _position(tick))) for tick in ticks) >= gap
            ):
                ticks.append(value)
            if len(ticks) >= style.CONTINUOUS_TICKS:
                break
    return sorted(ticks)


def tick_label(value: float) -> str:
    """A score change in thousandths, with a typographic minus sign."""
    return f"{1000 * value:g}".replace("-", "−")


def _beside(ax, row, y: float, text: str, **kwargs) -> None:
    """Write next to the end of an interval that lies furthest from zero in the mean's direction."""
    positive = row["mean"] > 0
    end = row["high"] if positive else row["low"]
    if not np.isfinite(end):
        end = row["mean"]
    ax.annotate(
        text,
        (end, y),
        textcoords="offset points",
        va="center",
        ha="left" if positive else "right",
        **kwargs,
    )


def _draw_estimate(ax, row, y: float, kind: str, color: str) -> list[float]:
    """Draw one estimate with its interval and return the finite values it occupies."""
    interval = [float(row["low"]), float(row["high"])]
    values = [float(row["mean"])]
    if np.isfinite(interval).all():
        ax.plot(interval, [y, y], color=color, linewidth=style.INTERVAL_LINE)
        values += interval
    ax.scatter(
        [row["mean"]],
        [y],
        s=style.POINT_SIZE,
        zorder=3,
        linewidths=0.8,
        edgecolors=color,
        marker=style.CONTRAST_MARKER if kind == "contrast" else "o",
        facecolors=style.HOLLOW_FACE if kind == "retention" else color,
    )
    return values


def _panel_rows(frame: pd.DataFrame, track: str, metric: str, kind: str) -> pd.DataFrame:
    rows = frame[(frame.track == track) & (frame.metric == metric)]
    return rows[~rows.credit.astype(bool)] if kind == "retention" else rows


def primary_forest(
    primary: pd.DataFrame,
    retention: pd.DataFrame | None = None,
    contrast: pd.DataFrame | None = None,
    *,
    title: str,
):
    """Rows: task; columns: the pre-specified outcomes. Per model, up to three estimates with
    pointwise 95% hierarchical-bootstrap intervals, positive = better in every panel: credit CPT
    over the original model on held-out credit tables (filled circle; an asterisk marks a
    Holm-adjusted p < 0.05), credit CPT over CPT on the matched non-credit corpus on the same
    tables (square) and credit CPT over the original on the non-credit retention tables (hollow
    circle). Missing and incomplete primary comparisons are labelled, never dropped silently."""
    if _empty(primary):
        return None
    frames = {"credit": primary, "contrast": contrast, "retention": retention}
    frames = {kind: frame for kind, frame in frames.items() if not _empty(frame)}
    span = style.STRIP_MEAN_OFFSET
    offsets = dict(zip(frames, np.linspace(-span, span, len(frames)) if len(frames) > 1 else [0.0]))
    outcomes = {
        track: list(dict.fromkeys(primary[primary.track == track].metric)) for track in TRACK_NAME
    }
    outcomes = {track: metrics for track, metrics in outcomes.items() if metrics}
    if not outcomes:
        return None
    models = _models(primary)
    fig, axes = plt.subplots(
        len(outcomes),
        max(map(len, outcomes.values())),
        squeeze=False,
        sharey=True,
        figsize=style.rows_figsize(len(outcomes), row_height=style.ROW_HEIGHT * 1.2),
    )
    ink, muted = style.COLORS["mean"], style.COLORS["annotation"]
    drawn = set()
    starred = incomplete = False
    for r, (track, metrics) in enumerate(outcomes.items()):
        for ax in axes[r, len(metrics) :]:
            ax.set_visible(False)
        for ax, metric in zip(axes[r], metrics):
            ax.set_xscale("asinh", linear_width=style.EFFECT_LINEAR_WIDTH)
            ax.axvline(0, **style.ZERO_LINE)
            for boundary in range(len(models) - 1):
                ax.axhline(
                    boundary + 0.5, color=style.CONNECTOR_COLOR, linewidth=style.CONNECTOR_LINE
                )
            values = []
            for kind, frame in frames.items():
                rows = _panel_rows(frame, track, metric, kind)
                if rows.empty:
                    continue  # this comparison is not defined for the outcome, so its lane stays free
                for i, model in enumerate(models):
                    y = i + offsets[kind]
                    hit = rows[rows.model == model]
                    if hit.empty or not np.isfinite(float(hit.iloc[0]["mean"])):
                        ax.text(
                            0.5,
                            y,
                            "no estimate",
                            transform=ax.get_yaxis_transform(),
                            ha="center",
                            va="center",
                            fontsize=style.ANNOTATION_SIZE,
                            color=muted,
                        )
                        continue
                    row = hit.iloc[0]
                    values += _draw_estimate(ax, row, y, kind, style.model_color(model))
                    drawn.add(kind)
                    if kind != "credit":
                        continue
                    decision = str(row.get("decision", ""))
                    # The descriptive public subset omits inferential decisions.
                    planned = row.get("expected_tables", np.nan)
                    observed = row.get("tables", np.nan)
                    if (
                        pd.notna(planned)
                        and pd.notna(observed)
                        and (observed < planned or decision == "incomplete")
                    ):
                        incomplete = True
                        _beside(
                            ax,
                            row,
                            y,
                            f"{int(observed)}/{int(planned)}",
                            xytext=(3 if row["mean"] > 0 else -3, 0),
                            color=muted,
                            fontsize=style.ANNOTATION_SIZE,
                        )
                    elif decision in ("better", "worse"):
                        starred = True
                        _beside(
                            ax,
                            row,
                            y,
                            "*",
                            xytext=(2 if row["mean"] > 0 else -2, -2),
                            color=ink,
                            fontsize=plt.rcParams["axes.titlesize"],
                        )
            low, high = _limits(values)
            ax.set_xlim(low, high)
            ticks = effect_ticks(low, high)
            ax.set_xticks(ticks, [tick_label(v) for v in ticks])
            ax.xaxis.set_minor_locator(NullLocator())
            ax.set_yticks(range(len(models)), models)
            ax.set_ylim(len(models) - 0.5, -0.5)
            ax.tick_params(axis="y", length=0)
            ax.grid(axis="y", visible=False)
            ax.grid(axis="x", alpha=0.25)
            ax.set_title(f"{TRACK_NAME[track]} · {OUTCOME_TITLES.get(metric, metric)}")
            ax.set_xlabel("Gain × 10³ (asinh scale)")
    first = axes[0, 0]
    for kind, label in COMPARISON_LABELS.items():
        if kind in drawn:
            first.scatter(
                [],
                [],
                label=label,
                s=style.POINT_SIZE,
                linewidths=0.8,
                edgecolors=ink,
                marker=style.CONTRAST_MARKER if kind == "contrast" else "o",
                facecolors=style.HOLLOW_FACE if kind == "retention" else ink,
            )
    first.plot(
        [], [], label="Pointwise 95% bootstrap interval", color=ink, linewidth=style.INTERVAL_LINE
    )
    if starred:
        first.scatter(
            [], [], label="Holm-adjusted p < 0.05", marker="$*$", color=ink, s=style.POINT_SIZE
        )
    if incomplete:
        first.plot([], [], label="a/b = available/planned tables", linestyle="none")
    first.legend()
    fig.suptitle(title)
    tables = {"primary endpoint": primary, "retention": retention, "domain contrast": contrast}
    fig._report_tables = {
        name: frame.reset_index(drop=True) for name, frame in tables.items() if not _empty(frame)
    }
    return fig


def primary_caption(pd_tables: int, lgd_tables: int) -> str:
    """Standalone LNCS caption for the main figure and its public-table sensitivity."""
    pool = (int(pd_tables), int(lgd_tables))
    if pool == MAIN_POOL:
        scope = "Asterisks mark Holm-adjusted p < 0.05 across the 16 primary comparisons."
    elif pool == PUBLIC_POOL:
        scope = "The public subset is descriptive."
    else:
        scope = (
            f"Coverage is incomplete relative to the planned {MAIN_POOL[0]} PD and "
            f"{MAIN_POOL[1]} LGD tables."
        )
    return (
        f"Effect of credit continued pretraining (CPT) on {pool[0]} PD and {pool[1]} LGD tables held out of CPT. "
        "Filled circles compare credit CPT (E1) with the original checkpoint. Squares compare E1 with "
        "matched non-credit CPT (E4) on the same tables. Open circles compare E1 with the original on "
        "19 binary and 12 regression tasks outside credit. CRPS is omitted there because target units differ. "
        "Positive values favour E1. Tables have equal weight after averaging five paired folds. Lines show "
        "pointwise 95% bootstrap intervals over tables and folds at training seed 42. TabPFN v3 uses FP16. "
        "Axes show thousandths on inverse hyperbolic sine scales with linear width 0.002 in score units. "
        "Ranges differ. " + scope
    )
