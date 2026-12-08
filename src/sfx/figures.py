from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np
import pandas as pd

from sfx.config import path
from sfx.models import ModelFit


def _save_figure(figure: plt.Figure, name: str) -> None:
    output = path("results", "figures", name)
    figure.savefig(output, dpi=160, bbox_inches="tight")
    plt.close(figure)


def lp_plot(
    m2: pd.DataFrame,
    m3: pd.DataFrame,
) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharex=True)
    for axis, frame, title, color in zip(
        axes,
        (m2, m3),
        ("USDT interest and subsequent FX (M2)", "FX and subsequent USDT interest (M3)"),
        ("#157a6e", "#a64b37"),
        strict=True,
    ):
        x = frame["horizon"].to_numpy()
        y = frame["coef"].to_numpy()
        ci = 1.96 * frame["se"].to_numpy()
        axis.axhline(0, color="#555555", linewidth=0.9)
        axis.fill_between(x, y - ci, y + ci, color=color, alpha=0.16)
        axis.plot(x, y, marker="o", color=color, linewidth=2)
        axis.set(title=title, xlabel="Horizon (months)", ylabel="Coefficient")
        axis.set_xticks(x)
        axis.grid(axis="y", alpha=0.2)
    figure.tight_layout()
    _save_figure(figure, "lp_associations.png")


def event_study_plot(events: dict[str, pd.DataFrame]) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    for axis, (name, frame), color in zip(
        axes,
        events.items(),
        ("#157a6e", "#a64b37"),
        strict=True,
    ):
        x = frame["relative_month"].to_numpy()
        y = frame["coef"].to_numpy()
        ci = 1.96 * frame["se"].to_numpy()
        axis.axhline(0, color="#555555", linewidth=0.9)
        axis.axvline(-1, color="#777777", linestyle="--", linewidth=0.8)
        axis.fill_between(x, y - ci, y + ci, color=color, alpha=0.16)
        axis.plot(x, y, marker="o", color=color, linewidth=2)
        axis.set(title=name, xlabel="Months relative to event")
        axis.set_xticks(x)
        axis.grid(axis="y", alpha=0.2)
    axes[0].set_ylabel("Exposure interaction coefficient")
    figure.tight_layout()
    _save_figure(figure, "event_study.png")


def first_stage_plot(fit: ModelFit) -> None:
    frame = fit.frame.reset_index(drop=True)
    variables = [fit.regressor, fit.instrument, *fit.controls]
    fixed = np.column_stack(
        [
            np.ones(len(frame)),
            pd.get_dummies(frame["iso2"], drop_first=True, dtype=float).to_numpy(),
            pd.get_dummies(frame["month"], drop_first=True, dtype=float).to_numpy(),
        ]
    )
    controls = (
        frame[list(fit.controls)].to_numpy(dtype=float)
        if fit.controls
        else np.empty((len(frame), 0))
    )
    design = np.column_stack([fixed, controls])
    residuals = {}
    for variable in variables[:2]:
        values = frame[variable].to_numpy(dtype=float)
        residuals[variable] = values - design @ np.linalg.lstsq(design, values, rcond=None)[0]
    figure, axis = plt.subplots(figsize=(6.2, 4.6))
    axis.scatter(
        residuals[fit.instrument],
        residuals[fit.regressor],
        s=16,
        alpha=0.45,
        color="#157a6e",
        edgecolors="none",
    )
    slope = np.polyfit(residuals[fit.instrument], residuals[fit.regressor], 1)[0]
    grid = np.linspace(
        float(np.nanmin(residuals[fit.instrument])),
        float(np.nanmax(residuals[fit.instrument])),
        100,
    )
    axis.plot(grid, slope * grid, color="#a64b37", linewidth=2)
    axis.set(
        xlabel="Shift-share instrument residualized on FE and controls",
        ylabel="USDT search interest residualized on FE and controls",
        title="M4 first-stage partial relationship",
    )
    axis.grid(alpha=0.2)
    figure.tight_layout()
    _save_figure(figure, "first_stage_scatter.png")


def coverage_plot(coverage: pd.DataFrame) -> None:
    matrix = coverage.pivot(index="iso2", columns="series", values="coverage")
    figure, axis = plt.subplots(figsize=(8, 8))
    image = axis.imshow(matrix.to_numpy(), aspect="auto", vmin=0, vmax=1, cmap="YlGnBu")
    axis.set_xticks(range(len(matrix.columns)), matrix.columns, rotation=35, ha="right")
    axis.set_yticks(range(len(matrix.index)), matrix.index)
    axis.set_title("Source coverage by country and series")
    figure.colorbar(image, ax=axis, label="Share of sample months observed")
    figure.tight_layout()
    _save_figure(figure, "coverage_heatmap.png")
