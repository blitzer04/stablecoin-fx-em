from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from sfx.config import load_config, path

SERIES = (
    "fx_off",
    "fx_blue",
    "fx",
    "cpi",
    "infl",
    "usdt",
    "binance",
    "exposure",
    "supply",
    "g",
    "policy_rate",
)


def validate_panel(
    panel: pd.DataFrame,
    *,
    countries: list[str] | None = None,
    months: list[str] | None = None,
    report_path: Path | None = None,
) -> str:
    config = load_config()
    countries = countries or list(config["sample"]["countries"])
    months = months or list(
        pd.period_range(config["sample"]["fetch_start"], config["sample"]["fetch_end"], freq="M")
        .astype(str)
    )
    work = panel.copy()
    if "iso2" not in work or "month" not in work:
        raise ValueError("Panel requires iso2 and month columns")
    work["month"] = work["month"].astype(str)
    missing = []
    coverage_lines = []
    for iso2 in countries:
        country = work.loc[work["iso2"].eq(iso2)]
        if country["fx_off"].notna().sum() == 0:
            missing.append(f"{iso2} has zero official FX observations")
        for series in SERIES:
            if series not in work:
                observed = pd.Series(dtype=float)
            else:
                observed = country[series].dropna()
            present = (
                set(country.loc[country[series].notna(), "month"])
                if series in work
                else set()
            )
            missing_months = [month for month in months if month not in present]
            first = observed.index.size
            available_months = (
                country.loc[country[series].notna(), "month"] if len(observed) else []
            )
            coverage_lines.append(
                f"| {iso2} | {series} | {first}/{len(months)} | "
                f"{available_months.min() if len(observed) else '—'} | "
                f"{available_months.max() if len(observed) else '—'} | "
                f"{', '.join(missing_months) if missing_months else '—'} |"
            )
    large = work.loc[work["dep"].abs().gt(30), ["iso2", "month", "dep"]].copy()
    hard = large.loc[large["dep"].abs().gt(200)]
    invalid_imf_cpi = (
        work.loc[
            work["cpi_source"].eq("IMF_INDEX")
            & work["cpi"].notna()
            & work["cpi"].le(0),
            ["iso2", "month", "cpi"],
        ].copy()
        if "cpi_source" in work and "cpi" in work
        else pd.DataFrame(columns=["iso2", "month", "cpi"])
    )
    inflation_outliers = (
        work.loc[
            work["infl"].notna() & work["infl"].abs().gt(1000),
            ["iso2", "month", "infl"],
        ].copy()
        if "infl" in work
        else pd.DataFrame(columns=["iso2", "month", "infl"])
    )
    zero_share = []
    for iso2 in countries:
        values = work.loc[work["iso2"].eq(iso2), "usdt"].dropna()
        zero_fraction = float(values.eq(0).mean()) if len(values) else np.nan
        zero_share.append((iso2, zero_fraction))
    anomaly_lines = (
        [
            f"| {row.iso2} | {row.month} | {row.dep:.4f} |"
            for row in large.itertuples(index=False)
        ]
        or ["| — | — | No observations |"]
    )
    imf_cpi_lines = (
        [
            f"| {row.iso2} | {row.month} | {row.cpi:g} |"
            for row in invalid_imf_cpi.itertuples(index=False)
        ]
        or ["| — | — | No nonpositive IMF index values |"]
    )
    inflation_lines = (
        [
            f"| {row.iso2} | {row.month} | {row.infl:g} |"
            for row in inflation_outliers.itertuples(index=False)
        ]
        or ["| — | — | No values above threshold |"]
    )
    zero_lines = [
        f"| {iso2} | {'missing' if pd.isna(value) else f'{value:.3f}'} |"
        for iso2, value in zero_share
    ]
    report = "\n".join(
        [
            "# Data quality",
            "",
            f"Sample: {len(countries)} countries, {months[0]}–{months[-1]} "
            f"({len(months)} months).",
            "",
            "## Coverage by country and series",
            "",
            "| Country | Series | Months observed / expected | First | Last | Missing months |",
            "|---|---|---:|---|---|---|",
            *coverage_lines,
            "",
            "## Large monthly depreciation changes (|dep| > 30 log-points)",
            "",
            "| Country | Month | dep |",
            "|---|---|---:|",
            *anomaly_lines,
            "",
            "## Inflation construction",
            "",
            "- BIS unit 771 observations are used directly as year-on-year inflation in percent.",
            "- IMF CPI indices use the simple year-on-year percentage change.",
            (
                "- CPI/inflation is unavailable for VE; VE is excluded from models "
                "using lagged inflation."
            ),
            "",
            "### IMF CPI index values at or below zero",
            "",
            "| Country | Month | CPI value |",
            "|---|---|---:|",
            *imf_cpi_lines,
            "",
            "### Inflation values with |infl| > 1000",
            "",
            "| Country | Month | infl (%) |",
            "|---|---|---:|",
            *inflation_lines,
            "",
            "## USDT Trends zero-share",
            "",
            "| Country | Share of observed months equal to zero |",
            "|---|---:|",
            *zero_lines,
            "",
            "## Known unavailable series",
            "",
            "- CPI for VE is unavailable.",
            "- Historical parallel rates for EG, NG, and VE are unavailable.",
            "- Policy rates are available only for the configured BIS-18.",
            "",
        ]
    )
    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(report, encoding="utf-8")
    if missing:
        raise ValueError("Hard data-quality errors: " + "; ".join(missing))
    if not hard.empty:
        failures = ", ".join(
            f"{row.iso2} {row.month} dep={row.dep:.3f}" for row in hard.itertuples(index=False)
        )
        raise ValueError(f"Hard data-quality error: |dep| > 200: {failures}")
    if not invalid_imf_cpi.empty:
        examples = ", ".join(
            f"{row.iso2} {row.month}={row.cpi:g}"
            for row in invalid_imf_cpi.head(5).itertuples(index=False)
        )
        raise ValueError(
            "IMF CPI index contains values at or below zero "
            f"({len(invalid_imf_cpi)} rows; e.g. {examples})"
        )
    if not inflation_outliers.empty:
        failures = ", ".join(
            f"{row.iso2} {row.month} infl={row.infl:.3f}"
            for row in inflation_outliers.itertuples(index=False)
        )
        raise ValueError(f"Hard data-quality error: |infl| > 1000: {failures}")
    return report


def validate() -> str:
    panel = pd.read_parquet(path("data", "processed", "panel.parquet"))
    return validate_panel(panel, report_path=path("results", "data_quality.md"))


if __name__ == "__main__":
    validate()
