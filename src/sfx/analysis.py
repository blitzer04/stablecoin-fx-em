from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from sfx.config import load_config, path
from sfx.figures import coverage_plot, event_study_plot, first_stage_plot, lp_plot
from sfx.models import ModelFit, fit_iv, fit_ols, wild_cluster_pvalue


def _sample(
    panel: pd.DataFrame,
    *,
    start: str | None = None,
    end: str | None = None,
    countries: set[str] | None = None,
) -> pd.DataFrame:
    config = load_config()["sample"]
    start = start or config["estimation_start"]
    end = end or config["estimation_end"]
    selected = panel.loc[panel["month"].between(start, end)].copy()
    if countries is not None:
        selected = selected.loc[selected["iso2"].isin(countries)]
    return selected


def _trend_terms(keyword: str) -> tuple[str, str, list[str]]:
    if keyword == "USDT":
        return "x", "dx", ["dx_l1", "dx_l2", "dx_l3"]
    return "xb", "dxb", ["dxb_l1", "dxb_l2", "dxb_l3"]


def _lp_controls(panel: pd.DataFrame, keyword: str) -> list[str]:
    _, _, dx_lags = _trend_terms(keyword)
    return [f"dep_l{lag}" for lag in range(1, 4)] + dx_lags + ["infl_lag"]


def _fit_spec(
    panel: pd.DataFrame,
    model_name: str,
    *,
    keyword: str = "USDT",
    controls_extra: list[str] | None = None,
) -> ModelFit:
    x, dx, _ = _trend_terms(keyword)
    controls_extra = controls_extra or []
    if model_name in {"M1", "M1_noinfl"}:
        controls = [] if model_name == "M1_noinfl" else ["infl_lag"]
        return fit_ols(panel, "dep", x, [*controls, *controls_extra])
    if model_name.startswith("M2_h"):
        horizon = int(model_name.split("h", 1)[1])
        return fit_ols(
            panel,
            f"cdep_{horizon}",
            dx,
            [*_lp_controls(panel, keyword), *controls_extra],
            dk_min_bandwidth=horizon,
        )
    if model_name == "M4":
        return fit_iv(panel, "dep", x, "instrument", ["infl_lag", *controls_extra])
    raise ValueError(f"Unknown specification: {model_name}")


def _fit_and_bootstrap(
    panel: pd.DataFrame,
    model_name: str,
    *,
    keyword: str = "USDT",
    controls_extra: list[str] | None = None,
) -> ModelFit:
    fit = _fit_spec(panel, model_name, keyword=keyword, controls_extra=controls_extra)
    config = load_config()["models"]
    wild_cluster_pvalue(
        fit,
        reps=config["wild_bootstrap_reps"],
        seed=config["wild_bootstrap_seed"],
    )
    return fit


def _result_row(name: str, fit: ModelFit, **extra: object) -> dict[str, object]:
    return {"model": name, **fit.numbers(), **extra}


def _write_table(frame: pd.DataFrame, name: str) -> None:
    csv_path = path("results", "tables", f"{name}.csv")
    md_path = path("results", "tables", f"{name}.md")
    frame.to_csv(csv_path, index=False)
    with md_path.open("w", encoding="utf-8") as handle:
        handle.write(f"# {name.replace('_', ' ').title()}\n\n")
        if frame.empty:
            handle.write("No observations.\n")
        else:
            display = frame.fillna("—").astype(str)
            handle.write("| " + " | ".join(display.columns) + " |\n")
            handle.write("| " + " | ".join("---" for _ in display.columns) + " |\n")
            for row in display.itertuples(index=False, name=None):
                cells = " | ".join(str(value).replace("|", "\\|") for value in row)
                handle.write("| " + cells + " |\n")


def _recompute_fx(panel: pd.DataFrame) -> pd.DataFrame:
    output = panel.copy().sort_values(["iso2", "month"])
    output["dep"] = output.groupby("iso2")["fx"].transform(
        lambda values: 100 * np.log(values).diff()
    )
    for lag in range(1, 4):
        output[f"dep_l{lag}"] = output.groupby("iso2")["dep"].shift(lag)
    for horizon in range(7):
        output[f"cdep_{horizon}"] = 100 * (
            np.log(output.groupby("iso2")["fx"].shift(-horizon))
            - np.log(output.groupby("iso2")["fx"].shift(1))
        )
    return output


def _event_design(panel: pd.DataFrame, event_month: str) -> tuple[pd.DataFrame, list[str]]:
    event_time = pd.Period(event_month, freq="M")
    periods = pd.PeriodIndex(panel["month"], freq="M")
    relative = np.array(
        [
            (period.year - event_time.year) * 12 + period.month - event_time.month
            for period in periods
        ]
    )
    in_window = (relative >= -6) & (relative <= 6)
    window = panel.loc[in_window].copy()
    window["relative_month"] = relative[in_window]
    event_terms = []
    for period in range(-6, 7):
        if period == -1:
            continue
        term = f"event_m{abs(period)}" if period < 0 else f"event_p{period}"
        window[term] = window["exposure"] * window["relative_month"].eq(period).astype(float)
        event_terms.append(term)
    return window, event_terms


def _run_events(
    panel: pd.DataFrame,
) -> tuple[dict[str, dict[str, object]], dict[str, pd.DataFrame]]:
    summaries: dict[str, dict[str, object]] = {}
    plots: dict[str, pd.DataFrame] = {}
    event_tables = []
    for label, event_month in load_config()["models"]["events"].items():
        window, terms = _event_design(panel, event_month)
        rows = []
        for term in terms:
            controls = ["infl_lag", *[other for other in terms if other != term]]
            fit = fit_ols(window, "dep", term, controls, dk_min_bandwidth=None)
            wild_cluster_pvalue(
                fit,
                reps=load_config()["models"]["wild_bootstrap_reps"],
                seed=load_config()["models"]["wild_bootstrap_seed"],
            )
            offset = (
                -int(term.removeprefix("event_m"))
                if term.startswith("event_m")
                else int(term.removeprefix("event_p"))
            )
            row = _result_row(term, fit, event=label, relative_month=offset)
            rows.append(row)
        frame = pd.DataFrame(rows).sort_values("relative_month").reset_index(drop=True)
        frame["event"] = label
        event_tables.append(frame)
        plots[label] = frame
        summaries[label] = {
            str(int(row.relative_month)): {
                key: getattr(row, key)
                for key in ("coef", "se", "p", "p_wild", "N", "n_countries")
            }
            for row in frame.itertuples(index=False)
        }
    return summaries, {"event_study": pd.concat(event_tables, ignore_index=True), **plots}


def _run_robustness(
    panel: pd.DataFrame,
    headline_fits: dict[str, ModelFit],
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    model_names = ["M1", "M2_h0", "M2_h3", "M2_h6", "M4"]
    all_countries = set(load_config()["sample"]["countries"])

    def add_variant(
        label: str,
        data: pd.DataFrame,
        names: list[str] = model_names,
        *,
        keyword: str = "USDT",
        controls: list[str] | None = None,
        start: str | None = None,
        end: str | None = None,
        country_subset: set[str] | None = None,
    ) -> None:
        chosen = _sample(data, start=start, end=end, countries=country_subset)
        for model_name in names:
            fit = _fit_spec(chosen, model_name, keyword=keyword, controls_extra=controls)
            rows.append(_result_row(model_name, fit, robustness=label))

    official = panel.copy()
    official.loc[official["iso2"].eq("AR"), "fx"] = official.loc[
        official["iso2"].eq("AR"), "fx_off"
    ]
    add_variant("AR official FX", _recompute_fx(official))
    add_variant("Drop AR, VE, TR", panel, country_subset=all_countries - {"AR", "VE", "TR"})
    add_variant("Binance keyword", panel, keyword="Binance")
    bis18 = set(load_config()["sample"]["bis_policy_countries"])
    add_variant(
        "Policy-rate control (BIS-18)",
        panel,
        controls=["policy_rate"],
        country_subset=bis18,
    )
    add_variant(
        "2020-01..2023-12",
        panel,
        start=load_config()["sample"]["estimation_start"],
        end=load_config()["sample"]["comparable_end"],
    )
    winsor = panel.copy()
    fit_winsor = fit_ols(_sample(winsor), "dep_winsor", "x", ["infl_lag"])
    rows.append(_result_row("M1 winsorized dep", fit_winsor, robustness="Winsorized dep 1/99"))

    for model_name, fit in headline_fits.items():
        if model_name not in model_names or fit.se_dk is None:
            continue
        rows.append(
            {
                "model": model_name,
                **fit.numbers(),
                "robustness": "Driscoll-Kraay SE",
                "se": fit.se_dk,
                "p": fit.p_dk,
            }
        )
    for model_name in model_names:
        estimates = []
        for dropped in sorted(all_countries):
            subset = _sample(panel, countries=all_countries - {dropped})
            fit = _fit_spec(subset, model_name)
            estimates.append((fit.coef, fit.p))
        values = np.array([coef for coef, _ in estimates])
        rows.append(
            {
                "model": model_name,
                "robustness": "Leave-one-country-out",
                "coef": float(values.mean()),
                "coef_min": float(values.min()),
                "coef_max": float(values.max()),
                "n_significant_p_lt_0_05": int(sum(p < 0.05 for _, p in estimates)),
                "loo_fits": len(estimates),
            }
        )
    return pd.DataFrame(rows)


def _coverage(panel: pd.DataFrame) -> pd.DataFrame:
    config = load_config()["sample"]
    countries = list(config["countries"])
    months = pd.period_range(config["fetch_start"], config["fetch_end"], freq="M").astype(str)
    series = [
        "fx_off",
        "fx_blue",
        "fx",
        "cpi",
        "usdt",
        "binance",
        "exposure",
        "supply",
        "g",
        "policy_rate",
    ]
    rows = []
    for iso2 in countries:
        country = panel.loc[panel["iso2"].eq(iso2)]
        for column in series:
            count = country[column].notna().sum()
            rows.append(
                {
                    "iso2": iso2,
                    "series": column,
                    "observed": int(count),
                    "expected": len(months),
                    "coverage": count / len(months),
                }
            )
    return pd.DataFrame(rows)


def _headline(
    panel: pd.DataFrame,
) -> tuple[dict[str, object], pd.DataFrame, pd.DataFrame, dict[str, ModelFit], dict[str, object]]:
    models: dict[str, ModelFit] = {}
    headline = {}
    rows = []
    sample = _sample(panel)
    fit = _fit_and_bootstrap(sample, "M1")
    models["M1"] = fit
    headline["M1"] = fit.numbers()
    rows.append(_result_row("M1", fit))

    noinfl_with_ve = _fit_and_bootstrap(sample, "M1_noinfl")
    noinfl_without_ve = _fit_and_bootstrap(
        sample.loc[sample["iso2"].ne("VE")],
        "M1_noinfl",
    )
    headline["M1_noinfl"] = {
        "with_VE": noinfl_with_ve.numbers(),
        "without_VE": noinfl_without_ve.numbers(),
    }
    rows.append(_result_row("M1_noinfl", noinfl_with_ve))
    rows.append(_result_row("M1_noinfl_without_VE", noinfl_without_ve))

    m2_rows = []
    m3_rows = []
    m2_summary = {}
    m3_summary = {}
    for horizon in range(7):
        m2 = _fit_and_bootstrap(sample, f"M2_h{horizon}")
        m2_name = f"M2_h{horizon}"
        models[m2_name] = m2
        m2_summary[str(horizon)] = m2.numbers()
        m2_rows.append({"horizon": horizon, **m2.numbers()})
        rows.append(_result_row(m2_name, m2, horizon=horizon))

        m3 = fit_ols(
            sample,
            f"cx_{horizon}",
            "dep",
            [
                *[f"dep_l{lag}" for lag in range(1, 4)],
                *[f"dx_l{lag}" for lag in range(1, 4)],
                "infl_lag",
            ],
            dk_min_bandwidth=horizon,
        )
        wild_cluster_pvalue(
            m3,
            reps=load_config()["models"]["wild_bootstrap_reps"],
            seed=load_config()["models"]["wild_bootstrap_seed"],
        )
        m3_name = f"M3_h{horizon}"
        models[m3_name] = m3
        m3_summary[str(horizon)] = m3.numbers()
        m3_rows.append({"horizon": horizon, **m3.numbers()})
        rows.append(_result_row(m3_name, m3, horizon=horizon))

    m4 = _fit_spec(sample, "M4")
    models["M4"] = m4
    headline["M4"] = m4.numbers()
    rows.append(_result_row("M4", m4))
    first_stage = fit_ols(m4.frame, m4.regressor, m4.instrument, list(m4.controls))
    reduced_form = fit_ols(m4.frame, m4.outcome, m4.instrument, list(m4.controls))
    wild_cluster_pvalue(
        first_stage,
        reps=load_config()["models"]["wild_bootstrap_reps"],
        seed=load_config()["models"]["wild_bootstrap_seed"],
    )
    wild_cluster_pvalue(
        reduced_form,
        reps=load_config()["models"]["wild_bootstrap_reps"],
        seed=load_config()["models"]["wild_bootstrap_seed"],
    )
    headline["M4"]["first_stage"] = {
        "coef": first_stage.coef,
        "se": first_stage.se,
        "p": first_stage.p,
        "p_wild": first_stage.p_wild,
        "se_dk": first_stage.se_dk,
        "p_dk": first_stage.p_dk,
        "cluster_robust_F": (first_stage.coef / first_stage.se) ** 2,
        "N": first_stage.n,
        "n_countries": first_stage.n_countries,
    }
    headline["M4"]["reduced_form"] = reduced_form.numbers()
    return (
        {
            "M1": headline["M1"],
            "M1_noinfl": headline["M1_noinfl"],
            "M2": m2_summary,
            "M3": m3_summary,
            "M4": headline["M4"],
        },
        pd.DataFrame(rows),
        pd.DataFrame(m2_rows),
        models,
        {
            "m3_table": pd.DataFrame(m3_rows),
            "first_stage": first_stage,
            "reduced_form": reduced_form,
        },
    )


def run_analysis() -> dict[str, object]:
    started = time.perf_counter()
    panel = pd.read_parquet(path("data", "processed", "panel.parquet"))
    headline, headline_table, m2_table, fits, details = _headline(panel)
    event_summary, event_data = _run_events(_sample(panel))
    headline["M5"] = event_summary
    robustness = _run_robustness(
        panel,
        {
            name: fit
            for name, fit in fits.items()
            if name == "M1" or name.startswith("M2_h") or name == "M4"
        },
    )
    coverage = _coverage(panel)

    _write_table(headline_table, "headline_models")
    _write_table(m2_table, "m2_forward_lp")
    _write_table(details["m3_table"], "m3_reverse_lp")
    _write_table(event_data["event_study"], "event_study")
    _write_table(robustness, "robustness")
    _write_table(coverage, "coverage")
    first_stage_row = _result_row("M4 first stage", details["first_stage"])
    first_stage_row["cluster_robust_F"] = (
        details["first_stage"].coef / details["first_stage"].se
    ) ** 2
    _write_table(
        pd.DataFrame(
            [
                first_stage_row,
                _result_row("M4 reduced form", details["reduced_form"]),
            ]
        ),
        "m4_first_stage_and_reduced_form",
    )
    lp_plot(m2_table, details["m3_table"])
    event_study_plot(
        {
            label: event_data[label]
            for label in ("Terra/LUNA", "FTX")
        }
    )
    first_stage_plot(fits["M4"])
    coverage_plot(coverage)
    summary = {
        "sample": {
            "countries": int(panel["iso2"].nunique()),
            "panel_rows": int(len(panel)),
            "fetch_start": load_config()["sample"]["fetch_start"],
            "fetch_end": load_config()["sample"]["fetch_end"],
            "estimation_start": load_config()["sample"]["estimation_start"],
            "estimation_end": load_config()["sample"]["estimation_end"],
        },
        "headline": headline,
        "data": {
            "countries_with_no_official_fx": sorted(
                panel.groupby("iso2")["fx_off"].count().loc[lambda values: values.eq(0)].index
            ),
            "series_missing_by_country": {
                series: sorted(
                    panel.groupby("iso2")[series]
                    .count()
                    .loc[lambda values: values.lt(panel["month"].nunique())]
                    .index
                    .tolist()
                )
                for series in ("cpi", "infl", "usdt", "binance", "policy_rate")
            },
        },
        "wall_seconds": time.perf_counter() - started,
    }
    path("results", "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return summary


if __name__ == "__main__":
    result = run_analysis()
    print(json.dumps(result["headline"], indent=2))
