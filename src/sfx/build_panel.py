from __future__ import annotations

import json

import numpy as np
import pandas as pd

from sfx.config import load_config, path
from sfx.fetch_bis import fetch_cpi as bis_cpi
from sfx.fetch_bis import fetch_fx, fetch_policy
from sfx.fetch_bluelytics import fetch as fetch_blue
from sfx.fetch_defillama import fetch as fetch_supply
from sfx.fetch_imf import fetch as imf_cpi
from sfx.validate import validate_panel


def _bis_values(frame: pd.DataFrame, value_name: str) -> pd.DataFrame:
    result = frame.rename(columns={"REF_AREA": "iso2", "OBS_VALUE": value_name})
    return result[["iso2", "month", value_name]].drop_duplicates()


def _cpi_observations(bis_frame: pd.DataFrame, imf_frame: pd.DataFrame) -> pd.DataFrame:
    bis = _bis_values(bis_frame, "cpi")
    bis["cpi_source"] = "BIS_YOY"
    bis["infl"] = bis["cpi"]
    imf = imf_frame.rename(columns={"value": "cpi"})[
        ["iso2", "month", "cpi"]
    ].copy()
    imf["cpi_source"] = "IMF_INDEX"
    prior = imf[["iso2", "month", "cpi"]].rename(columns={"cpi": "cpi_lag"})
    prior["month"] = (pd.PeriodIndex(prior["month"], freq="M") + 12).astype(str)
    imf = imf.merge(prior, on=["iso2", "month"], how="left", validate="one_to_one")
    cpi_lag = imf.pop("cpi_lag")
    valid_imf = imf["cpi"].gt(0) & cpi_lag.gt(0)
    imf["infl"] = np.nan
    imf.loc[valid_imf, "infl"] = 100 * (
        imf.loc[valid_imf, "cpi"] / cpi_lag.loc[valid_imf] - 1
    )
    return pd.concat([bis, imf], ignore_index=True)


def _read_trends(keyword: str, countries: list[str]) -> pd.DataFrame:
    frames = []
    for iso2 in countries:
        source = path("data", "raw", "trends", f"{keyword}_{iso2}.csv")
        if not source.exists():
            continue
        frame = pd.read_csv(source, parse_dates=["date"])
        if "value" not in frame and keyword in frame:
            frame = frame.rename(columns={keyword: "value"})
        frame["month"] = pd.to_datetime(frame["date"]).dt.to_period("M").astype(str)
        monthly = frame.groupby("month", as_index=False)["value"].mean()
        monthly["iso2"] = iso2
        frames.append(monthly)
    if not frames:
        return pd.DataFrame(columns=["iso2", "month", "value"])
    return pd.concat(frames, ignore_index=True)


def adjust_redenominations(fx: pd.DataFrame) -> pd.DataFrame:
    result = fx.copy()
    for redenomination in load_config()["sample"]["redenominations"]:
        before = result["iso2"].eq(redenomination["iso2"]) & result["month"].lt(
            redenomination["before"]
        )
        result.loc[before, "fx_off"] /= redenomination["factor"]
    return result


def choose_fx_rate(panel: pd.DataFrame) -> pd.DataFrame:
    result = panel.copy()
    result["fx"] = result["fx_off"]
    result.loc[result["iso2"].eq("AR"), "fx"] = result.loc[
        result["iso2"].eq("AR"), "fx_blue"
    ]
    return result


def add_fx_features(panel: pd.DataFrame) -> pd.DataFrame:
    result = panel.sort_values(["iso2", "month"]).copy()
    result["dep"] = result.groupby("iso2")["fx"].transform(
        lambda values: 100 * np.log(values).diff()
    )
    for lag in range(1, 4):
        result[f"dep_l{lag}"] = result.groupby("iso2")["dep"].shift(lag)
    for horizon in range(7):
        future_fx = result.groupby("iso2")["fx"].shift(-horizon)
        lag_fx = result.groupby("iso2")["fx"].shift(1)
        result[f"cdep_{horizon}"] = 100 * (np.log(future_fx) - np.log(lag_fx))
    return result


def build_panel() -> pd.DataFrame:
    config = load_config()
    sample = config["sample"]
    countries = list(sample["countries"])
    months = pd.period_range(sample["fetch_start"], sample["fetch_end"], freq="M").astype(str)
    panel = pd.MultiIndex.from_product([countries, months], names=["iso2", "month"]).to_frame(
        index=False
    )

    fx_raw = adjust_redenominations(_bis_values(fetch_fx(offline_only=True), "fx_off"))
    panel = panel.merge(fx_raw, on=["iso2", "month"], how="left", validate="one_to_one")

    blue = fetch_blue(offline_only=True)[["month", "value_sell"]].rename(
        columns={"value_sell": "fx_blue"}
    )
    panel = panel.merge(blue, on="month", how="left", validate="many_to_one")
    panel.loc[panel["iso2"].ne("AR"), "fx_blue"] = np.nan
    panel = choose_fx_rate(panel)

    cpi = _cpi_observations(
        bis_cpi(offline_only=True),
        imf_cpi(offline_only=True),
    )
    panel = panel.merge(cpi, on=["iso2", "month"], how="left", validate="one_to_one")

    for keyword, column in (("USDT", "usdt"), ("Binance", "binance")):
        trends = _read_trends(keyword, countries).rename(columns={"value": column})
        panel = panel.merge(trends, on=["iso2", "month"], how="left", validate="one_to_one")
    exposure_file = path("data", "raw", "trends", "USDT_exposure.csv")
    if exposure_file.exists():
        exposure_raw = pd.read_csv(exposure_file)
        name_column = next(
            (name for name in ("geoName", "geo_name", "COUNTRY_NAME") if name in exposure_raw),
            exposure_raw.columns[0],
        )
        exposure_raw["iso2"] = exposure_raw[name_column].map(sample["trend_geo_names"])
        exposure = exposure_raw[["iso2", "USDT"]].rename(columns={"USDT": "exposure"})
        panel = panel.merge(exposure.dropna(subset=["iso2"]).drop_duplicates(),
                            on="iso2", how="left", validate="many_to_one")
    else:
        panel["exposure"] = np.nan

    supply = fetch_supply(offline_only=True)[["month", "supply", "g"]]
    panel = panel.merge(supply, on="month", how="left", validate="many_to_one")
    policy = _bis_values(fetch_policy(offline_only=True), "policy_rate")
    panel = panel.merge(policy, on=["iso2", "month"], how="left", validate="one_to_one")
    panel["region"] = panel["iso2"].map(
        {
            iso2: region
            for region, region_countries in sample["regions"].items()
            for iso2 in region_countries
        }
    )
    panel["time"] = pd.PeriodIndex(panel["month"], freq="M").to_timestamp()
    panel = panel.sort_values(["iso2", "month"]).reset_index(drop=True)

    panel = add_fx_features(panel)
    for keyword_column, prefix in (("usdt", "x"), ("binance", "xb")):
        panel[prefix] = np.log1p(panel[keyword_column])
        panel[f"d{prefix}"] = panel.groupby("iso2")[prefix].diff()
    panel["infl_lag"] = panel.groupby("iso2")["infl"].shift(1)
    panel["policy_lag"] = panel.groupby("iso2")["policy_rate"].shift(1)
    for lag in range(1, 4):
        panel[f"dx_l{lag}"] = panel.groupby("iso2")["dx"].shift(lag)
        panel[f"dxb_l{lag}"] = panel.groupby("iso2")["dxb"].shift(lag)
    panel["instrument"] = panel["exposure"] * panel["g"]
    estimation = panel["month"].between(sample["estimation_start"], sample["estimation_end"])
    lower = panel.loc[estimation, "dep"].quantile(0.01)
    upper = panel.loc[estimation, "dep"].quantile(0.99)
    panel["dep_winsor"] = panel["dep"].clip(lower=lower, upper=upper)
    for horizon in range(7):
        future_x = panel.groupby("iso2")["x"].shift(-horizon)
        lag_x = panel.groupby("iso2")["x"].shift(1)
        panel[f"cx_{horizon}"] = future_x - lag_x

    validate_panel(panel, report_path=path("results", "data_quality.md"))
    output = path("data", "processed", "panel.parquet")
    panel.to_parquet(output, index=False)
    quality = {
        "rows": int(len(panel)),
        "countries": int(panel["iso2"].nunique()),
        "months": int(panel["month"].nunique()),
        "file": "data/processed/panel.parquet",
    }
    path("data", "processed", "panel_build.json").write_text(
        json.dumps(quality, indent=2) + "\n",
        encoding="utf-8",
    )
    return panel


if __name__ == "__main__":
    built = build_panel()
    print(f"Built {len(built)} rows for {built['iso2'].nunique()} countries")
