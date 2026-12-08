from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
from pytrends.request import TrendReq

from sfx.config import load_config, path
from sfx.io import log_fetch


def _trend_path(keyword: str, iso2: str) -> Path:
    return path("data", "raw", "trends", f"{keyword}_{iso2}.csv")


def _new_trend_client() -> TrendReq:
    return TrendReq(hl="en-US", tz=0, timeout=(10, 30), retries=0, backoff_factor=0)


def _fetch_country(pytrends: TrendReq, keyword: str, iso2: str, timeframe: str) -> pd.DataFrame:
    destination = _trend_path(keyword, iso2)
    if destination.exists():
        return pd.read_csv(destination, parse_dates=["date"])
    config = load_config()["trends"]
    last_error: Exception | None = None
    for attempt in range(config["retries"]):
        try:
            pytrends.build_payload([keyword], geo=iso2, timeframe=timeframe)
            result = pytrends.interest_over_time()
            if result.empty or keyword not in result:
                raise ValueError(f"Google Trends returned no {keyword} values for {iso2}")
            output = result.reset_index().rename(columns={result.index.name or "date": "date"})
            output = output[["date", keyword]].rename(columns={keyword: "value"})
            output["date"] = pd.to_datetime(output["date"]).dt.tz_localize(None)
            output.to_csv(destination, index=False)
            url = f"https://trends.google.com/trends/explore?geo={iso2}&q={keyword}&date={timeframe}"
            log_fetch(f"trends_{keyword.lower()}_{iso2.lower()}", url, len(output))
            return output
        except Exception as exc:
            last_error = exc
            if attempt + 1 < config["retries"]:
                time.sleep(config["error_backoff_seconds"])
    url = f"https://trends.google.com/trends/explore?geo={iso2}&q={keyword}&date={timeframe}"
    log_fetch(f"trends_{keyword.lower()}_{iso2.lower()}", url, str(last_error), "error")
    raise RuntimeError(f"Google Trends failed for {keyword}/{iso2}: {last_error}") from last_error


def _monthly(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame["month"] = pd.to_datetime(frame["date"]).dt.to_period("M").astype(str)
    return frame.groupby("month", as_index=False)["value"].mean()


def fetch_trends() -> dict[str, pd.DataFrame]:
    config = load_config()
    trend_config = config["trends"]
    pytrends = _new_trend_client()
    results: dict[str, pd.DataFrame] = {}
    previous_call = False
    failures = []
    for keyword in trend_config["keywords"]:
        rows = []
        for iso2 in config["sample"]["countries"]:
            destination = _trend_path(keyword, iso2)
            if not destination.exists() and previous_call:
                time.sleep(trend_config["sleep_seconds"])
            try:
                raw = _fetch_country(pytrends, keyword, iso2, trend_config["timeframe"])
                monthly = _monthly(raw)
                monthly["iso2"] = iso2
                rows.append(monthly)
            except Exception as exc:
                failures.append(f"{keyword}/{iso2}: {exc}")
            finally:
                if not destination.exists() or destination.stat().st_size:
                    previous_call = True
        results[keyword] = (
            pd.concat(rows, ignore_index=True)
            if rows
            else pd.DataFrame(columns=["month", "value", "iso2"])
        )
    try:
        _fetch_exposure(_new_trend_client(), previous_call)
    except Exception as exc:
        failures.append(f"USDT exposure: {exc}")
    if failures:
        raise RuntimeError("Google Trends failures: " + "; ".join(failures))
    return results


def _fetch_exposure(pytrends: TrendReq, previous_call: bool) -> pd.DataFrame:
    config = load_config()
    trend_config = config["trends"]
    destination = path("data", "raw", "trends", "USDT_exposure.csv")
    expected = set(config["sample"]["countries"])
    raw = pd.read_csv(destination) if destination.exists() else None
    if raw is not None:
        cached_name_column = next(
            (column for column in ("geoName", "geo_name", "COUNTRY_NAME") if column in raw),
            raw.columns[0],
        )
        cached_countries = set(
            raw[cached_name_column].map(config["sample"]["trend_geo_names"]).dropna()
        )
        if "USDT" not in raw or cached_countries != expected:
            raw = None
    if raw is None:
        if previous_call:
            time.sleep(trend_config["sleep_seconds"])
        last_error: Exception | None = None
        for attempt in range(trend_config["retries"]):
            try:
                pytrends.build_payload(
                    ["USDT"],
                    geo="",
                    timeframe=trend_config["exposure_timeframe"],
                )
                raw = pytrends.interest_by_region(
                    resolution="COUNTRY",
                    inc_low_vol=True,
                ).reset_index()
                name_column = next(
                    (
                        column
                        for column in ("geoName", "geo_name", "COUNTRY_NAME")
                        if column in raw
                    ),
                    raw.columns[0],
                )
                mapped_countries = set(
                    raw[name_column].map(config["sample"]["trend_geo_names"]).dropna()
                )
                if "USDT" not in raw or mapped_countries != expected:
                    missing = sorted(expected - mapped_countries)
                    raise ValueError(
                        f"Google Trends geoName map did not resolve all 30 countries: {missing}"
                    )
                raw.to_csv(destination, index=False)
                url = (
                    "https://trends.google.com/trends/explore?geo=world&q=USDT"
                    f"&date={trend_config['exposure_timeframe']}"
                )
                log_fetch("trends_usdt_exposure", url, len(raw))
                break
            except Exception as exc:
                last_error = exc
                if attempt + 1 < trend_config["retries"]:
                    time.sleep(trend_config["error_backoff_seconds"])
        else:
            url = (
                "https://trends.google.com/trends/explore?geo=world&q=USDT"
                f"&date={trend_config['exposure_timeframe']}"
            )
            log_fetch("trends_usdt_exposure", url, str(last_error), "error")
            raise RuntimeError(f"Google Trends exposure failed: {last_error}") from last_error
    name_column = next(
        (column for column in ("geoName", "geo_name", "COUNTRY_NAME") if column in raw),
        raw.columns[0],
    )
    value_column = "USDT"
    if value_column not in raw:
        raise ValueError(f"Google Trends exposure schema unsupported: {list(raw.columns)}")
    raw["iso2"] = raw[name_column].map(config["sample"]["trend_geo_names"])
    raw["exposure"] = pd.to_numeric(raw[value_column], errors="coerce")
    mapped = raw.dropna(subset=["iso2"])[["iso2", "exposure"]]
    actual = set(mapped["iso2"])
    if actual != expected:
        missing = sorted(expected - actual)
        raise ValueError(f"Google Trends geoName map did not resolve all 30 countries: {missing}")
    return mapped.drop_duplicates("iso2").reset_index(drop=True)


if __name__ == "__main__":
    fetch_trends()
