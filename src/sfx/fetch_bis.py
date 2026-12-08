from __future__ import annotations

import pandas as pd

from sfx.config import load_config, path
from sfx.io import fetch_response, log_fetch


def _load_or_fetch(kind: str, key: str, *, offline_only: bool = False) -> pd.DataFrame:
    config = load_config()
    start = config["sample"]["fetch_start"]
    end = config["sample"]["fetch_end"]
    url = (
        f'{config["sources"]["bis"]}/{kind}/1.0/{key}'
        f"?startPeriod={start}&endPeriod={end}&format=csv"
    )
    destination = path("data", "raw", f"bis_{kind.lower()}.csv")
    if not destination.exists():
        if offline_only:
            raise FileNotFoundError(f"Cached BIS response is missing: {destination}")
        response = fetch_response(url)
        destination.write_bytes(response.content)
        log_fetch(f"bis_{kind.lower()}", url, len(response.content.splitlines()) - 1)
    frame = pd.read_csv(destination, dtype=str)
    frame.columns = [str(column).strip().upper() for column in frame.columns]
    if "COLLECTION" in frame and kind == "WS_XRU":
        frame = frame.loc[frame["COLLECTION"].eq("E")].copy()
    if "TIME_PERIOD" not in frame or "OBS_VALUE" not in frame:
        raise ValueError(f"BIS {kind} response lacks TIME_PERIOD/OBS_VALUE columns")
    if "REF_AREA" not in frame:
        raise ValueError(f"BIS {kind} response lacks REF_AREA country codes")
    frame["OBS_VALUE"] = pd.to_numeric(frame["OBS_VALUE"], errors="coerce")
    frame = frame.dropna(subset=["OBS_VALUE"])
    periods = frame["TIME_PERIOD"].astype(str).str.replace("-M", "-", regex=False)
    frame["month"] = pd.PeriodIndex(periods, freq="M").astype(str)
    return frame


def fetch_fx(*, offline_only: bool = False) -> pd.DataFrame:
    countries = list(load_config()["sample"]["countries"])
    country_key = "+".join(countries)
    frame = _load_or_fetch(
        "WS_XRU",
        f"M.{country_key}..E",
        offline_only=offline_only,
    )
    if "COLLECTION" not in frame:
        raise ValueError("BIS FX response lacks COLLECTION")
    selected = frame.loc[
        frame["REF_AREA"].isin(countries) & frame["COLLECTION"].eq("E")
    ].copy()
    if selected.duplicated(["REF_AREA", "month"]).any():
        raise ValueError("BIS FX response has multiple end-of-period series per country/month")
    missing = sorted(set(countries) - set(selected["REF_AREA"]))
    if missing:
        raise ValueError(f"BIS FX response has no COLLECTION=E rows for: {missing}")
    return selected


def fetch_cpi(*, offline_only: bool = False) -> pd.DataFrame:
    countries = load_config()["sample"]["bis_cpi_countries"]
    return _load_or_fetch(
        "WS_LONG_CPI",
        f'M.{"+".join(countries)}.771',
        offline_only=offline_only,
    )


def fetch_policy(*, offline_only: bool = False) -> pd.DataFrame:
    countries = load_config()["sample"]["bis_policy_countries"]
    return _load_or_fetch(
        "WS_CBPOL",
        f'M.{"+".join(countries)}',
        offline_only=offline_only,
    )


def fetch_all() -> None:
    failures = []
    for name, fetcher in (
        ("FX", fetch_fx),
        ("CPI", fetch_cpi),
        ("policy rate", fetch_policy),
    ):
        try:
            fetcher()
        except Exception as exc:
            failures.append(f"{name}: {exc}")
    if failures:
        raise RuntimeError("BIS fetch failures: " + "; ".join(failures))


if __name__ == "__main__":
    fetch_all()
