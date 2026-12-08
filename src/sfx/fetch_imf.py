from __future__ import annotations

import pandas as pd

from sfx.config import load_config, path
from sfx.io import fetch_response, log_fetch


def fetch(*, offline_only: bool = False) -> pd.DataFrame:
    config = load_config()
    iso3s = "+".join(config["sample"]["imf_countries"].values())
    url = (
        f'{config["sources"]["imf"]}/+/{iso3s}.CPI._T.IX.M'
        f'?c%5BTIME_PERIOD%5D=ge:{config["sample"]["cpi_start"]}'
    )
    destination = path("data", "raw", "imf_cpi.csv")
    if not destination.exists():
        if offline_only:
            raise FileNotFoundError(f"Cached IMF response is missing: {destination}")
        response = fetch_response(
            url,
            headers={"Accept": "application/vnd.sdmx.data+csv"},
        )
        destination.write_bytes(response.content)
        rows = max(len(response.content.decode("utf-8", errors="replace").splitlines()) - 1, 0)
        log_fetch("imf_cpi", url, rows)
    frame = pd.read_csv(destination, dtype=str)
    frame.columns = [str(column).strip().upper() for column in frame.columns]
    country_column = next(
        (
            column
            for column in ("REF_AREA", "COUNTRY", "GEO_AREA", "COUNTRY_CODE")
            if column in frame
        ),
        None,
    )
    time_column = next(
        (column for column in ("TIME_PERIOD", "TIME", "PERIOD") if column in frame),
        None,
    )
    value_column = next(
        (column for column in ("OBS_VALUE", "VALUE") if column in frame),
        None,
    )
    if not country_column or not time_column or not value_column:
        raise ValueError(f"IMF CPI CSV schema unsupported: {list(frame.columns)}")
    inverse = {value: key for key, value in config["sample"]["imf_countries"].items()}
    frame["iso2"] = frame[country_column].map(inverse)
    frame["month"] = frame[time_column].astype(str).str.replace("-M", "-", regex=False)
    frame["month"] = pd.PeriodIndex(frame["month"], freq="M").astype(str)
    frame["value"] = pd.to_numeric(frame[value_column], errors="coerce")
    return frame.dropna(subset=["iso2", "value"])[["iso2", "month", "value"]].drop_duplicates()


if __name__ == "__main__":
    fetch()
