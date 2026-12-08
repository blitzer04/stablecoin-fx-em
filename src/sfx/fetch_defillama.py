from __future__ import annotations

import json

import numpy as np
import pandas as pd

from sfx.config import load_config, path
from sfx.io import fetch_response, log_fetch


def fetch(*, offline_only: bool = False) -> pd.DataFrame:
    url = load_config()["sources"]["defillama"]
    destination = path("data", "raw", "defillama_usdt.json")
    if not destination.exists():
        if offline_only:
            raise FileNotFoundError(f"Cached DefiLlama response is missing: {destination}")
        response = fetch_response(url)
        destination.write_bytes(response.content)
        payload = response.json()
        log_fetch("defillama_usdt", url, len(payload))
    else:
        payload = json.loads(destination.read_text(encoding="utf-8"))
    frame = pd.DataFrame(payload)
    if not {"date", "totalCirculatingUSD"}.issubset(frame.columns):
        raise ValueError("DefiLlama response lacks date/totalCirculatingUSD fields")
    frame["supply"] = frame["totalCirculatingUSD"].map(
        lambda value: value.get("peggedUSD") if isinstance(value, dict) else np.nan
    )
    frame["date"] = pd.to_datetime(
        pd.to_numeric(frame["date"], errors="coerce"),
        unit="s",
        errors="coerce",
    )
    frame["supply"] = pd.to_numeric(frame["supply"], errors="coerce")
    frame = frame.dropna(subset=["date", "supply"])
    frame["month"] = frame["date"].dt.to_period("M").astype(str)
    monthly = frame.sort_values("date").groupby("month", as_index=False).tail(1).copy()
    monthly = monthly.sort_values("month").reset_index(drop=True)
    monthly["g"] = 100 * np.log(monthly["supply"]).diff()
    return monthly[["month", "supply", "g"]]


if __name__ == "__main__":
    fetch()
