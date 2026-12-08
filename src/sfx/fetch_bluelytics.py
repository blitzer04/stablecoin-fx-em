from __future__ import annotations

import json

import pandas as pd

from sfx.config import load_config, path
from sfx.io import fetch_response, log_fetch


def fetch(*, offline_only: bool = False) -> pd.DataFrame:
    url = load_config()["sources"]["bluelytics"]
    destination = path("data", "raw", "bluelytics_evolution.json")
    if not destination.exists():
        if offline_only:
            raise FileNotFoundError(f"Cached Bluelytics response is missing: {destination}")
        response = fetch_response(url)
        destination.write_bytes(response.content)
        payload = response.json()
        log_fetch("bluelytics", url, len(payload))
    else:
        payload = json.loads(destination.read_text(encoding="utf-8"))
    observations = payload.get("values", payload) if isinstance(payload, dict) else payload
    frame = pd.DataFrame(observations)
    if not {"source", "value_sell"}.issubset(frame.columns):
        raise ValueError("Bluelytics response lacks source/value_sell fields")
    frame = frame.loc[frame["source"].eq("Blue")].copy()
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    frame["value_sell"] = pd.to_numeric(frame["value_sell"], errors="coerce")
    frame = frame.dropna(subset=["date", "value_sell"])
    frame["month"] = frame["date"].dt.to_period("M").astype(str)
    return frame.sort_values("date").groupby("month", as_index=False).tail(1).reset_index(drop=True)


if __name__ == "__main__":
    fetch()
