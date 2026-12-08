from __future__ import annotations

import csv
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from sfx.config import path


def fetch_response(
    url: str,
    *,
    headers: dict[str, str] | None = None,
    retries: int = 4,
    timeout: int = 90,
) -> requests.Response:
    error: Exception | None = None
    for attempt in range(retries):
        try:
            response = requests.get(url, headers=headers, timeout=timeout)
            response.raise_for_status()
            return response
        except requests.RequestException as exc:
            error = exc
            if attempt + 1 < retries:
                time.sleep(min(2**attempt, 30))
    log_fetch("request", url, str(error), "error")
    raise RuntimeError(f"Request failed after {retries} attempts: {url}: {error}") from error


def log_fetch(source: str, url: str, rows: int | str, status: str = "ok") -> None:
    log_path = path("data", "raw", "fetch_log.csv")
    exists = log_path.exists()
    with log_path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["source", "url", "utc_time", "rows", "status"],
            lineterminator="\n",
        )
        if not exists:
            writer.writeheader()
        writer.writerow(
            {
                "source": source,
                "url": url,
                "utc_time": datetime.now(UTC).isoformat(),
                "rows": rows,
                "status": status,
            }
        )


def write_csv(frame: pd.DataFrame, relative_path: str, *, index: bool = False) -> Path:
    output = path(*relative_path.split("/"))
    frame.to_csv(output, index=index)
    return output


def write_json(value: Any, relative_path: str) -> Path:
    output = path(*relative_path.split("/"))
    output.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return output


def read_source_csv(name: str) -> pd.DataFrame:
    source = path("data", "raw", name)
    return pd.read_csv(source)


def relative(path_value: Path) -> str:
    return str(Path(path_value).relative_to(path_value.parents[2]))
