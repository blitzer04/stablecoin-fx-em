from __future__ import annotations

from collections.abc import Callable

from sfx.fetch_bis import fetch_all as fetch_bis
from sfx.fetch_bluelytics import fetch as fetch_bluelytics
from sfx.fetch_defillama import fetch as fetch_defillama
from sfx.fetch_imf import fetch as fetch_imf
from sfx.fetch_trends import fetch_trends
from sfx.io import log_fetch


def main() -> None:
    jobs: list[tuple[str, Callable[[], object]]] = [
        ("BIS", fetch_bis),
        ("Bluelytics", fetch_bluelytics),
        ("IMF CPI", fetch_imf),
        ("Google Trends", fetch_trends),
        ("DefiLlama", fetch_defillama),
    ]
    failures = []
    for label, job in jobs:
        try:
            result = job()
            if label == "Google Trends":
                result = {key: len(value) for key, value in result.items()}
            elif hasattr(result, "__len__"):
                result = len(result)
            print(f"{label}: fetched/cached {result}")
        except Exception as exc:
            failures.append((label, str(exc)))
            log_fetch(label.lower().replace(" ", "_"), "see fetch output", str(exc), "error")
            print(f"{label}: FAILED: {exc}")
    if failures:
        details = "; ".join(f"{label}: {error}" for label, error in failures)
        raise RuntimeError(f"One or more data sources failed: {details}")


if __name__ == "__main__":
    main()
