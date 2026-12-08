import numpy as np
import pandas as pd
import pytest

from sfx.validate import validate_panel


def _panel(countries, months):
    rows = []
    for iso2 in countries:
        for month in months:
            rows.append(
                {
                    "iso2": iso2,
                    "month": month,
                    "fx_off": 1.0,
                    "dep": 0.0,
                    "usdt": 0.0,
                    "fx": 1.0,
                }
            )
    return pd.DataFrame(rows)


def test_validate_rejects_injected_thousandfold_fx_spike():
    months = ["2020-01", "2020-02", "2020-03"]
    frame = _panel(["AR"], months)
    frame.loc[frame["month"].eq("2020-02"), "fx"] *= 1000
    frame["dep"] = frame.groupby("iso2")["fx"].transform(lambda value: 100 * np.log(value).diff())
    with pytest.raises(ValueError, match=r"\|dep\| > 200"):
        validate_panel(frame, countries=["AR"], months=months)


def test_validate_rejects_unadjusted_redenomination():
    months = ["2021-09", "2021-10", "2021-11"]
    frame = _panel(["VE"], months)
    fx = [4.128e6, 4.377, 4.4]
    frame["fx"] = fx
    frame["dep"] = 100 * np.log(frame["fx"]).diff()
    with pytest.raises(ValueError, match=r"\|dep\| > 200"):
        validate_panel(frame, countries=["VE"], months=months)


def test_validate_allows_nonpositive_bis_year_on_year_inflation():
    months = ["2020-01", "2020-02", "2020-03"]
    frame = _panel(["MA"], months)
    frame["cpi"] = [-0.4931, 0.0, 0.2938]
    frame["cpi_source"] = "BIS_YOY"
    frame["infl"] = frame["cpi"]
    validate_panel(frame, countries=["MA"], months=months)


def test_validate_rejects_nonpositive_imf_cpi_index_values():
    months = ["2020-01", "2020-02", "2020-03"]
    frame = _panel(["BD"], months)
    frame["cpi"] = [100.0, 0.0, 101.0]
    frame["cpi_source"] = "IMF_INDEX"
    frame["infl"] = [0.0, np.nan, np.nan]
    with pytest.raises(ValueError, match="IMF CPI index contains values at or below zero"):
        validate_panel(frame, countries=["BD"], months=months)


def test_validate_rejects_inflation_above_one_thousand_percent():
    months = ["2020-01", "2020-02", "2020-03"]
    frame = _panel(["MA"], months)
    frame["infl"] = [0.0, 1000.1, 0.0]
    with pytest.raises(ValueError, match=r"\|infl\| > 1000"):
        validate_panel(frame, countries=["MA"], months=months)
