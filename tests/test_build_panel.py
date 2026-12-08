import numpy as np
import pandas as pd

from sfx.build_panel import (
    _cpi_observations,
    add_fx_features,
    adjust_redenominations,
    choose_fx_rate,
)
from sfx.fetch_bis import fetch_fx


def test_panel_fx_features_use_log_changes_and_argentina_blue():
    frame = pd.DataFrame(
        {
            "iso2": ["AR", "AR", "AR", "BR", "BR", "BR"],
            "month": ["2020-01", "2020-02", "2020-03"] * 2,
            "fx_off": [10.0, 11.0, 12.0, 2.0, 4.0, 8.0],
            "fx_blue": [50.0, 100.0, 200.0, np.nan, np.nan, np.nan],
        }
    )
    chosen = choose_fx_rate(frame)
    assert chosen.loc[chosen["iso2"].eq("AR"), "fx"].tolist() == [50, 100, 200]
    assert chosen.loc[chosen["iso2"].eq("BR"), "fx"].tolist() == [2, 4, 8]
    changes = add_fx_features(chosen)
    february = changes.loc[
        changes["iso2"].eq("BR") & changes["month"].eq("2020-02"),
        "dep",
    ].item()
    assert abs(february - 100 * np.log(2)) < 1e-10


def test_ve_pre_redenomination_values_are_divided_by_one_million():
    frame = pd.DataFrame(
        {
            "iso2": ["VE", "VE", "VE"],
            "month": ["2021-09", "2021-10", "2021-11"],
            "fx_off": [4.128e6, 4.377, 4.4],
        }
    )
    adjusted = adjust_redenominations(frame)
    assert adjusted["fx_off"].tolist() == [4.128, 4.377, 4.4]


def test_bis_and_imf_inflation_use_their_specified_constructions():
    months = pd.period_range("2020-01", "2021-01", freq="M").astype(str)
    bis = pd.DataFrame(
        {
            "REF_AREA": ["MA", "MA"],
            "month": ["2020-01", "2020-02"],
            "OBS_VALUE": [-0.4931, 0.0],
        }
    )
    imf = pd.DataFrame(
        {
            "iso2": ["BD"] * len(months),
            "month": months,
            "value": [100.0] * 12 + [110.0],
        }
    )
    inflation = _cpi_observations(bis, imf)
    bis_inflation = inflation.loc[inflation["iso2"].eq("MA"), "infl"].tolist()
    imf_inflation = inflation.loc[
        inflation["iso2"].eq("BD") & inflation["month"].eq("2021-01"),
        "infl",
    ].item()

    assert bis_inflation == [-0.4931, 0.0]
    assert np.isclose(imf_inflation, 10.0)

    gapped = pd.concat(
        [imf.iloc[[0]].assign(month="2019-12"), imf.loc[imf["month"].ne("2020-01")]]
    )
    inflation = _cpi_observations(bis, gapped)
    assert np.isnan(inflation.loc[inflation["month"].eq("2021-01"), "infl"].item())


def test_fetch_fx_selects_by_ref_area_not_currency_code(monkeypatch):
    raw = pd.DataFrame(
        {
            "REF_AREA": ["VE", "VE", "AR"],
            "CURRENCY": ["VEF", "VES", "ARS"],
            "COLLECTION": ["E", "A", "E"],
            "month": ["2021-10", "2021-10", "2021-10"],
            "OBS_VALUE": [4.377, 4.377, 1.0],
        }
    )
    monkeypatch.setattr(
        "sfx.fetch_bis.load_config",
        lambda: {"sample": {"countries": {"VE": "VES", "AR": "ARS"}}},
    )
    monkeypatch.setattr(
        "sfx.fetch_bis._load_or_fetch",
        lambda *args, **kwargs: raw,
    )

    selected = fetch_fx(offline_only=True)

    assert selected[["REF_AREA", "CURRENCY", "COLLECTION"]].to_dict("records") == [
        {"REF_AREA": "VE", "CURRENCY": "VEF", "COLLECTION": "E"},
        {"REF_AREA": "AR", "CURRENCY": "ARS", "COLLECTION": "E"},
    ]
