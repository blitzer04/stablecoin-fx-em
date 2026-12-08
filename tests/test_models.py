import numpy as np
import pandas as pd
import pytest

from sfx.models import fit_iv, fit_ols, wild_cluster_pvalue


@pytest.fixture
def synthetic_panel():
    rng = np.random.default_rng(202406)
    countries = [f"C{index:02}" for index in range(30)]
    months = pd.period_range("2020-01", periods=54, freq="M").astype(str)
    rows = []
    country_effects = rng.normal(0, 10, len(countries))
    month_effects = rng.normal(0, 2, len(months))
    exposure = rng.uniform(0.1, 1, len(countries))
    global_shock = rng.normal(size=len(months))
    for i, country in enumerate(countries):
        for t, month in enumerate(months):
            instrument = exposure[i] * global_shock[t]
            x = 1.2 * instrument + rng.normal(0, 0.25)
            dep = (
                0.5 * x
                + country_effects[i]
                + month_effects[t]
                + rng.normal(0, 0.4)
            )
            rows.append(
                {
                    "iso2": country,
                    "month": month,
                    "x": x,
                    "instrument": instrument,
                    "dep": dep,
                    "month_only": month_effects[t],
                }
            )
    return pd.DataFrame(rows)


def test_ols_and_shift_share_iv_recover_known_coefficient(synthetic_panel):
    ols = fit_ols(synthetic_panel, "dep", "x")
    iv = fit_iv(synthetic_panel, "dep", "x", "instrument")
    assert abs(ols.coef - 0.5) < 0.05
    assert abs(iv.coef - 0.5) < 0.1


def test_iv_includes_constant_and_fixed_effects(synthetic_panel):
    ols = fit_ols(synthetic_panel, "dep", "x")
    iv = fit_iv(synthetic_panel, "dep", "x", "x")
    assert abs(iv.coef - ols.coef) < 1e-8
    names = iv.result.params.index
    assert "const" in names
    assert any(name.startswith("entity_") for name in names)
    assert any(name.startswith("time_") for name in names)


def test_wild_cluster_bootstrap_is_reproducible_and_ols_only(synthetic_panel):
    ols = fit_ols(synthetic_panel, "dep", "x")
    pvalue = wild_cluster_pvalue(ols, reps=3, seed=42)
    assert 0 <= pvalue <= 1
    assert wild_cluster_pvalue(ols, reps=3, seed=42) == pvalue
    iv = fit_iv(synthetic_panel, "dep", "x", "instrument")
    assert iv.se_dk is None
    with pytest.raises(ValueError, match="only available for OLS"):
        wild_cluster_pvalue(iv, reps=3, seed=42)


def test_wrapper_rejects_regressor_absorbed_by_month_effects(synthetic_panel):
    with pytest.raises(ValueError, match="absorbed"):
        fit_ols(synthetic_panel, "dep", "month_only")
