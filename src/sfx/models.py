from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from linearmodels.iv import IV2SLS
from linearmodels.panel import PanelOLS


@dataclass
class ModelFit:
    coef: float
    se: float
    p: float
    se_dk: float | None
    p_dk: float | None
    n: int
    n_countries: int
    result: Any
    frame: pd.DataFrame
    outcome: str
    regressor: str
    controls: tuple[str, ...]
    instrument: str | None = None
    p_wild: float | None = None

    def numbers(self) -> dict[str, float | int | None]:
        return {
            "coef": self.coef,
            "se": self.se,
            "p": self.p,
            "p_wild": self.p_wild,
            "se_dk": self.se_dk,
            "p_dk": self.p_dk,
            "N": self.n,
            "n_countries": self.n_countries,
        }


def _prepare(
    data: pd.DataFrame,
    outcome: str,
    regressor: str,
    controls: list[str],
    instrument: str | None = None,
) -> pd.DataFrame:
    required = ["iso2", "month", outcome, regressor, *controls]
    if instrument:
        required.append(instrument)
    required = list(dict.fromkeys(required))
    absent = [column for column in required if column not in data]
    if absent:
        raise ValueError(f"Requested model columns are missing: {absent}")
    frame = data[required].copy().dropna().sort_values(["iso2", "month"]).reset_index(drop=True)
    if frame.empty:
        raise ValueError("No complete observations are available for the requested model")
    frame["iso2"] = frame["iso2"].astype(str)
    frame["month"] = pd.to_datetime(frame["month"].astype(str))
    columns = [outcome, regressor, *controls]
    if instrument:
        columns.append(instrument)
    if not np.isfinite(frame[columns].to_numpy(dtype=float)).all():
        raise ValueError("Model inputs contain non-finite values")
    identified = [regressor, *controls]
    if instrument and instrument != regressor:
        identified.append(instrument)
    _assert_identified(frame, identified)
    return frame


def _fixed_effect_design(frame: pd.DataFrame) -> np.ndarray:
    entities = pd.get_dummies(frame["iso2"], prefix="entity", drop_first=True, dtype=float)
    times = pd.get_dummies(frame["month"], prefix="time", drop_first=True, dtype=float)
    return np.column_stack([np.ones(len(frame)), entities.to_numpy(), times.to_numpy()])


def _assert_identified(frame: pd.DataFrame, columns: list[str]) -> None:
    if not columns:
        return
    fixed_effects = _fixed_effect_design(frame)
    x = frame[columns].to_numpy(dtype=float)
    residualized = x - fixed_effects @ np.linalg.lstsq(fixed_effects, x, rcond=None)[0]
    norms = np.linalg.norm(residualized, axis=0)
    scale = np.maximum(np.linalg.norm(x, axis=0), 1.0)
    absorbed = [
        name
        for name, norm, base in zip(columns, norms, scale, strict=True)
        if norm <= 1e-10 * base
    ]
    if absorbed:
        raise ValueError(f"Requested regressor(s) absorbed by country/month FE: {absorbed}")
    if np.linalg.matrix_rank(residualized, tol=1e-10) < len(columns):
        raise ValueError(f"Requested regressors are collinear after fixed effects: {columns}")


def fit_ols(
    data: pd.DataFrame,
    outcome: str,
    regressor: str,
    controls: list[str] | None = None,
    *,
    dk_min_bandwidth: int | None = 0,
) -> ModelFit:
    controls = controls or []
    frame = _prepare(data, outcome, regressor, controls)
    indexed = frame.set_index(["iso2", "month"])
    dependent = indexed[outcome]
    exogenous = indexed[[regressor, *controls]]
    fitted = PanelOLS(
        dependent,
        exogenous,
        entity_effects=True,
        time_effects=True,
        drop_absorbed=False,
        check_rank=True,
    )
    result = fitted.fit(cov_type="clustered", cluster_entity=True, group_debias=True)
    dk = None
    if dk_min_bandwidth is not None:
        months = frame["month"].nunique()
        bandwidth = max(dk_min_bandwidth, int(4 * (months / 100) ** (2 / 9)))
        dk = fitted.fit(cov_type="kernel", kernel="bartlett", bandwidth=min(bandwidth, months - 1))
    return ModelFit(
        coef=float(result.params[regressor]),
        se=float(result.std_errors[regressor]),
        p=float(result.pvalues[regressor]),
        se_dk=float(dk.std_errors[regressor]) if dk is not None else None,
        p_dk=float(dk.pvalues[regressor]) if dk is not None else None,
        n=int(result.nobs),
        n_countries=int(frame["iso2"].nunique()),
        result=result,
        frame=frame,
        outcome=outcome,
        regressor=regressor,
        controls=tuple(controls),
    )


def fit_iv(
    data: pd.DataFrame,
    outcome: str,
    endog: str,
    instrument: str,
    controls: list[str] | None = None,
) -> ModelFit:
    controls = controls or []
    frame = _prepare(data, outcome, endog, controls, instrument)
    fixed = _fixed_effect_design(frame)
    fixed_names = ["const"] + [
        f"entity_{value}" for value in pd.unique(frame["iso2"])[1:]
    ] + [f"time_{value}" for value in pd.unique(frame["month"])[1:]]
    exog = pd.DataFrame(fixed, columns=fixed_names, index=frame.index)
    if controls:
        exog = pd.concat([exog, frame[controls].reset_index(drop=True)], axis=1)
    endogenous = frame[[endog]].reset_index(drop=True)
    instruments = frame[[instrument]].reset_index(drop=True)
    dependent = frame[outcome].reset_index(drop=True)
    clusters = frame["iso2"].reset_index(drop=True)
    fitted = IV2SLS(dependent, exog, endogenous, instruments)
    result = fitted.fit(cov_type="clustered", clusters=clusters, debiased=True)
    return ModelFit(
        coef=float(result.params[endog]),
        se=float(result.std_errors[endog]),
        p=float(result.pvalues[endog]),
        se_dk=None,
        p_dk=None,
        n=int(result.nobs),
        n_countries=int(frame["iso2"].nunique()),
        result=result,
        frame=frame,
        outcome=outcome,
        regressor=endog,
        controls=tuple(controls),
        instrument=instrument,
    )


def _cluster_covariance(
    design: np.ndarray,
    residual: np.ndarray,
    cluster_codes: np.ndarray,
    bread: np.ndarray,
) -> np.ndarray:
    unique, inverse = np.unique(cluster_codes, return_inverse=True)
    scores = np.zeros((len(unique), design.shape[1]))
    np.add.at(scores, inverse, design * residual[:, None])
    covariance = bread @ (scores.T @ scores) @ bread
    observations, parameters = design.shape
    if len(unique) > 1 and observations > parameters:
        covariance *= len(unique) / (len(unique) - 1) * (observations - 1) / (
            observations - parameters
        )
    return covariance


def _ols_bootstrap_t(
    design: np.ndarray,
    response: np.ndarray,
    restriction: np.ndarray,
    target: int,
    cluster_codes: np.ndarray,
    rng: np.random.Generator,
    reps: int,
) -> np.ndarray:
    bread = np.linalg.pinv(design.T @ design)
    restricted = design[:, restriction]
    fitted_null = restricted @ (np.linalg.pinv(restricted) @ response)
    residual_null = response - fitted_null
    inverse = np.linalg.pinv(design)
    codes = np.unique(cluster_codes)
    bootstrap_t = []
    for _ in range(reps):
        signs = rng.choice(np.array([-1.0, 1.0]), size=len(codes))
        wild = dict(zip(codes, signs, strict=True))
        y_star = fitted_null + residual_null * np.array([wild[code] for code in cluster_codes])
        beta = inverse @ y_star
        residual = y_star - design @ beta
        covariance = _cluster_covariance(design, residual, cluster_codes, bread)
        standard_error = float(np.sqrt(max(covariance[target, target], 0.0)))
        bootstrap_t.append(beta[target] / standard_error if standard_error else 0.0)
    return np.asarray(bootstrap_t)


def wild_cluster_pvalue(
    fit: ModelFit,
    *,
    reps: int = 999,
    seed: int = 42,
) -> float:
    if fit.instrument is not None:
        raise ValueError("Wild-cluster bootstrap is only available for OLS")
    frame = fit.frame.reset_index(drop=True)
    fixed = _fixed_effect_design(frame)
    controls = frame[list(fit.controls)].to_numpy(dtype=float) if fit.controls else np.empty(
        (len(frame), 0)
    )
    design = np.column_stack(
        [fixed, controls, frame[fit.regressor].to_numpy(dtype=float)]
    )
    response = frame[fit.outcome].to_numpy(dtype=float)
    target = design.shape[1] - 1
    cluster_codes, _ = pd.factorize(frame["iso2"], sort=True)
    restriction = np.arange(design.shape[1]) != target
    rng = np.random.default_rng(seed)
    values = _ols_bootstrap_t(design, response, restriction, target, cluster_codes, rng, reps)
    observed = fit.coef / fit.se
    fit.p_wild = float((1 + np.count_nonzero(np.abs(values) >= abs(observed))) / (reps + 1))
    return fit.p_wild
