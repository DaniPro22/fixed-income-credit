"""Small OLS helper with robust covariance, to avoid a heavier dependency."""

from __future__ import annotations

import numpy as np
import pandas as pd


def ols(y: pd.Series, x: pd.DataFrame, groups: pd.Series | None = None) -> dict:
    """OLS with HC1 errors, or errors clustered by `groups`. Adds the intercept."""
    design = np.column_stack([np.ones(len(x)), x.to_numpy(float)])
    names = ["const", *x.columns]
    target = y.to_numpy(float)
    beta, _, rank, _ = np.linalg.lstsq(design, target, rcond=None)
    if rank < design.shape[1]:
        raise ValueError("Collinear regressors")
    residual = target - design @ beta
    n, k = design.shape
    scores = design * residual[:, None]
    if groups is None:
        meat, scale = scores.T @ scores, n / (n - k)
    else:
        codes = pd.factorize(groups)[0]
        g = codes.max() + 1
        sums = np.zeros((g, k))
        np.add.at(sums, codes, scores)
        meat, scale = sums.T @ sums, g / (g - 1) * (n - 1) / (n - k)
    bread = np.linalg.inv(design.T @ design)
    se = np.sqrt(np.diag(bread @ meat @ bread) * scale)
    r2 = 1 - residual @ residual / ((target - target.mean()) ** 2).sum()
    table = pd.DataFrame({"coef": beta, "se": se, "t": beta / se}, index=names)
    return {"table": table, "r2": float(r2), "residual": pd.Series(residual, y.index), "n": n}


def performance(returns: pd.Series, periods: int = 252) -> dict:
    """Annualised return, volatility and maximum drawdown of simple periodic returns."""
    wealth = (1 + returns).cumprod()
    years = len(returns) / periods
    return {
        "total_return": float(wealth.iloc[-1] - 1),
        "annual_return": float(wealth.iloc[-1] ** (1 / years) - 1),
        "annual_vol": float(returns.std() * periods**0.5),
        "max_drawdown": float((wealth / np.maximum(wealth.cummax(), 1) - 1).min()),
    }
