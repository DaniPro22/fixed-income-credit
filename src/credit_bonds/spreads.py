"""What explains the spread: cross-sectional model shared by the analysis and the strategy."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .stats import ols


def characteristics(universe: pd.DataFrame, duration: pd.Series, with_quotes: bool = True) -> pd.DataFrame:
    """Regressors of the cross-sectional spread model.

    Duration enters as a piecewise-linear function, so the slope can differ by maturity. The
    base category is a senior unsecured, non-financial bond in the A bucket.
    `with_quotes=False` drops the bid-ask spread, which is only known on the last day.
    """
    d = duration.clip(upper=15)
    x = pd.DataFrame({"duration": d}, index=duration.index)
    for knot in (2, 4, 7):
        # A knot with almost no bonds on one side cannot be told apart from the intercept.
        if min((d < knot).sum(), (d > knot).sum()) < 20:
            continue
        x[f"duration>{knot}"] = (d - knot).clip(lower=0)
    u = universe.loc[duration.index]
    for group in ("AAA/AA", "BBB", "HY", "NR"):
        x[f"rating {group}"] = (u["rating_group"] == group).astype(float)
    for level in ("Sr Non Preferred", "Sr Preferred", "Subordinated", "Jr Subordinated"):
        x[level] = (u["Seniority"] == level).astype(float)
    secured = u["Seniority"].isin(["Secured", "1st lien"]).astype(float)
    x["Secured"] = secured
    x["Financial"] = (u["Industry Sector"] == "Financial").astype(float)
    x["fixed-to-floating"] = (u["Coupon Type"] == "VARIABLE").astype(float)
    x["log size"] = np.log(u["Outstanding Amount"] / 5e8)
    x["coupon"] = u["Coupon"]
    if with_quotes:
        # Bid-ask per year of duration: the cost in yield terms, in basis points.
        x["bid-ask (bp of yield)"] = 2e4 * u["half_spread"] / duration.clip(lower=0.5)
    return x.loc[:, x.nunique() > 1]


def explain_spreads(universe: pd.DataFrame, duration: pd.Series, spread_bp: pd.Series) -> dict:
    """OLS of the Z-spread with errors clustered by issuer, plus R2 of nested models."""
    x = characteristics(universe, duration)
    full = ols(spread_bp, x, universe["Issuer"])
    rating = [c for c in x if c.startswith("rating")]
    term = [c for c in x if c.startswith("duration")]
    structure = [c for c in x if c not in rating + term + ["bid-ask (bp of yield)"]]
    nested, used = {}, []
    for label, block in (("rating", rating), ("+ duration", term), ("+ structure and sector", structure)):
        used = used + block
        nested[label] = ols(spread_bp, x[used])["r2"]
    nested["+ bid-ask"] = full["r2"]
    return {**full, "nested_r2": nested}
