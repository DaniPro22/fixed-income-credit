"""Own strategy: buy bonds that yield more than comparable ones, and test if it pays."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .bonds import YieldToWorst
from .spreads import characteristics
from .stats import ols


def cheapness(universe: pd.DataFrame, metrics: pd.DataFrame) -> pd.Series:
    """Residual yield (bp) after controlling for duration, rating, seniority and sector.

    The curve is only available on the last day. Fitting yields on a flexible function of
    duration absorbs the level and slope of rates on each date, so no curve is needed.
    """
    m = metrics.dropna(subset=["ytw", "duration"])
    m = m[(m["years"] > 0.75) & (m["duration"] < 15)]
    x = characteristics(universe, m["duration"], with_quotes=False)
    return ols(m["ytw"] * 1e4, x)["residual"]


def build_signals(ytw: YieldToWorst, prices: pd.DataFrame, universe: pd.DataFrame, trade_dates) -> dict:
    """Cheapness measured at the close before each trade date.

    The one-day lag matters: a mid price that is too low by mistake looks cheap and then
    "recovers", and trading on that same price would book the correction as profit.
    """
    out = {}
    for date in trade_dates:
        earlier = prices.index[prices.index < date]
        if len(earlier) == 0:
            continue
        metrics, _ = ytw.table(earlier[-1], prices.loc[earlier[-1]])
        out[date] = pd.concat([cheapness(universe, metrics).rename("cheap"), metrics], axis=1).dropna(
            subset=["cheap"]
        )
    return out


def quintiles(signal: pd.DataFrame, universe: pd.DataFrame) -> pd.Series:
    """Quintile of cheapness inside each cell of duration band and rating group (5 = cheapest)."""
    band = pd.cut(signal["duration"], [0, 2, 3, 4, 5, 7, 15])
    group = universe.loc[signal.index, "rating_group"].replace({"HY": "BBB"})
    rank = signal["cheap"].groupby([band, group], observed=True).rank(pct=True, method="first")
    return np.ceil(rank * 5).clip(1, 5).astype(int)


def neutral_weights(members: pd.Index, signal: pd.DataFrame, universe: pd.DataFrame) -> pd.Series:
    """Equal weights inside each duration-rating cell; cells weighted as in the full universe."""
    band = pd.cut(signal["duration"], [0, 2, 3, 4, 5, 7, 15])
    group = universe.loc[signal.index, "rating_group"].replace({"HY": "BBB"})
    cell = pd.Series(list(zip(band.astype(str), group, strict=True)), index=signal.index)
    share = cell.value_counts(normalize=True)
    inside = cell[members]
    weights = inside.map(share) / inside.map(inside.value_counts())
    return weights / weights.sum()


def period_returns(returns: pd.DataFrame, dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Compounded return of each bond from each trade date to the next one."""
    rows = {}
    for start, end in zip(dates[:-1], dates[1:], strict=True):
        window = returns.loc[(returns.index > start) & (returns.index <= end)]
        rows[start] = (1 + window).prod(min_count=len(window)) - 1
    return pd.DataFrame(rows).T


def information_coefficients(signals: dict, forward: pd.DataFrame, universe: pd.DataFrame) -> pd.DataFrame:
    """Monthly rank correlation of cheapness with next-month abnormal return, and its slope.

    Abnormal return is the residual of the same characteristics used to build the signal, so
    the test does not reward exposure to duration or rating. The slope is in bp of return per
    bp of cheapness; carry alone predicts 1/12.
    """
    rows = {}
    for date in forward.index:
        if date not in signals:
            continue
        s = signals[date]
        r = (forward.loc[date] * 1e4).reindex(s.index).dropna()
        s = s.loc[r.index]
        x = characteristics(universe, s["duration"], with_quotes=False)
        abnormal = ols(r, x)["residual"]
        fit = ols(abnormal, s[["cheap"]])["table"].loc["cheap"]
        rows[date] = {"ic": s["cheap"].corr(abnormal, method="spearman"), "slope": fit["coef"], "n": len(s)}
    return pd.DataFrame(rows).T
