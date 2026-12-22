"""Total-return backtests on daily prices, with drifting weights and bid-ask costs."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .bonds import CashflowTable


def total_returns(prices: pd.DataFrame, cashflows: CashflowTable) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Daily simple total returns (clean move + accrual + coupon) and the dirty prices.

    A bond has no return on its first quoted day.
    """
    if not prices.columns.equals(cashflows.isins):
        raise ValueError("Prices and cash flows must share the same bond order")
    accrued = np.array([cashflows.accrued(d) for d in prices.index])
    coupons = np.zeros_like(accrued)
    for i in range(1, len(prices)):
        coupons[i] = cashflows.paid_between(prices.index[i - 1], prices.index[i])
    dirty = prices + accrued
    returns = (dirty + coupons) / dirty.shift(1) - 1
    return returns, dirty


def month_starts(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """First business day available in each calendar month."""
    return pd.DatetimeIndex(index.to_series().groupby([index.year, index.month]).first())


@dataclass
class BacktestResult:
    net: pd.Series
    gross: pd.Series
    turnover: pd.Series  # sum of absolute trades at each rebalance (buy + sell)
    cost: pd.Series
    weights: dict


def run_backtest(returns: pd.DataFrame, targets: dict, half_spread: pd.Series) -> BacktestResult:
    """Hold target weights set at the close of each key date and let them drift in between.

    `targets` maps a date to a Series of weights that sum to one. Trades pay half the bid-ask
    spread of each bond on the amount traded, including the first purchase.
    """
    dates = returns.index[returns.index >= min(targets)]
    values = returns.fillna(0.0)
    position = pd.Series(dtype=float)
    gross, net, turnover, cost = {}, {}, {}, {}
    for date in dates:
        day = 0.0
        if len(position):
            r = values.loc[date, position.index]
            day = float((position * r).sum())
            position = position * (1 + r) / (1 + day)
        fee = 0.0
        if date in targets:
            target = targets[date]
            if abs(target.sum() - 1) > 1e-6:
                raise ValueError(f"Weights on {date:%Y-%m-%d} add up to {target.sum():.4f}")
            trade = target.sub(position, fill_value=0.0).abs()
            fee = float((trade * half_spread.reindex(trade.index)).sum())
            turnover[date], cost[date] = float(trade.sum()), fee
            position = target
        gross[date] = day
        net[date] = (1 + day) * (1 - fee) - 1
    return BacktestResult(pd.Series(net), pd.Series(gross), pd.Series(turnover), pd.Series(cost), targets)


def equal_weight_targets(prices: pd.DataFrame, dates) -> dict:
    out = {}
    for date in dates:
        alive = prices.columns[prices.loc[date].notna()]
        out[date] = pd.Series(1 / len(alive), index=alive)
    return out


def compare(portfolio: pd.Series, benchmark: pd.Series) -> dict:
    """Tracking statistics from weekly returns, which soften asynchronous closing times."""
    frame = pd.concat([portfolio, benchmark], axis=1, keys=["p", "b"]).dropna()
    weekly = (1 + frame).resample("W-FRI").prod() - 1
    active = weekly["p"] - weekly["b"]
    return {
        "beta": float(weekly.cov().loc["p", "b"] / weekly["b"].var()),
        "correlation": float(weekly.corr().loc["p", "b"]),
        "tracking_error": float(active.std() * 52**0.5),
        "excess_annual": float(
            (1 + frame["p"]).prod() ** (252 / len(frame)) - (1 + frame["b"]).prod() ** (252 / len(frame))
        ),
    }
