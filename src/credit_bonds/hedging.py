"""Rate and credit hedges: sizing from sensitivities, then a check against realised returns."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .bonds import CashflowTable
from .curve import DiscountCurve

BP = 1e-4
CONTRACT_SIZE = 100_000
# EUR per basis point and contract, from the sensitivities supplied with the exercise
# (1.92, 5.44 and 10). They are read as basis-point value per 100 of nominal, not as
# modified duration: see `implied_futures_duration`.
FUTURES_RISK = {"Schatz": 1.92, "Bobl": 5.44, "Bund": 10.0}
DELIVERABLE_YEARS = {"Schatz": (1.75, 2.25), "Bobl": (4.5, 5.5), "Bund": (8.5, 10.5)}
MAIN_CS01_PER_10M = 4_500.0
KEY_RATES = [1.0, 2.0, 5.0, 10.0, 20.0]


def futures_dv01(name: str) -> float:
    return FUTURES_RISK[name] * CONTRACT_SIZE * BP


def implied_futures_duration(prices: dict) -> pd.DataFrame:
    """Two readings of the supplied figure against the maturity range of deliverable bonds.

    A coupon bond cannot have a duration above its maturity. Read as duration, 5.44 for the
    Bobl sits at the very top of a 4.5 to 5.5 year basket, which would need a zero-coupon
    bond. Divided by the futures price the three figures fall where they should.
    """
    rows = {}
    for name, risk in FUTURES_RISK.items():
        low, high = DELIVERABLE_YEARS[name]
        rows[name] = {
            "supplied": risk, "price": prices[name], "implied_duration": risk / prices[name] * 100,
            "basket_min": low, "basket_max": high,
        }  # fmt: skip
    return pd.DataFrame(rows).T


def sensitivities(
    table: CashflowTable, date, curve: DiscountCurve, spread: np.ndarray, holdings: np.ndarray
) -> dict:
    """DV01, CS01 and key-rate DV01 in EUR per basis point. `holdings` is market value in EUR.

    Positive numbers are losses when the rate or the spread rises. With a constant Z-spread a
    parallel move of the zero curve and a parallel move of the spread are the same bump, so
    DV01 and CS01 coincide by construction for fixed cash flows.
    """
    base = table.price_from_curve(date, curve, spread)
    units = holdings / base

    def loss(up, down):
        return float(units @ (down - up) / 2)

    cs01 = loss(table.price_from_curve(date, curve, spread + BP), table.price_from_curve(date, curve, spread - BP))
    key = {
        k: loss(
            table.price_from_curve(date, curve.bumped(k, KEY_RATES), spread),
            table.price_from_curve(date, curve.bumped(k, KEY_RATES, -BP), spread),
        )
        for k in KEY_RATES
    }
    return {"dv01": sum(key.values()), "cs01": cs01, "key_rate": pd.Series(key)}


def futures_hedge(dv01: float) -> pd.DataFrame:
    """Contracts to sell with each future, and what is left after rounding."""
    rows = {}
    for name in FUTURES_RISK:
        unit = futures_dv01(name)
        n = round(dv01 / unit)
        rows[name] = {
            "dv01_contract": unit, "exact": dv01 / unit, "contracts": n,
            "residual_dv01": dv01 - n * unit, "dv01_short_100": dv01 - 100 * unit,
        }  # fmt: skip
    return pd.DataFrame(rows).T


def two_futures_hedge(key_rate: pd.Series) -> dict:
    """Schatz and Bobl contracts that match the total DV01 and its average tenor.

    The DV01-weighted tenor of the portfolio is split between the 2-year and 5-year points,
    so the pair also covers part of a steepening, which a single future cannot do.
    """
    total = key_rate.sum()
    centre = float((key_rate * key_rate.index).sum() / total)
    # Weight on the Bobl so that the DV01-weighted tenor of the hedge equals the portfolio's.
    share = float(np.clip((centre - 2.0) / (5.0 - 2.0), 0, 1))
    return {
        "centre_years": centre,
        "Schatz": round(total * (1 - share) / futures_dv01("Schatz")),
        "Bobl": round(total * share / futures_dv01("Bobl")),
    }


def roll_days(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Days on which a generic front-month series jumps to the next Eurex contract.

    Delivery is on the 10th of March, June, September and December (or the next business day)
    and trading stops two business days before, so the new contract appears one business day
    before delivery. The price jump on that day is not a return.
    """
    out = []
    for year in range(index[0].year, index[-1].year + 1):
        for month in (3, 6, 9, 12):
            tenth = pd.Timestamp(year, month, 10)
            delivery = index[index >= tenth]
            before = index[index < tenth]
            if len(delivery) and len(before) and (delivery[0] - tenth).days < 6:
                out.append(before[-1])
    return pd.DatetimeIndex(out)


def futures_pnl_per_contract(market: pd.DataFrame, columns: dict) -> pd.DataFrame:
    """Daily EUR P&L of one long contract, with roll days set to missing."""
    pnl = market[list(columns.values())].diff() * CONTRACT_SIZE / 100
    pnl.columns = list(columns)
    pnl.loc[roll_days(market.index)] = np.nan
    return pnl


def weekly_sum(frame):
    """Weekly totals. A week with a missing day (futures roll) is dropped."""
    return frame.resample("W-FRI").apply(lambda x: x.sum(skipna=False) if len(x) else np.nan).dropna()


def variance_reduction(unhedged: pd.Series, hedged: pd.Series) -> float:
    return float(1 - hedged.var() / unhedged.var())


def scenario_grid(
    table: CashflowTable, date, curve, spread, holdings, contracts: dict, main_notional: float,
    rate_moves=(-100, -50, 0, 50, 100), spread_moves=(-25, 0, 50, 100, 200),
) -> tuple[pd.DataFrame, pd.DataFrame]:  # fmt: skip
    """Full-revaluation P&L in EUR for parallel rate and spread moves, before and after hedging.

    Futures and the CDS index are linear, and the index is assumed to move one for one with
    the cash spreads. The realised beta reported elsewhere shows how optimistic that is.
    """
    base = table.price_from_curve(date, curve, spread)
    units = holdings / base
    raw, hedged = {}, {}
    for r in rate_moves:
        for s in spread_moves:
            price = table.price_from_curve(date, curve, spread + (r + s) * BP)
            pnl = float(units @ (price - base))
            futures = sum(n * futures_dv01(k) for k, n in contracts.items()) * r
            raw[(r, s)] = pnl
            hedged[(r, s)] = pnl + futures + main_notional / 1e7 * MAIN_CS01_PER_10M * s
    return pd.Series(raw).unstack(), pd.Series(hedged).unstack()
