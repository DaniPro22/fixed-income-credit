"""Synthetic files with the same format as the originals, so the project runs without them.

Nothing here is calibrated to a real issuer: names, coupons, spreads and paths are random.
Results on this sample only show that the code works.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .bonds import CashflowTable, first_call_redemption, last_redemption
from .curve import curve_from_par
from .data import BENCHMARK, FUTURES, MAIN, VALUATION_DATE, XOVER
from .hedging import roll_days

SECTORS = ["Financial", "Industrial", "Utilities", "Communications", "Technology", "Consumer, Cyclical"]
RATING_SPREAD = {"AA": 35, "A": 55, "A-": 62, "BBB+": 75, "BBB": 88, "BBB-": 110, "BB+": 170, "NR": 95}
NODES = [9, 33, 63, 124, 184, 243, 306, 369, 733, 1098, 1463, 1828, 2193, 2560, 2924, 3289, 3654, 5480, 7305, 10960]  # fmt: skip


def _par_curve() -> pd.DataFrame:
    dates = [VALUATION_DATE + pd.Timedelta(days=d) for d in NODES]
    years = np.array(NODES) / 365
    par = 1.9 + 0.9 * (1 - np.exp(-years / 9))
    frame = pd.DataFrame({"Date": [VALUATION_DATE, *dates], "Market Rate": np.r_[np.nan, par]})
    curve = curve_from_par(frame.assign(Discount=np.nan))
    t = np.r_[0, years]
    frame["Discount"] = curve.discount(t)
    frame["Zero Rate"] = np.r_[np.nan, curve.zero(years) * 100]
    return frame


def _universe(n: int, rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    ratings = list(RATING_SPREAD)
    for i in range(n):
        ticker = f"SYN{rng.integers(0, n // 3):03d}"
        issue = pd.Timestamp("2018-01-01") + pd.Timedelta(days=int(rng.integers(0, 2000)))
        maturity = VALUATION_DATE + pd.Timedelta(days=int(370 + rng.gamma(2.0, 800)))
        maturity = maturity.replace(day=min(maturity.day, 28))
        years = maturity.year - issue.year
        first = maturity - pd.DateOffset(years=years - 1)
        issue = first - pd.DateOffset(years=1)
        floating = rng.random() < 0.15
        coupon = round(float(rng.uniform(0.25, 5.0)) * 8) / 8
        callable_ = floating or rng.random() < 0.6
        call = maturity - pd.DateOffset(years=1) if floating else maturity - pd.DateOffset(months=3)
        if callable_ and call <= VALUATION_DATE + pd.Timedelta(days=30):
            callable_, floating = False, False
        rating = str(rng.choice(ratings, p=[0.06, 0.17, 0.17, 0.2, 0.15, 0.09, 0.02, 0.14]))
        seniority = "Subordinated" if floating and rng.random() < 0.3 else "Sr Unsecured"
        rows.append({
            "ISIN": f"ZZ{i:010d}", "Description": f"{ticker} {coupon} {maturity:%m/%d/%y}", "Ccy": "EUR",
            "Issuer": f"SYNTHETIC {ticker}", "Industry Sector": str(rng.choice(SECTORS)),
            "Maturity": maturity, "Coupon": coupon, "Rating": rating, "PD 1YR": 1e-3,
            "Outstanding Amount": int(rng.choice([5e8, 6e8, 7.5e8, 1e9, 1.25e9])),
            "Callable": "Y" if callable_ else "N", "Next Call Date": call if callable_ else pd.NaT,
            "Seniority": seniority, "Coupon Frequency": 1,
            "Coupon Type": "VARIABLE" if floating else "FIXED", "First Coupon Date": first,
            "Penultimate Coupon Date": maturity - pd.DateOffset(years=1), "Issue date": issue,
        })  # fmt: skip
    return pd.DataFrame(rows).set_index("ISIN")


def generate(folder: str | Path, bonds: int = 600, seed: int = 7) -> Path:
    """Write the four CSV files into `folder` and return it."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    curve = _par_curve()
    universe = _universe(bonds, rng)

    calendar = pd.date_range("2023-10-01", VALUATION_DATE)
    days = calendar[calendar.dayofweek < 5]
    n = len(days)
    # Yields: a level factor, a common spread factor and a mean-reverting residual per bond.
    level = 0.021 + np.cumsum(rng.normal(0, 4e-4, n)[::-1])[::-1]
    common = np.empty(n)
    common[-1] = 55.0
    for i in range(n - 2, -1, -1):
        common[i] = common[i + 1] + 0.02 * (62 - common[i + 1]) + rng.normal(0, 1.2)
    residual = np.empty((n, bonds))
    residual[0] = rng.normal(0, 12, bonds)
    for i in range(1, n):
        residual[i] = 0.995 * residual[i - 1] + rng.normal(0, 1.2, bonds)
    base = universe["Rating"].map(RATING_SPREAD).to_numpy(float)
    base = base + np.where(universe["Seniority"] == "Subordinated", 45, 0)
    call = CashflowTable.build(universe, first_call_redemption(universe))
    final = CashflowTable.build(universe, last_redemption(universe))
    prices = np.empty((n, bonds))
    for i, day in enumerate(days):
        y = level[i] + (base * common[i] / 55 + residual[i]) / 1e4
        # Quoted on yield to worst: the lower of both redemption scenarios.
        dirty = np.minimum(call.price_from_yield(day, y), final.price_from_yield(day, y))
        prices[i] = dirty - final.accrued(day)
    half = rng.uniform(0.05, 0.25, bonds) * (0.5 + universe["Coupon"].rank(pct=True).to_numpy())
    universe["Price"] = prices[-1].round(4)
    universe["Bid Price"] = (prices[-1] - half).round(4)
    universe["Ask Price"] = (prices[-1] + half).round(4)

    market = pd.DataFrame(index=days)
    market[MAIN] = common
    market[XOVER] = common * 4.7
    for column, start, dur in zip(FUTURES.values(), (107, 118, 129), (1.8, 4.6, 7.8), strict=True):
        returns = -dur * np.diff(level, prepend=level[0]) + rng.normal(0, 1e-4, n)
        returns[days.isin(roll_days(days))] += 0.003
        market[column] = start * np.cumprod(1 + returns)
    market[BENCHMARK] = 150 * prices.mean(axis=1) / prices.mean(axis=1)[0] * (1 + 0.025 / 252) ** np.arange(n)

    def dates(frame):
        return frame.apply(lambda c: c.dt.strftime("%d/%m/%Y") if c.dtype.kind == "M" else c)

    dates(universe.reset_index()).to_csv(folder / "universo.csv", sep=";", index=False)
    dates(curve).to_csv(folder / "curvaESTR.csv", sep=";", index=False)
    wide = pd.DataFrame(prices.round(4), index=days, columns=universe.index + " Corp")
    wide = wide.reindex(calendar).T
    wide.columns = wide.columns.strftime("%d/%m/%Y")
    wide.to_csv(folder / "precios_historicos_universo.csv", sep=";", na_rep="#N/D")
    market.index = market.index.strftime("%d/%m/%Y")
    market.to_csv(folder / "precios_historicos_varios.csv", sep=";", na_rep="#N/D")
    return folder
