"""Loading and cleaning. Every rule that alters a number is reported, never silent."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

VALUATION_DATE = pd.Timestamp("2025-10-01")

RATINGS = [
    "AAA", "AA+", "AA", "AA-", "A+", "A", "A-", "BBB+", "BBB", "BBB-",
    "BB+", "BB", "BB-", "B+", "B", "B-", "CCC+", "CCC", "CCC-", "CC", "C", "D",
]  # fmt: skip
INVESTMENT_GRADE = set(RATINGS[:10])
SUBORDINATED = {"Subordinated", "Jr Subordinated"}
DATE_COLUMNS = [
    "Maturity", "Next Call Date", "First Coupon Date", "Penultimate Coupon Date", "Issue date",
]  # fmt: skip
BENCHMARK = "RECMTREU Index"
MAIN = "ITRX EUR CDSI GEN 5Y Corp"
XOVER = "ITRX XOVER CDSI GEN 5Y Corp"
FUTURES = {"Schatz": "DU1 Comdty", "Bobl": "OE1 Comdty", "Bund": "RX1 Comdty"}


@dataclass
class Dataset:
    universe: pd.DataFrame  # one row per bond, indexed by ISIN
    prices: pd.DataFrame  # clean mid prices, business days x ISIN
    market: pd.DataFrame  # futures, iTraxx indices and benchmark
    curve: pd.DataFrame  # Date, Market Rate, Zero Rate, Discount
    log: dict = field(default_factory=dict)


def load_universe(path: str | Path) -> pd.DataFrame:
    # "NR" is information (unrated), so only blanks and #N/A become missing values.
    raw = pd.read_csv(
        path, sep=";", encoding="utf-8-sig", keep_default_na=False, na_values=["", "#N/D", "#N/A N/A"]
    )
    for column in DATE_COLUMNS:
        raw[column] = pd.to_datetime(raw[column], dayfirst=True)
    raw = raw.set_index("ISIN")
    if raw.index.has_duplicates:
        raise ValueError("Duplicated ISINs in the universe file")
    raw["Rating"] = raw["Rating"].fillna("NR")
    raw["is_ig"] = raw["Rating"].isin(INVESTMENT_GRADE)
    raw["is_unrated"] = raw["Rating"].eq("NR")
    raw["is_hy"] = ~raw["is_ig"] & ~raw["is_unrated"]
    raw["rating_group"] = raw["Rating"].map(rating_group)
    raw["is_sub"] = raw["Seniority"].isin(SUBORDINATED)
    # The ticker groups the funding vehicles of one parent better than the legal issuer name.
    raw["Ticker"] = raw["Description"].str.split().str[0]
    # Cost of crossing half the bid-ask spread, as a fraction of the mid price.
    raw["half_spread"] = (raw["Ask Price"] - raw["Bid Price"]) / 2 / raw["Price"]
    return raw


def rating_group(rating: str) -> str:
    if rating == "NR":
        return "NR"
    if rating in INVESTMENT_GRADE:
        return "AAA/AA" if rating.startswith("AA") else rating.rstrip("+-")
    return "HY"


def remove_spikes(prices: pd.DataFrame, jump: float = 0.05, reversal: float = 0.8) -> tuple[pd.DataFrame, int]:
    """Blank one-day jumps larger than `jump` that revert by at least `reversal` on the next quote."""
    clean = prices.copy()
    removed = 0
    log_prices = np.log(prices)
    suspects = log_prices.diff().abs().max()
    for isin in suspects[suspects > jump].index:
        series = log_prices[isin].dropna()
        move_in, move_out = series.diff(), series.shift(-1) - series
        spike = (move_in.abs() > jump) & (move_out * np.sign(move_in) < -reversal * move_in.abs())
        clean.loc[series.index[spike], isin] = np.nan
        removed += int(spike.sum())
    return clean, removed


def load_prices(path: str | Path, min_coverage: float = 0.5) -> tuple[pd.DataFrame, dict]:
    raw = pd.read_csv(path, sep=";", index_col=0, encoding="utf-8-sig", na_values=["#N/D"], low_memory=False)
    raw.index = raw.index.str.split().str[0]
    prices = raw.T.astype(float)
    prices.index = pd.to_datetime(prices.index, dayfirst=True)
    counts = prices.notna().sum(axis=1)
    # Weekends and market holidays: only a handful of stray quotes.
    business = prices[counts > min_coverage * counts.max()]
    clean, spikes = remove_spikes(business)
    first = clean.apply(pd.Series.first_valid_index)
    filled = clean.ffill()
    log = {
        "calendar_days": len(prices),
        "business_days": len(business),
        "spikes_removed": spikes,
        "gaps_forward_filled": int(clean.isna().sum().sum() - filled.isna().sum().sum()),
        "bonds_priced_first_day": int((first == clean.index[0]).sum()),
    }
    return filled, log


def load_market(path: str | Path) -> pd.DataFrame:
    market = pd.read_csv(path, sep=";", index_col=0, encoding="utf-8-sig", na_values=["#N/D"])
    market.index = pd.to_datetime(market.index, dayfirst=True)
    return market


def load_curve(path: str | Path) -> pd.DataFrame:
    curve = pd.read_csv(path, sep=";", encoding="utf-8-sig")
    curve["Date"] = pd.to_datetime(curve["Date"], dayfirst=True)
    return curve


def load_dataset(folder: str | Path) -> Dataset:
    folder = Path(folder)
    universe = load_universe(folder / "universo.csv")
    prices, log = load_prices(folder / "precios_historicos_universo.csv")
    market = load_market(folder / "precios_historicos_varios.csv").reindex(prices.index).ffill()
    curve = load_curve(folder / "curvaESTR.csv")
    return Dataset(universe, prices[universe.index], market, curve, log)
