"""Cash flows, prices, yields, spreads and sensitivities, vectorised over the universe.

Conventions
-----------
* Coupons and accrued interest: ACT/ACT ICMA (a full period always pays coupon / frequency).
* Discounting time: ACT/365 from the valuation date. No settlement lag, no holiday adjustment.
* Yields: annual compounding. Z-spreads: parallel shift of the continuous zero rate.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .curve import DiscountCurve


def coupon_schedule(anchor, start, end, months: int) -> list[pd.Timestamp]:
    """Coupon dates in (start, end], stepping `months` at a time from `anchor`."""
    anchor = pd.Timestamp(anchor)
    dates, k = [], 0
    while (d := anchor + pd.DateOffset(months=months * k)) <= end:
        if d > start:
            dates.append(d)
        k += 1
    k = -1
    while (d := anchor + pd.DateOffset(months=months * k)) > start:
        if d <= end:
            dates.append(d)
        k -= 1
    return sorted(dates)


@dataclass
class CashflowTable:
    """Padded matrices (bond x cash flow). Dates are integer days; padding pays zero."""

    isins: pd.Index
    start: np.ndarray  # accrual start of each period
    period: np.ndarray  # days in the regular coupon period, for ICMA accrual
    pay: np.ndarray  # payment date
    coupon: np.ndarray  # coupon paid at `pay`
    rate: np.ndarray  # full regular coupon of the period (coupon / frequency)
    principal: np.ndarray
    redemption: pd.Series

    @classmethod
    def build(cls, universe: pd.DataFrame, redemption: pd.Series) -> CashflowTable:
        """`redemption` is the date on which each bond is assumed to pay back 100.

        The principal is always paid on that date. If it falls between two coupon dates, the
        broken period pays its accrued interest.
        """
        rows = []
        for isin, bond in universe.iterrows():
            end = redemption[isin]
            months = 12 // int(bond["Coupon Frequency"])
            # Fixed-to-floating bonds change calendar after the reset, so they anchor on the
            # first coupon; plain fixed bonds anchor on maturity.
            fixed = bond["Coupon Type"] == "FIXED" and pd.notna(bond["Maturity"])
            anchor = bond["Maturity"] if fixed else bond["First Coupon Date"]
            regular = bond["Coupon"] / int(bond["Coupon Frequency"])
            issue = bond["Issue date"]
            dates = coupon_schedule(anchor, issue, end, months)
            if not dates or dates[-1] != end:
                dates.append(end)
            begins = [issue, *dates[:-1]]
            flows = []
            for begin, date in zip(begins, dates, strict=True):
                # Length of the notional full period this accrual belongs to.
                full = _full_period(anchor, begin, date, months)
                days = (date - begin).days
                flows.append((_day(begin), full, _day(date), regular * days / full, regular, 0.0))
            last = flows[-1]
            flows[-1] = (*last[:5], 100.0)
            rows.append(flows)
        width = max(map(len, rows))
        cube = np.zeros((len(rows), width, 6))
        cube[:, :, 1] = 1.0
        for i, flows in enumerate(rows):
            cube[i, : len(flows)] = flows
            cube[i, len(flows) :, 2] = flows[-1][2]
            cube[i, len(flows) :, 0] = flows[-1][2]
        s, f, p, c, r, n = np.moveaxis(cube, 2, 0)
        return cls(universe.index, s, f, p, c, r, n, redemption.reindex(universe.index))

    def take(self, isins) -> CashflowTable:
        k = self.isins.get_indexer(isins)
        if (k < 0).any():
            raise KeyError("Unknown ISIN")
        fields = (self.start, self.period, self.pay, self.coupon, self.rate, self.principal)
        return CashflowTable(self.isins[k], *(x[k] for x in fields), self.redemption.iloc[k])

    # ---- views at a date -------------------------------------------------------------
    def future(self, date) -> tuple[np.ndarray, np.ndarray]:
        """Times in years and amounts still to be paid strictly after `date`."""
        t = (self.pay - _day(date)) / 365.0
        amount = np.where(t > 0, self.coupon + self.principal, 0.0)
        return np.maximum(t, 0.0), amount

    def accrued(self, date) -> np.ndarray:
        d = _day(date)
        live = (self.start <= d) & (d < self.pay)
        return np.where(live, self.rate * (d - self.start) / self.period, 0.0).sum(axis=1)

    def paid_between(self, previous, date) -> np.ndarray:
        """Coupons paid in (previous, date]."""
        window = (self.pay > _day(previous)) & (self.pay <= _day(date))
        return np.where(window, self.coupon, 0.0).sum(axis=1)

    # ---- pricing ---------------------------------------------------------------------
    def price_from_curve(self, date, curve: DiscountCurve, spread=0.0) -> np.ndarray:
        """Dirty price discounting on the curve plus a spread (scalar or one per bond)."""
        t, cf = self.future(date)
        spread = np.broadcast_to(np.asarray(spread, float), (len(self.isins),))[:, None]
        return (cf * curve.discount(t, spread)).sum(axis=1)

    def price_from_yield(self, date, y) -> np.ndarray:
        t, cf = self.future(date)
        return (cf * (1 + np.asarray(y, float)[:, None]) ** -t).sum(axis=1)

    def solve_yield(self, date, dirty) -> np.ndarray:
        def value(y):
            return self.price_from_yield(date, y)

        return _bisect(value, np.asarray(dirty, float), -0.5, 3.0)

    def solve_spread(self, date, curve: DiscountCurve, dirty) -> np.ndarray:
        def value(s):
            return self.price_from_curve(date, curve, s)

        return _bisect(value, np.asarray(dirty, float), -0.5, 3.0)

    def duration_convexity(self, date, y) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Macaulay duration, modified duration and convexity at yield `y`."""
        y = np.asarray(y, float)
        t, cf = self.future(date)
        pv = cf * (1 + y[:, None]) ** -t
        price = pv.sum(axis=1)
        macaulay = (t * pv).sum(axis=1) / price
        convexity = (t * (t + 1) * pv).sum(axis=1) / price / (1 + y) ** 2
        return macaulay, macaulay / (1 + y), convexity


def _day(date) -> int:
    return pd.Timestamp(date).toordinal()


def _full_period(anchor, begin, end, months: int) -> int:
    """Days of the regular coupon period that contains (begin, end]."""
    k = round((end.year - anchor.year) * 12 + end.month - anchor.month) // months + 1
    upper = anchor + pd.DateOffset(months=months * k)
    while anchor + pd.DateOffset(months=months * (k - 1)) >= end:
        k -= 1
        upper = anchor + pd.DateOffset(months=months * k)
    return (upper - (anchor + pd.DateOffset(months=months * (k - 1)))).days


def _bisect(value, target, low, high, steps: int = 60) -> np.ndarray:
    """Vectorised bisection for functions that decrease in their argument.

    Bonds without a finite target, or without a root in the bracket, come back as NaN.
    """
    lo, hi = np.full(target.shape, low), np.full(target.shape, high)
    bracketed = (value(lo) >= target) & (value(hi) <= target)
    for _ in range(steps):
        mid = (lo + hi) / 2
        too_high = value(mid) > target
        lo, hi = np.where(too_high, mid, lo), np.where(too_high, hi, mid)
    return np.where(bracketed, (lo + hi) / 2, np.nan)


# ---- redemption conventions ----------------------------------------------------------
def first_call_redemption(universe: pd.DataFrame) -> pd.Series:
    """Every callable bond, and every perpetual, is redeemed on its next call date."""
    return universe["Next Call Date"].fillna(universe["Maturity"])


def last_redemption(universe: pd.DataFrame) -> pd.Series:
    """Maturity where the coupon is known until then; the call date for fixed-to-floating.

    After the reset a fixed-to-floating bond pays a coupon that the file does not describe,
    so its yield to maturity cannot be computed. Those bonds keep the call date and carry
    extension risk, which is reported separately.
    """
    known = universe["Coupon Type"].eq("FIXED") & universe["Maturity"].notna()
    return universe["Maturity"].where(known, first_call_redemption(universe))


@dataclass
class YieldToWorst:
    """Both redemption scenarios of the universe; the lower yield decides, bond by bond."""

    call: CashflowTable
    final: CashflowTable

    @classmethod
    def build(cls, universe: pd.DataFrame) -> YieldToWorst:
        return cls(
            CashflowTable.build(universe, first_call_redemption(universe)),
            CashflowTable.build(universe, last_redemption(universe)),
        )

    def table(self, date, clean: pd.Series) -> tuple[pd.DataFrame, CashflowTable]:
        """Metrics at `date` and the cash flows of the worst scenario for each bond."""
        clean = clean.reindex(self.call.isins).to_numpy(float)
        accrued = self.final.accrued(date)
        dirty = clean + accrued
        y_call = self.call.solve_yield(date, dirty)
        y_final = self.final.solve_yield(date, dirty)
        use_call = y_call < y_final - 1e-12
        worst = _choose(use_call, self.call, self.final)
        y = np.where(use_call, y_call, y_final)
        macaulay, modified, convexity = worst.duration_convexity(date, y)
        frame = pd.DataFrame(
            {
                "clean": clean, "accrued": accrued, "dirty": dirty,
                "ytc": y_call, "ytm": y_final, "ytw": y, "called": use_call,
                "macaulay": macaulay, "duration": modified, "convexity": convexity,
                "years": (worst.redemption - pd.Timestamp(date)).dt.days.to_numpy() / 365,
            },
            index=self.call.isins,
        )  # fmt: skip
        return frame, worst


def _choose(mask: np.ndarray, a: CashflowTable, b: CashflowTable) -> CashflowTable:
    width = max(a.pay.shape[1], b.pay.shape[1])

    def pad(table, name):
        x = getattr(table, name)
        extra = width - x.shape[1]
        if extra == 0:
            return x
        fill = {"period": 1.0, "start": None, "pay": None}.get(name, 0.0)
        block = np.repeat(table.pay[:, -1:], extra, axis=1) if fill is None else np.full((len(x), extra), fill)
        return np.hstack([x, block])

    names = ["start", "period", "pay", "coupon", "rate", "principal"]
    arrays = [np.where(mask[:, None], pad(a, n), pad(b, n)) for n in names]
    return CashflowTable(a.isins, *arrays, a.redemption.where(mask, b.redemption))
