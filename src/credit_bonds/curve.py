"""Discount curve with log-linear interpolation of discount factors."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class DiscountCurve:
    """Nodes in years (ACT/365) and their log discount factors, starting at t=0."""

    times: np.ndarray
    log_df: np.ndarray

    @classmethod
    def from_frame(cls, frame: pd.DataFrame) -> DiscountCurve:
        times = (frame["Date"] - frame["Date"].iloc[0]).dt.days.to_numpy() / 365.0
        discounts = frame["Discount"].to_numpy(float)
        if times[0] != 0 or discounts[0] != 1:
            raise ValueError("The first node must be the valuation date with a discount factor of 1")
        curve = cls(times, np.log(discounts))
        curve.check_units(frame["Zero Rate"].to_numpy(float))
        return curve

    def check_units(self, quoted_zero_pct: np.ndarray, tolerance: float = 5e-5) -> None:
        """Quoted zero rates must reproduce the discount factors when read as percentages.

        A curve in the wrong units raises no error downstream: every spread absorbs the
        difference. That is why it is checked here.
        """
        implied = -self.log_df[1:] / self.times[1:]
        if np.nanmax(np.abs(implied - quoted_zero_pct[1:] / 100)) > tolerance:
            raise ValueError("Zero rates do not match the discount factors: check the units")

    def discount(self, t, shift=0.0) -> np.ndarray:
        """Discount factor at `t` years, with a parallel shift of the continuous zero rate."""
        t = np.asarray(t, float)
        last_forward = (self.log_df[-1] - self.log_df[-2]) / (self.times[-1] - self.times[-2])
        log_df = np.interp(t, self.times, self.log_df)
        log_df = np.where(t > self.times[-1], self.log_df[-1] + last_forward * (t - self.times[-1]), log_df)
        return np.exp(log_df - np.asarray(shift) * t)

    def zero(self, t) -> np.ndarray:
        t = np.asarray(t, float)
        return -np.log(self.discount(t)) / t

    def bumped(self, tenor: float, tenors: list[float], size: float = 1e-4) -> DiscountCurve:
        """Triangular key-rate bump of the zero rate around one of `tenors`."""
        grid = np.unique(np.concatenate([self.times, tenors, np.arange(0.25, self.times[-1], 0.25)]))
        weights = np.interp(grid, tenors, [1.0 if x == tenor else 0.0 for x in tenors])
        return DiscountCurve(grid, np.log(self.discount(grid)) - weights * size * grid)


def bootstrap_from_par(frame: pd.DataFrame) -> pd.Series:
    """Zero rates (continuous, %) implied by the quoted OIS par rates.

    Fixed leg: annual, ACT/360. Used only to audit the zero curve supplied with the data.
    Nodes up to one year are single-payment swaps; later nodes solve for the last discount
    factor with log-linear interpolation in between.
    """
    start = frame["Date"].iloc[0]
    nodes_t, nodes_log = [0.0], [0.0]
    zeros = {}
    for date, par in zip(frame["Date"].iloc[1:], frame["Market Rate"].iloc[1:] / 100, strict=True):
        payments = [date]
        while (previous := date - pd.DateOffset(years=len(payments))) > start + pd.Timedelta(days=20):
            payments.append(previous)
        payments = payments[::-1]
        ends = np.array([(p - start).days for p in payments], float)
        accruals = np.diff(np.r_[0.0, ends]) / 360
        t = ends / 365

        def gap(log_df, t=t, accruals=accruals, par=par):
            df = np.exp(np.interp(t, nodes_t + [t[-1]], nodes_log + [log_df]))
            return par * (accruals * df).sum() - (1 - df[-1])

        low, high = -5.0, 0.5
        for _ in range(80):
            mid = (low + high) / 2
            low, high = (mid, high) if gap(mid) < 0 else (low, mid)
        nodes_t.append(t[-1])
        nodes_log.append(mid)
        zeros[date] = -mid / t[-1] * 100
    return pd.Series(zeros, name="bootstrapped_zero")


def curve_from_par(frame: pd.DataFrame) -> DiscountCurve:
    """Discount curve rebuilt from the quoted par rates."""
    zeros = bootstrap_from_par(frame)
    times = (zeros.index - frame["Date"].iloc[0]).days.to_numpy() / 365.0
    return DiscountCurve(np.r_[0.0, times], np.r_[0.0, -zeros.to_numpy() / 100 * times])
