import numpy as np
import pandas as pd
import pytest

from credit_bonds import mandate as md
from credit_bonds.backtest import run_backtest, total_returns
from credit_bonds.bonds import CashflowTable, YieldToWorst, last_redemption
from credit_bonds.data import VALUATION_DATE, remove_spikes
from credit_bonds.hedging import futures_hedge, roll_days
from credit_bonds.stats import ols


def test_a_bond_held_at_constant_yield_earns_that_yield(make_bond):
    """Clean price, accrual and coupon must add up across a coupon date."""
    universe = make_bond(Coupon=4.0)
    table = CashflowTable.build(universe, last_redemption(universe))
    days = pd.date_range("2024-06-03", "2025-06-03")
    y = np.array([0.035])
    clean = [table.price_from_yield(d, y)[0] - table.accrued(d)[0] for d in days]
    returns, _ = total_returns(pd.DataFrame({"TEST": clean}, index=days), table)
    assert (1 + returns["TEST"].iloc[1:]).prod() - 1 == pytest.approx(0.035, abs=1e-4)


def test_weights_drift_and_costs_are_charged_on_trades():
    days = pd.date_range("2025-01-01", periods=3)
    returns = pd.DataFrame({"A": [0, 0.10, 0.0], "B": [0, 0.0, 0.0]}, index=days)
    half = pd.Series({"A": 0.01, "B": 0.01})
    equal = pd.Series({"A": 0.5, "B": 0.5})
    run = run_backtest(returns, {days[0]: equal, days[2]: equal}, half)
    assert run.gross.iloc[1] == pytest.approx(0.05)
    assert run.turnover.iloc[0] == pytest.approx(1.0)
    drift = 0.55 / 1.05 - 0.5
    assert run.turnover.iloc[1] == pytest.approx(2 * drift)
    assert run.net.iloc[2] == pytest.approx(-2 * drift * 0.01)


def test_backtest_rejects_weights_that_do_not_add_up():
    days = pd.date_range("2025-01-01", periods=2)
    returns = pd.DataFrame({"A": [0.0, 0.0]}, index=days)
    with pytest.raises(ValueError):
        run_backtest(returns, {days[0]: pd.Series({"A": 0.9})}, pd.Series({"A": 0.0}))


def test_spike_filter_keeps_real_moves():
    days = pd.date_range("2025-01-01", periods=6)
    prices = pd.DataFrame(
        {"typo": [90, 90, 240, 91, 91, 91], "default": [90, 90, 50, 50, 49, 48]}, index=days, dtype=float
    )
    clean, removed = remove_spikes(prices)
    assert removed == 1
    assert np.isnan(clean["typo"].iloc[2])
    assert clean["default"].notna().all()


@pytest.fixture(scope="module")
def metrics(dataset):
    table, _ = YieldToWorst.build(dataset.universe).table(VALUATION_DATE, dataset.universe["Price"])
    return table.assign(objective=table["ytw"])


@pytest.mark.parametrize("rule", [md.LITERAL, md.PRUDENT])
def test_optimiser_respects_every_constraint(dataset, metrics, rule):
    weights = md.optimise(dataset.universe, metrics, rule)
    assert weights.sum() == pytest.approx(1)
    assert all(md.check(weights, dataset.universe, metrics["duration"], rule).values())


def test_optimiser_solves_a_case_with_a_known_answer():
    universe = pd.DataFrame({
        "is_sub": False, "Outstanding Amount": 1e9, "is_ig": True, "is_unrated": False, "half_spread": 0.0,
        "Seniority": "Sr Unsecured", "Issuer": list("ABC"), "Industry Sector": "X", "Ticker": list("ABC"),
    }, index=["long", "mid", "short"])  # fmt: skip
    metrics = pd.DataFrame({"objective": [0.05, 0.03, 0.02], "duration": [5.0, 3.0, 1.0]}, index=universe.index)
    rule = md.Mandate(max_issue=1.0, max_issuer=1.0, max_duration=3.0)
    weights = md.optimise(universe, metrics, rule)
    # Half long and half short yields 3.5%, better than 3% in the bond with duration 3.
    assert weights.to_dict() == pytest.approx({"long": 0.5, "short": 0.5})


def test_infeasible_mandate_returns_none(dataset, metrics):
    assert md.optimise(dataset.universe, metrics, md.LITERAL.with_(max_duration=0.01)) is None


def test_futures_hedge_leaves_less_than_half_a_contract():
    table = futures_hedge(3_000.0)
    assert (table["residual_dv01"].abs() <= table["dv01_contract"] / 2).all()


def test_roll_days_follow_the_delivery_calendar():
    index = pd.bdate_range("2024-01-01", "2024-12-31")
    expected = pd.to_datetime(["2024-03-08", "2024-06-07", "2024-09-09", "2024-12-09"])
    assert list(roll_days(index)) == list(expected)


def test_ols_recovers_known_coefficients():
    rng = np.random.default_rng(0)
    x = pd.DataFrame(rng.normal(size=(500, 2)), columns=["a", "b"])
    y = 1 + 2 * x["a"] - 3 * x["b"] + rng.normal(0, 0.1, 500)
    fit = ols(y, x)
    np.testing.assert_allclose(fit["table"]["coef"], [1, 2, -3], atol=0.02)


def test_signal_uses_only_the_previous_close(dataset):
    from credit_bonds.relative_value import build_signals

    u, prices = dataset.universe, dataset.prices.copy()
    ytw = YieldToWorst.build(u)
    trade = prices.index[100]
    before = build_signals(ytw, prices, u, [trade])[trade]["cheap"]
    prices.iloc[100:] *= 1.5
    after = build_signals(ytw, prices, u, [trade])[trade]["cheap"]
    pd.testing.assert_series_equal(before, after)


def test_unrated_label_is_not_read_as_missing(dataset):
    assert dataset.universe["is_unrated"].sum() > 0
