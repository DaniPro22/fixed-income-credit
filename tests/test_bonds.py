import numpy as np
import pandas as pd
import pytest

from credit_bonds.bonds import CashflowTable, YieldToWorst, first_call_redemption, last_redemption
from credit_bonds.curve import DiscountCurve, curve_from_par

DATE = pd.Timestamp("2025-10-01")
FLAT = DiscountCurve(np.array([0.0, 50.0]), np.array([0.0, -0.02 * 50]))


def to_maturity(universe):
    return CashflowTable.build(universe, last_redemption(universe))


def test_par_bond_yields_its_coupon_and_has_textbook_duration(make_bond):
    # Two years without a leap day, so ACT/365 times are exactly one and two.
    table = to_maturity(make_bond(Maturity=pd.Timestamp("2027-10-01")))
    y = table.solve_yield(DATE, np.array([100.0]))
    assert y[0] == pytest.approx(0.05, abs=1e-10)
    macaulay, modified, convexity = table.duration_convexity(DATE, y)
    assert macaulay[0] == pytest.approx((1 * 5 / 1.05 + 2 * 105 / 1.05**2) / 100)
    assert modified[0] == pytest.approx(macaulay[0] / 1.05)
    assert convexity[0] == pytest.approx((2 * 5 / 1.05 + 6 * 105 / 1.05**2) / 1.05**2 / 100)


def test_price_matches_a_hand_written_sum(make_bond):
    table = to_maturity(make_bond(Coupon=3.0, Maturity=pd.Timestamp("2027-10-01")))
    days = [(pd.Timestamp(d) - DATE).days for d in ("2026-10-01", "2027-10-01")]
    expected = 3 * np.exp(-0.03 * days[0] / 365) + 103 * np.exp(-0.03 * days[1] / 365)
    assert table.price_from_curve(DATE, FLAT, 0.01)[0] == pytest.approx(expected, rel=1e-12)


def test_accrued_uses_the_real_coupon_period(make_bond):
    table = to_maturity(make_bond(Maturity=pd.Timestamp("2030-04-01"), **{"First Coupon Date": pd.Timestamp("2021-04-01"), "Issue date": pd.Timestamp("2020-04-01")}))  # fmt: skip
    assert table.accrued(DATE)[0] == pytest.approx(5 * 183 / 365)
    assert table.accrued(pd.Timestamp("2025-04-01"))[0] == 0


def test_semiannual_coupons(make_bond):
    table = to_maturity(make_bond(**{"Coupon Frequency": 2, "First Coupon Date": pd.Timestamp("2021-04-01")}))
    t, cf = table.future(DATE)
    assert (cf > 0).sum() == 10
    assert cf[0][cf[0] > 0][0] == 2.5


def test_redemption_is_paid_on_the_call_date_with_its_broken_coupon(make_bond):
    call = pd.Timestamp("2026-07-01")
    universe = make_bond(**{"Next Call Date": call})
    table = CashflowTable.build(universe, first_call_redemption(universe))
    t, cf = table.future(DATE)
    paid = cf[0] > 0
    assert paid.sum() == 1
    assert t[0][paid][0] == pytest.approx((call - DATE).days / 365)
    assert cf[0][paid][0] == pytest.approx(100 + 5 * 273 / 365)


@pytest.mark.parametrize(("price", "called"), [(95.0, False), (108.0, True)])
def test_yield_to_worst_calls_only_when_it_hurts(make_bond, price, called):
    universe = make_bond(**{"Next Call Date": pd.Timestamp("2027-10-01")})
    metrics, _ = YieldToWorst.build(universe).table(DATE, pd.Series({"TEST": price}))
    row = metrics.iloc[0]
    assert row["called"] == called
    assert row["ytw"] == pytest.approx(min(row["ytc"], row["ytm"]))
    assert row["years"] == pytest.approx(2 if called else 5, abs=0.01)


def test_spread_round_trip(dataset):
    u = dataset.universe
    curve = DiscountCurve.from_frame(dataset.curve)
    table = to_maturity(u)
    spreads = np.linspace(0.001, 0.03, len(u))
    dirty = table.price_from_curve(DATE, curve, spreads)
    np.testing.assert_allclose(table.solve_spread(DATE, curve, dirty), spreads, atol=1e-9)


def test_duration_and_convexity_match_bump_and_reprice(dataset):
    table = to_maturity(dataset.universe)
    y = np.full(len(dataset.universe), 0.03)
    _, modified, convexity = table.duration_convexity(DATE, y)
    h = 1e-4
    p, up, down = (table.price_from_yield(DATE, y + s) for s in (0, h, -h))
    np.testing.assert_allclose(modified, (down - up) / (2 * h * p), rtol=1e-5)
    np.testing.assert_allclose(convexity, (up + down - 2 * p) / (h**2 * p), rtol=1e-3)


def test_curve_reprices_the_par_swaps(dataset):
    frame = dataset.curve
    curve = curve_from_par(frame)
    end = frame["Date"].iloc[-1]
    start = frame["Date"].iloc[0]
    par = frame["Market Rate"].iloc[-1] / 100
    dates = sorted(
        end - pd.DateOffset(years=k)
        for k in range(40)
        if end - pd.DateOffset(years=k) > start + pd.Timedelta(days=20)
    )
    days = np.array([(d - start).days for d in dates], float)
    df = curve.discount(days / 365)
    assert par * (np.diff(np.r_[0, days]) / 360 * df).sum() == pytest.approx(1 - df[-1], abs=1e-9)


def test_curve_rejects_wrong_units(dataset):
    broken = dataset.curve.assign(**{"Zero Rate": dataset.curve["Zero Rate"] / 100})
    with pytest.raises(ValueError, match="units"):
        DiscountCurve.from_frame(broken)


def test_key_rate_bumps_add_up_to_a_parallel_move():
    from credit_bonds.hedging import KEY_RATES

    t = np.array([0.5, 1.5, 4.0, 8.0, 15.0, 30.0])
    total = sum(np.log(FLAT.discount(t) / FLAT.bumped(k, KEY_RATES).discount(t)) for k in KEY_RATES)
    np.testing.assert_allclose(total, 1e-4 * t, rtol=1e-9)
