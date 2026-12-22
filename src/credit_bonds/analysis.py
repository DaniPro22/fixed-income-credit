"""End-to-end analysis. Each function returns plain tables; `run_all` keeps them together."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import hedging
from . import mandate as md
from . import relative_value as rv
from .backtest import compare, equal_weight_targets, month_starts, run_backtest, total_returns
from .bonds import CashflowTable, YieldToWorst
from .curve import DiscountCurve, bootstrap_from_par, curve_from_par
from .data import BENCHMARK, FUTURES, MAIN, RATINGS, VALUATION_DATE, Dataset
from .spreads import characteristics, explain_spreads
from .stats import ols, performance

NOTIONAL = 10_000_000.0


@dataclass
class Snapshot:
    """Universe valued at the analysis date on the rebuilt curve."""

    data: Dataset
    curve: DiscountCurve
    supplied_curve: DiscountCurve
    ytw: YieldToWorst
    metrics: pd.DataFrame
    flows: CashflowTable


def value_universe(data: Dataset) -> Snapshot:
    u = data.universe
    supplied = DiscountCurve.from_frame(data.curve)
    curve = curve_from_par(data.curve)
    ytw = YieldToWorst.build(u)
    metrics, flows = ytw.table(VALUATION_DATE, u["Price"])
    dirty = metrics["dirty"].to_numpy()
    metrics["spread"] = flows.solve_spread(VALUATION_DATE, curve, dirty) * 1e4
    metrics["spread_supplied_curve"] = flows.solve_spread(VALUATION_DATE, supplied, dirty) * 1e4
    metrics["model_error"] = flows.price_from_curve(VALUATION_DATE, curve) - dirty
    # Investors buy at the ask, so the optimiser sees the yield they would really lock in.
    ask = (u["Ask Price"] + metrics["accrued"]).to_numpy()
    metrics["ytw_ask"] = flows.solve_yield(VALUATION_DATE, ask)
    metrics["objective"] = metrics["ytw_ask"]
    metrics["cheap"] = rv.cheapness(u, metrics)
    return Snapshot(data, curve, supplied, ytw, metrics, flows)


# ---- 1. data and curve ---------------------------------------------------------------
def describe_universe(s: Snapshot) -> dict:
    u, m = s.data.universe, s.metrics
    fixed_call = u["Callable"].eq("Y") & u["Coupon Type"].eq("FIXED")
    gap = (u["Maturity"] - u["Next Call Date"]).dt.days / 365
    floating = u["Coupon Type"].eq("VARIABLE")
    notch = u["Rating"].map({r: i for i, r in enumerate(RATINGS)})
    return {
        "bonds": len(u), "issuers": u["Issuer"].nunique(), "tickers": u["Ticker"].nunique(),
        "financial_share": u["Industry Sector"].eq("Financial").mean(),
        "callable_share": u["Callable"].eq("Y").mean(),
        "fixed_callable": int(fixed_call.sum()),
        "fixed_callable_within_6m_of_maturity": float((gap[fixed_call] <= 0.5).mean()),
        "fixed_to_floating": int(floating.sum()),
        "fixed_to_floating_below_par": int((floating & (u["Price"] < 100)).sum()),
        "unrated": int(u["is_unrated"].sum()), "high_yield": int(u["is_hy"].sum()),
        "pd_vs_rating_rank_corr": notch.corr(u["PD 1YR"], method="spearman"),
        "mean_ytw": m["ytw"].mean(), "mean_duration": m["duration"].mean(),
        **s.data.log,
    }  # fmt: skip


def curve_audit(s: Snapshot) -> pd.DataFrame:
    frame = s.data.curve.set_index("Date")
    rebuilt = bootstrap_from_par(s.data.curve)
    out = pd.DataFrame({"supplied": frame["Zero Rate"], "rebuilt": rebuilt}).dropna()
    out["gap_bp"] = (out["supplied"] - out["rebuilt"]) * 100
    out.insert(0, "years", (out.index - VALUATION_DATE).days / 365)
    return out


# ---- 2-4. valuation, spreads and sensitivities ----------------------------------------
def pricing_summary(s: Snapshot) -> dict:
    m = s.metrics
    return {
        "share_model_above_market": float((m["model_error"] > 0).mean()),
        "mean_error": m["model_error"].mean(), "median_error": m["model_error"].median(),
        "mean_spread": m["spread"].mean(), "median_spread": m["spread"].median(),
        "min_spread": m["spread"].min(), "max_spread": m["spread"].max(),
        "spread_change_if_supplied_curve": (m["spread_supplied_curve"] - m["spread"])
        .groupby(pd.cut(m["years"], [0, 3, 9, 50]), observed=True).mean().rename(str).to_dict(),
    }  # fmt: skip


def liquidity_check(s: Snapshot) -> pd.DataFrame:
    """Spread by bid-ask quintile, raw and after controlling for everything else."""
    u, m = s.data.universe, s.metrics
    residual = ols(m["spread"], characteristics(u, m["duration"], with_quotes=False))["residual"]
    quintile = pd.qcut(u["half_spread"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(int)
    return pd.DataFrame(
        {
            "bid_ask_pct": (2 * u["half_spread"] * 100).groupby(quintile).mean(),
            "duration": m["duration"].groupby(quintile).mean(),
            "spread": m["spread"].groupby(quintile).mean(),
            "spread_controlled": residual.groupby(quintile).mean(),
        }
    )


def approximation_errors(s: Snapshot, shocks=(-200, -100, -50, 50, 100, 200)) -> pd.DataFrame:
    """Mean absolute error, in price points, of duration and duration plus convexity."""
    m = s.metrics
    p, d, c, y = (m[k].to_numpy() for k in ("dirty", "duration", "convexity", "ytw"))
    rows = {}
    for bp in shocks:
        dy = bp / 1e4
        exact = s.flows.price_from_yield(VALUATION_DATE, y + dy) - p
        first = -d * p * dy
        second = first + 0.5 * c * p * dy**2
        rows[bp] = {
            "mean_move": exact.mean(), "error_duration": np.abs(first - exact).mean(),
            "error_with_convexity": np.abs(second - exact).mean(),
        }  # fmt: skip
    return pd.DataFrame(rows).T


# ---- 5. equal-weight portfolio --------------------------------------------------------
def equal_weight(s: Snapshot) -> dict:
    d = s.data
    returns, _ = total_returns(d.prices, s.ytw.final)
    starts = month_starts(d.prices.index)
    result = run_backtest(returns, equal_weight_targets(d.prices, starts), d.universe["half_spread"])
    price_only = run_backtest(d.prices.pct_change(fill_method=None), result.weights, d.universe["half_spread"] * 0)
    bench = d.market[BENCHMARK].pct_change()
    series = pd.DataFrame(
        {"net": result.net, "gross": result.gross, "price_only": price_only.gross, "benchmark": bench}
    ).iloc[1:]

    profile = {}
    for date in starts:
        m, _ = s.ytw.table(date, d.prices.loc[date])
        live = m["clean"].notna()
        left = (d.universe["Maturity"] - date).dt.days[live] / 365
        profile[date] = {
            "bonds": int(live.sum()), "duration": m["duration"][live].mean(),
            "ytw": m["ytw"][live].mean(), "shortest_maturity": left.min(),
        }  # fmt: skip

    # What drives the weekly return: the Bobl future and the change in iTraxx Main.
    drivers = pd.DataFrame(
        {
            "Bobl return (%)": d.market[FUTURES["Bobl"]].pct_change() * 100,
            "change in Main (bp)": d.market[MAIN].diff(),
        }
    )
    drivers.loc[hedging.roll_days(drivers.index)] = np.nan
    weekly = hedging.weekly_sum(pd.concat([series["gross"] * 100, drivers], axis=1).iloc[1:])
    fit = ols(weekly["gross"], weekly[list(drivers)])
    return {
        "returns": returns, "series": series, "profile": pd.DataFrame(profile).T,
        "performance": pd.DataFrame({k: performance(series[k]) for k in series}).T,
        "tracking": compare(series["net"], series["benchmark"]),
        "drivers": fit["table"], "drivers_r2": fit["r2"],
        "monthly_turnover": result.turnover.iloc[1:].mean(), "total_cost": result.cost.sum(),
    }  # fmt: skip


# ---- 6. mandate -----------------------------------------------------------------------
def portfolio_profile(s: Snapshot, w: pd.Series) -> dict:
    u, m = s.data.universe.loc[w.index], s.metrics.loc[w.index]
    sector = w.groupby(u["Industry Sector"]).sum()
    return {
        "bonds": len(w), "ytw": w @ m["ytw"], "ytw_ask": w @ m["ytw_ask"], "duration": w @ m["duration"],
        "spread_bp": w @ m["spread"], "cheapness_bp": w @ m["cheap"],
        "hy_or_unrated": w[~u["is_ig"]].sum(), "bbb_or_lower": w[~u["rating_group"].isin(["AAA/AA", "A"])].sum(),
        "largest_ticker": w.groupby(u["Ticker"]).sum().max(), "top_sector": sector.idxmax(),
        "top_sector_weight": sector.max(), "half_spread_bp": w @ u["half_spread"] * 1e4,
    }  # fmt: skip


def mandate_portfolios(s: Snapshot) -> dict:
    u, m = s.data.universe, s.metrics
    rich = m.assign(objective=m["cheap"])
    weights = {
        "Literal mandate": md.optimise(u, m, md.LITERAL),
        "With guardrails": md.optimise(u, m, md.PRUDENT),
        "Relative value": md.optimise(u, rich, md.RELATIVE_VALUE),
    }
    table = pd.DataFrame({k: portfolio_profile(s, w) for k, w in weights.items()}).T
    rules = {"Literal mandate": md.LITERAL,
             "With guardrails": md.PRUDENT, "Relative value": md.RELATIVE_VALUE}  # fmt: skip
    checks = {k: md.check(w, u, m["duration"], rules[k]) for k, w in weights.items()}
    return {"weights": weights, "table": table, "checks": pd.DataFrame(checks).T}


def duration_frontier(s: Snapshot, limits=(1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 7)) -> pd.DataFrame:
    u, m = s.data.universe, s.metrics
    rows = {}
    for cap in limits:
        for name, rule in (("Literal mandate", md.LITERAL), ("With guardrails", md.PRUDENT)):
            w = md.optimise(u, m, rule.with_(max_duration=cap))
            rows.setdefault(cap, {})[name] = np.nan if w is None else w @ m.loc[w.index, "ytw_ask"]
    return pd.DataFrame(rows).T


def mandate_walk_forward(s: Snapshot, returns: pd.DataFrame, first: int = 1, step: int = 3) -> dict:
    """Quarterly re-optimisation with the prices of the previous close.

    Ratings, sizes and bid-ask spreads are those of October 2025 and the universe only holds
    bonds that were still alive then. Read it as a check of the mechanics and of turnover, not
    as an estimate of future returns.
    """
    d = s.data
    u = d.universe
    starts = month_starts(d.prices.index)[first::step]
    targets = {k: {} for k in ("Literal mandate", "With guardrails", "Relative value", "Short eligible pool")}
    for date in starts:
        previous = d.prices.index[d.prices.index < date][-1]
        m, _ = s.ytw.table(previous, d.prices.loc[previous])
        m = m.dropna(subset=["ytw"])
        m["cheap"] = rv.cheapness(u, m)
        m["objective"] = m["ytw"]
        chosen = {
            "Literal mandate": md.optimise(u, m, md.LITERAL),
            "With guardrails": md.optimise(u, m, md.PRUDENT),
            "Relative value": md.optimise(u, m.assign(objective=m["cheap"]), md.RELATIVE_VALUE),
        }
        if any(w is None for w in chosen.values()):
            continue  # not enough short bonds on that date: start later, for all of them
        for name, w in chosen.items():
            targets[name][date] = w
        pool = m.loc[md.eligible(u, m, md.LITERAL)]
        # Naive reference with the same duration limit: every eligible bond up to the duration
        # cut-off that brings the equal-weight average to three years.
        ordered = pool["duration"].sort_values()
        inside = ordered[ordered.expanding().mean() <= md.LITERAL.max_duration].index
        targets["Short eligible pool"][date] = pd.Series(1 / len(inside), index=inside)
    if not targets["Literal mandate"]:
        raise ValueError("The mandates are infeasible on every rebalance date")
    runs = {k: run_backtest(returns, t, u["half_spread"]) for k, t in targets.items()}
    series = pd.DataFrame({k: r.net for k, r in runs.items()}).iloc[1:]
    table = pd.DataFrame({k: performance(series[k]) for k in series}).T
    table["quarterly_turnover"] = [r.turnover.iloc[1:].mean() for r in runs.values()]
    table["cost_total"] = [r.cost.sum() for r in runs.values()]
    return {"series": series, "table": table, "start": min(targets["Literal mandate"])}


# ---- 7-8. hedges ----------------------------------------------------------------------
def hedge_portfolio(s: Snapshot, w: pd.Series, returns: pd.DataFrame, weeks: int = 52) -> dict:
    d = s.data
    flows = s.flows.take(w.index)
    spread = s.metrics.loc[w.index, "spread"].to_numpy() / 1e4
    holdings = w.to_numpy() * NOTIONAL
    risk = hedging.sensitivities(flows, VALUATION_DATE, s.curve, spread, holdings)
    table = hedging.futures_hedge(risk["dv01"])
    pair = hedging.two_futures_hedge(risk["key_rate"])
    main_notional = risk["cs01"] / hedging.MAIN_CS01_PER_10M * 1e7

    # Realised test: today's holdings over the last year, contracts resized each month with
    # the duration the portfolio had then.
    index = d.prices.index[d.prices.index > VALUATION_DATE - pd.Timedelta(weeks=weeks)]
    contract = hedging.futures_pnl_per_contract(d.market, FUTURES).loc[index]
    pnl = returns.loc[index, w.index] @ w * NOTIONAL
    dv01 = pd.Series(np.nan, index)
    centre = pair["centre_years"]
    for date in [index[0], *month_starts(index)]:
        m, _ = s.ytw.table(date, d.prices.loc[date])
        dv01[date] = (w @ m.loc[w.index, "duration"]) * NOTIONAL * hedging.BP
    dv01 = dv01.ffill().shift(1).bfill()  # size decided at the previous close
    legs = pd.DataFrame({"Unhedged": pnl})
    for name in FUTURES:
        legs[name] = pnl - dv01 / hedging.futures_dv01(name) * contract[name]
    share = float(np.clip((centre - 2) / 3, 0, 1))
    legs["Schatz + Bobl"] = (
        pnl
        - dv01 * (1 - share) / hedging.futures_dv01("Schatz") * contract["Schatz"]
        - dv01 * share / hedging.futures_dv01("Bobl") * contract["Bobl"]
    )
    legs["Main (bp)"] = d.market[MAIN].diff().loc[index]
    weekly = hedging.weekly_sum(legs)
    main = weekly.pop("Main (bp)")
    effectiveness = pd.DataFrame(
        {
            "weekly_vol_eur": weekly.std(),
            "variance_reduction": [hedging.variance_reduction(weekly["Unhedged"], weekly[k]) for k in weekly],
        }
    )
    credit = ols(weekly["Schatz + Bobl"], main.to_frame("Main (bp)"))
    beta = -credit["table"].loc["Main (bp)", "coef"]
    combos = {
        "rates only": weekly["Schatz + Bobl"],
        "rates + Main at CS01": weekly["Schatz + Bobl"] + risk["cs01"] * main,
        "rates + Main at realised beta": weekly["Schatz + Bobl"] + beta * main,
        "rates + Main 10m": weekly["Schatz + Bobl"] + hedging.MAIN_CS01_PER_10M * main,
    }
    credit_test = pd.DataFrame(
        {
            "weekly_vol_eur": {k: v.std() for k, v in combos.items()},
            "variance_reduction_vs_unhedged": {
                k: hedging.variance_reduction(weekly["Unhedged"], v) for k, v in combos.items()
            },
        }
    )
    raw, hedged = hedging.scenario_grid(
        flows, VALUATION_DATE, s.curve, spread, holdings,
        {k: pair[k] for k in ("Schatz", "Bobl")}, main_notional,
    )  # fmt: skip
    level = d.market[MAIN].iloc[-1]
    return {
        "risk": risk, "futures": table, "pair": pair, "main_notional": main_notional,
        "futures_reading": hedging.implied_futures_duration(
            {k: d.market[c].iloc[-1] for k, c in FUTURES.items()}
        ),
        "effectiveness": effectiveness, "weeks": len(weekly), "credit_test": credit_test,
        "realised_cs01": beta, "realised_cs01_t": -credit["table"].loc["Main (bp)", "t"],
        "main_spread": level, "protection_cost_eur": main_notional * level / 1e4,
        "spread_income_eur": float(holdings @ spread),
        "scenarios": raw, "scenarios_hedged": hedged,
    }  # fmt: skip


# ---- 9. relative value ----------------------------------------------------------------
def relative_value_study(s: Snapshot, returns: pd.DataFrame) -> dict:
    d, u = s.data, s.data.universe
    starts = month_starts(d.prices.index)
    signals = rv.build_signals(s.ytw, d.prices, u, starts)
    forward = rv.period_returns(returns, starts)
    ic = rv.information_coefficients(signals, forward, u)
    main = d.market[MAIN].diff()

    def monthly(series):
        labels = pd.cut(series.index, starts.append(pd.DatetimeIndex([series.index[-1] + pd.Timedelta(days=1)])),
                        labels=starts)  # fmt: skip
        out = series.groupby(labels, observed=True).sum()
        return out[out.index < starts[-1]]

    def spread_test(universe, signals, exclude=None):
        cheap, everyone = {}, {}
        for date, frame in signals.items():
            if exclude is not None:
                frame = frame[~frame.index.isin(exclude)]
            q = rv.quintiles(frame, universe)
            cheap[date] = rv.neutral_weights(q.index[q == 5], frame, universe)
            everyone[date] = rv.neutral_weights(frame.index, frame, universe)
        a = run_backtest(returns, cheap, u["half_spread"])
        b = run_backtest(returns, everyone, u["half_spread"])
        gross = monthly((a.gross - b.gross).iloc[1:]) * 1e4
        net = monthly((a.net - b.net).iloc[1:]) * 1e4
        change = monthly(main.reindex(a.gross.index).iloc[1:])
        half = len(net) // 2
        fit = ols(gross, change.to_frame("Main"))["table"]
        row = {
            "gross_bp": gross.mean(), "net_bp": net.mean(), "t_net": net.mean() / net.std() * len(net) ** 0.5,
            "net_first_half": net.iloc[:half].mean(), "net_second_half": net.iloc[half:].mean(),
            "beta_to_main": fit.loc["Main", "coef"], "t_beta": fit.loc["Main", "t"],
        }  # fmt: skip
        return row, a, b, pd.DataFrame({"gross": gross, "net": net, "main_change": change})

    base, cheap, everyone, months = spread_test(u, signals)

    active = pd.DataFrame(
        {
            date: (cheap.weights[date].sub(everyone.weights[date], fill_value=0) * forward.loc[date]).dropna()
            for date in forward.index
            if date in signals
        }
    ).sum(axis=1)
    by_ticker = active.groupby(u["Ticker"]).sum().sort_values(ascending=False) * 1e4
    top = u.index[u["Ticker"].isin(by_ticker.index[:10])]
    no_rating = u.assign(rating_group="A")
    robustness = {
        "Base case": base,
        "Without the ten best tickers": spread_test(u, signals, top)[0],
        "Investment grade only": spread_test(u, signals, u.index[~u["is_ig"]])[0],
        "Fixed senior only": spread_test(u, signals, u.index[u["is_sub"] | u["Coupon Type"].ne("FIXED")])[0],
        "Signal without ratings": spread_test(no_rating, rv.build_signals(s.ytw, d.prices, no_rating, starts))[0],
    }

    groups = {}
    for k in range(1, 6):
        targets = {}
        for date, frame in signals.items():
            q = rv.quintiles(frame, u)
            targets[date] = rv.neutral_weights(q.index[q == k], frame, u)
        run = run_backtest(returns, targets, u["half_spread"])
        groups[k] = {
            "gross": performance(run.gross.iloc[1:])["annual_return"],
            "net": performance(run.net.iloc[1:])["annual_return"],
            "turnover": run.turnover.iloc[1:].mean(),
        }
    dates = list(signals)
    persistence = np.mean(
        [
            signals[a]["cheap"].corr(signals[b]["cheap"], method="spearman")
            for a, b in zip(dates, dates[1:], strict=False)
        ]
    )
    # Extra annual loss rate among the cheap bonds that would cancel the net excess, for a
    # bond that leaves the universe after falling `drop` in price.
    second = base["net_second_half"] * 12 / 1e4
    return {
        "ic": ic, "ic_mean": ic["ic"].mean(), "ic_t": ic["ic"].mean() / ic["ic"].std() * len(ic) ** 0.5,
        "slope_mean": ic["slope"].mean(), "robustness": pd.DataFrame(robustness).T,
        "quintiles": pd.DataFrame(groups).T, "months": months, "persistence": persistence,
        "dispersion": pd.Series({k: v["cheap"].std() for k, v in signals.items()}),
        "by_ticker": by_ticker,
        "breakeven_exit_rate": {drop: base["net_bp"] * 12 / 1e4 / drop for drop in (0.1, 0.2, 0.4)},
        "breakeven_exit_rate_second_half": {drop: second / drop for drop in (0.1, 0.2, 0.4)},
        "worst_months": months.nlargest(3, "main_change"),
    }  # fmt: skip


def run_all(data: Dataset) -> dict:
    s = value_universe(data)
    ew = equal_weight(s)
    portfolios = mandate_portfolios(s)
    return {
        "snapshot": s,
        "universe": describe_universe(s),
        "curve": curve_audit(s),
        "pricing": pricing_summary(s),
        "spreads": explain_spreads(data.universe, s.metrics["duration"], s.metrics["spread"]),
        "liquidity": liquidity_check(s),
        "approximation": approximation_errors(s),
        "equal_weight": ew,
        "mandate": portfolios,
        "frontier": duration_frontier(s),
        "walk_forward": mandate_walk_forward(s, ew["returns"]),
        "hedge": hedge_portfolio(s, portfolios["weights"]["With guardrails"], ew["returns"]),
        "relative_value": relative_value_study(s, ew["returns"]),
    }
