"""Figures. One message per chart, one axis per panel, English labels."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
DIVERGING = LinearSegmentedColormap.from_list("loss_gain", ["#ec4647", "#efefef", "#257de0"])
COLORS = {"Literal mandate": BLUE, "With guardrails": ORANGE, "Relative value": AQUA, "Short eligible pool": MUTED}


def use_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "figure.dpi": 110, "savefig.dpi": 160, "font.size": 10.5, "text.color": INK,
        "axes.edgecolor": "#bdbdbd", "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.8, "axes.axisbelow": True, "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "legend.frameon": False, "lines.linewidth": 2,
    })  # fmt: skip


def _finish(fig, title: str):
    fig.suptitle(title, x=0.01, ha="left", fontsize=13.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    return fig


def curve_audit(results: dict):
    s, table = results["snapshot"], results["curve"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2))
    years = np.arange(0, 16)
    for curve, color, label in (
        (s.supplied_curve, ORANGE, "Supplied zero curve"),
        (s.curve, BLUE, "Rebuilt from par rates"),
    ):
        forward = -np.diff(np.log(curve.discount(years))) * 100
        a.step(years[:-1], forward, where="post", color=color, label=label)
    a.set(title="One-year forward rates", xlabel="Years ahead", ylabel="%")
    a.legend(loc="lower right")
    shown = table[(table["years"] < 31) & (table["years"] > 0.9)]
    x = np.arange(len(shown))
    b.bar(x, shown["gap_bp"], color=[ORANGE if g > 1 else BLUE for g in shown["gap_bp"]], width=0.65)
    b.set_xticks(x, [f"{y:.0f}" if abs(y - round(y)) < 0.1 else f"{y:.1f}" for y in shown["years"]])
    b.set(title="Supplied minus rebuilt zero rate", xlabel="Maturity (years)", ylabel="Basis points")
    b.grid(axis="x", visible=False)
    return _finish(fig, "The supplied curve breaks between 4 and 9 years")


def spread_drivers(results: dict):
    table = results["spreads"]["table"].drop(index="const")
    keep = [i for i in table.index if not i.startswith("duration") and i not in ("log size", "coupon")]
    t = table.loc[keep].sort_values("coef")
    liquidity = results["liquidity"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 4.8), gridspec_kw={"width_ratios": [1.15, 1]})
    y = np.arange(len(t))
    a.errorbar(t["coef"], y, xerr=1.96 * t["se"], fmt="o", color=BLUE, ecolor="#9dc8f7", elinewidth=3, ms=7)
    a.axvline(0, color=MUTED, lw=1)
    a.set_yticks(y, t.index)
    a.set(
        title="Effect on spread, other features equal", xlabel="Basis points (95% interval, clustered by issuer)"
    )
    x = liquidity.index.to_numpy()
    b.bar(x - 0.2, liquidity["spread"] - liquidity["spread"].mean(), 0.36, color=ORANGE, label="Raw")
    b.bar(x + 0.2, liquidity["spread_controlled"], 0.36, color=BLUE, label="After controls")
    b.axhline(0, color=MUTED, lw=1)
    b.set_xticks(x, ["Tightest", "2", "3", "4", "Widest"])
    b.set(
        title="Spread relative to average, by bid-ask quintile", xlabel="Bid-ask quintile", ylabel="Basis points"
    )
    b.grid(axis="x", visible=False)
    b.legend(loc="upper left")
    return _finish(fig, "Seniority, rating and maturity explain the spread; the bid-ask adds almost nothing")


def equal_weight(results: dict):
    ew = results["equal_weight"]
    series, profile = ew["series"], ew["profile"]
    wealth = (1 + series).cumprod() * 100
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 4.3), gridspec_kw={"width_ratios": [1.5, 1]})
    ends = (
        ("net", BLUE, "Equal weight, net"),
        ("benchmark", ORANGE, "Benchmark index"),
        ("price_only", AQUA, "Price only"),
    )
    for column, color, label in ends:
        a.plot(wealth[column], color=color)
        a.annotate(f"{label}: {wealth[column].iloc[-1]:.1f}", (wealth.index[-1], wealth[column].iloc[-1]),
                   xytext=(6, 0), textcoords="offset points", va="center", fontsize=9.5)  # fmt: skip
    a.set(title="Value of 100 invested", ylabel="EUR")
    a.set_xlim(wealth.index[0], wealth.index[-1] + pd.Timedelta(days=250))
    a.tick_params(axis="x", rotation=30)
    b.plot(profile.index, profile["duration"], color=BLUE)
    b.plot(profile.index, profile["shortest_maturity"], color=ORANGE)
    b.annotate(
        "Average duration",
        (profile.index[3], profile["duration"].iloc[3]),
        xytext=(4, 10),
        textcoords="offset points",
    )
    b.annotate(
        "Shortest maturity held",
        (profile.index[3], profile["shortest_maturity"].iloc[3]),
        xytext=(4, 10),
        textcoords="offset points",
    )
    b.set(title="The universe only ages", ylabel="Years", ylim=(0, profile["duration"].max() * 1.18))
    b.tick_params(axis="x", rotation=30)
    return _finish(fig, "Equal weight beats the index with more duration and a survivor-only universe")


def mandate(results: dict):
    table, frontier = results["mandate"]["table"], results["frontier"] * 100
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 4.5), gridspec_kw={"width_ratios": [1, 1.15]})
    measures = {
        "bbb_or_lower": "BBB or lower",
        "top_sector_weight": "Largest sector",
        "largest_ticker": "Largest issuer",
    }
    for k, name in enumerate(table.index):
        x = np.arange(len(measures)) + (k - 1) * 0.27
        values = table.loc[name, list(measures)].astype(float) * 100
        a.bar(x, values, 0.24, color=COLORS[name], label=name)
        for xi, value in zip(x, values, strict=True):
            a.annotate(
                f"{value:.0f}", (xi, value), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=9.5
            )
    a.set_xticks(range(len(measures)), measures.values())
    a.set(title="Concentration of each portfolio", ylabel="% of the portfolio")
    a.grid(axis="x", visible=False)
    a.legend(loc="upper right")
    for name in frontier:
        b.plot(frontier.index, frontier[name], color=COLORS[name], marker="o", ms=6)
        b.annotate(
            name,
            (frontier.index[-1], frontier[name].iloc[-1]),
            xytext=(-4, 9),
            textcoords="offset points",
            ha="right",
        )
    b.axvline(3, color=MUTED, lw=1, ls="--")
    b.annotate("Mandate limit", (3, frontier.min().min()), xytext=(5, 0), textcoords="offset points", color=MUTED)
    b.set(title="Best yield at the ask for each duration limit", xlabel="Maximum duration (years)", ylabel="%")
    return _finish(fig, "The guardrails cost little yield at three years and more as duration grows")


def hedging(results: dict):
    h = results["hedge"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), gridspec_kw={"width_ratios": [1, 1.05, 1.05]})
    a = axes[0]
    rows = pd.concat([
        h["effectiveness"]["variance_reduction"].drop("Unhedged"),
        h["credit_test"]["variance_reduction_vs_unhedged"].drop("rates only"),
    ])  # fmt: skip
    labels = ["Schatz", "Bobl", "Bund", "Schatz + Bobl", "+ Main at CS01", "+ Main at realised beta", "+ Main 10m"]
    y = np.arange(len(rows))[::-1]
    a.barh(y, rows * 100, color=[BLUE] * 4 + [ORANGE] * 3, height=0.62)
    for yi, value in zip(y, rows * 100, strict=True):
        a.annotate(f"{value:.0f}%", (max(value, 0), yi), xytext=(4, 0), textcoords="offset points", va="center")
    a.set_yticks(y, labels)
    a.set(
        title="Weekly variance removed, last year",
        xlabel="%",
        xlim=(min(0, rows.min() * 110), max(rows.max() * 120, 10)),
    )
    a.grid(axis="y", visible=False)
    limit = h["scenarios"].abs().to_numpy().max() / 1e3
    for ax, key, title in (
        (axes[1], "scenarios", "P&L unhedged (thousand EUR)"),
        (axes[2], "scenarios_hedged", "P&L hedged (thousand EUR)"),
    ):
        grid = h[key] / 1e3
        ax.imshow(grid, cmap=DIVERGING, vmin=-limit, vmax=limit, aspect="auto")
        for i in range(grid.shape[0]):
            for j in range(grid.shape[1]):
                ax.text(j, i, f"{grid.iat[i, j]:,.0f}", ha="center", va="center", fontsize=9.5)
        ax.set_xticks(range(grid.shape[1]), [f"{c:+d}" if c else "0" for c in grid.columns])
        ax.set_yticks(range(grid.shape[0]), [f"{c:+d}" if c else "0" for c in grid.index])
        ax.set(title=title, xlabel="Spread move (bp)", ylabel="Rate move (bp)")
        ax.grid(False)
    return _finish(fig, "Rate futures alone leave most of the risk: the portfolio is a credit position")


def relative_value(results: dict):
    r = results["relative_value"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.3))
    a, b, c = axes
    q = r["quintiles"] * 100
    x = q.index.to_numpy()
    a.bar(x - 0.2, q["gross"], 0.36, color="#9dc8f7", label="Gross")
    a.bar(x + 0.2, q["net"], 0.36, color=BLUE, label="Net of bid-ask")
    a.set_xticks(x, ["Richest", "2", "3", "4", "Cheapest"])
    a.set(title="Annual return by quintile", ylabel="%")
    a.grid(axis="x", visible=False)
    a.legend(loc="upper left")
    m = r["months"]
    b.scatter(m["main_change"], m["net"], color=BLUE, s=42, edgecolor="white")
    b.axhline(0, color=MUTED, lw=1)
    b.axvline(0, color=MUTED, lw=1)
    b.set(
        title="Cheapest minus all, by month", xlabel="Monthly change in iTraxx Main (bp)", ylabel="Net excess (bp)"
    )
    c.plot(r["dispersion"], color=BLUE)
    c.set(title="Dispersion of cheapness", ylabel="Standard deviation (bp)", ylim=(0, None))
    c.tick_params(axis="x", rotation=30)
    return _finish(fig, "Cheap bonds did better, in a period when every spread was closing")


def pricing(results: dict):
    s = results["snapshot"]
    m = s.metrics
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.3))
    a.scatter(m["duration"], m["model_error"], s=9, alpha=0.35, color=BLUE, edgecolor="none")
    a.set(title="Model price at zero spread minus market", xlabel="Modified duration (years)", ylabel="Price points",
          xlim=(0, 16), ylim=(0, None))  # fmt: skip
    order = ["AAA/AA", "A", "BBB", "HY", "NR"]
    group = s.data.universe["rating_group"]
    present = [g for g in order if (group == g).any()]
    box = b.boxplot([m.loc[group == g, "spread"] for g in present], whis=(5, 95), showfliers=False,
                    patch_artist=True, widths=0.5, medianprops={"color": INK})  # fmt: skip
    for patch in box["boxes"]:
        patch.set(facecolor="#9dc8f7", edgecolor=BLUE)
    b.set_xticks(range(1, len(present) + 1), [f"{g}\n(n={int((group == g).sum())})" for g in present])
    b.set(title="Z-spread over the €STR curve (5th to 95th percentile)", ylabel="Basis points")
    b.grid(axis="x", visible=False)
    return _finish(fig, "Every bond trades below its risk-free value")


FIGURES = {
    "01_curve_audit": curve_audit, "02_pricing_and_spreads": pricing, "03_spread_drivers": spread_drivers,
    "04_equal_weight": equal_weight, "05_mandate": mandate, "06_hedging": hedging, "07_relative_value": relative_value,
}  # fmt: skip


def save_all(results: dict, folder) -> list:
    use_style()
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, build in FIGURES.items():
        fig = build(results)
        paths.append(folder / f"{name}.png")
        fig.savefig(paths[-1])
        plt.close(fig)
    return paths
