"""Mandate portfolio as a mixed-integer linear programme (HiGHS through SciPy)."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix, vstack


@dataclass(frozen=True)
class Mandate:
    max_bonds: int = 20
    max_duration: float = 3.0
    max_hy_or_unrated: float = 0.10
    max_issue: float = 0.10
    max_issuer: float = 0.15
    min_size: float = 5e8  # strictly greater than
    # Optional guardrails, off in the literal mandate.
    max_sector: float | None = None
    allow_non_preferred: bool = True
    allow_unrated: bool = True
    max_half_spread: float | None = None
    issuer_column: str = "Issuer"

    def with_(self, **changes) -> Mandate:
        return replace(self, **changes)


LITERAL = Mandate()
PRUDENT = Mandate(
    max_issue=0.075, max_issuer=0.10, max_sector=0.35,
    allow_non_preferred=False, allow_unrated=False, max_half_spread=0.0020,
    issuer_column="Ticker",
)  # fmt: skip

# Own strategy: same guardrails, at least 20 names, and residual yield as the objective.
RELATIVE_VALUE = PRUDENT.with_(max_issue=0.05, max_issuer=0.05)


def eligible(universe: pd.DataFrame, metrics: pd.DataFrame, mandate: Mandate) -> pd.Index:
    u = universe.loc[metrics.index]
    keep = ~u["is_sub"] & (u["Outstanding Amount"] > mandate.min_size) & metrics["objective"].notna()
    if not mandate.allow_non_preferred:
        keep &= u["Seniority"] != "Sr Non Preferred"
    if not mandate.allow_unrated:
        keep &= ~u["is_unrated"]
    if mandate.max_half_spread is not None:
        keep &= u["half_spread"] <= mandate.max_half_spread
    return metrics.index[keep]


def optimise(
    universe: pd.DataFrame, metrics: pd.DataFrame, mandate: Mandate = LITERAL, time_limit: float = 60
) -> pd.Series | None:
    """Weights that maximise `metrics['objective']`, or None when the mandate is infeasible.

    `metrics` needs the columns objective and duration. Unrated bonds share the high-yield
    bucket: without a rating there is no evidence that they are investment grade.
    """
    names = eligible(universe, metrics, mandate)
    n = len(names)
    if n == 0:
        return None
    u, m = universe.loc[names], metrics.loc[names]
    zeros = np.zeros(n)
    rows, low, high = [], [], []

    def add(weights, binaries, lower, upper):
        rows.append(csr_matrix(np.r_[weights, binaries]))
        low.append(lower)
        high.append(upper)

    add(np.ones(n), zeros, 1, 1)
    add(zeros, np.ones(n), 0, mandate.max_bonds)
    add(m["duration"].to_numpy(), zeros, 0, mandate.max_duration)
    add((~u["is_ig"]).to_numpy(float), zeros, 0, mandate.max_hy_or_unrated)
    groups = [(mandate.issuer_column, mandate.max_issuer), ("Industry Sector", mandate.max_sector)]
    for column, cap in groups:
        if cap is None:
            continue
        for _, index in u.groupby(column).indices.items():
            row = zeros.copy()
            row[index] = 1
            add(row, zeros, 0, cap)
    # A weight can only be positive when its binary variable is on.
    link = LinearConstraint(csr_matrix(np.hstack([np.eye(n), -mandate.max_issue * np.eye(n)])), -np.inf, 0)
    result = milp(
        c=-np.r_[m["objective"].to_numpy(), zeros],
        constraints=[LinearConstraint(vstack(rows), low, high), link],
        integrality=np.r_[zeros, np.ones(n)],
        bounds=Bounds(0, np.r_[np.full(n, mandate.max_issue), np.ones(n)]),
        options={"time_limit": time_limit, "mip_rel_gap": 1e-6},
    )
    if result.x is None:
        return None
    weights = pd.Series(result.x[:n], index=names)
    weights = weights[weights > 1e-6]
    return weights / weights.sum()


def check(weights: pd.Series, universe: pd.DataFrame, duration: pd.Series, mandate: Mandate) -> dict:
    """Independent verification of every constraint on the final weights."""
    u = universe.loc[weights.index]
    tol = 1e-6
    return {
        "bonds": len(weights) <= mandate.max_bonds,
        "duration": float(weights @ duration[weights.index]) <= mandate.max_duration + tol,
        "hy_or_unrated": float(weights[~u["is_ig"]].sum()) <= mandate.max_hy_or_unrated + tol,
        "issue": weights.max() <= mandate.max_issue + tol,
        "issuer": weights.groupby(u[mandate.issuer_column]).sum().max() <= mandate.max_issuer + tol,
        "size": bool((u["Outstanding Amount"] > mandate.min_size).all()),
        "not_subordinated": bool(~u["is_sub"].any()),
        "sector": mandate.max_sector is None
        or weights.groupby(u["Industry Sector"]).sum().max() <= mandate.max_sector + tol,
    }
