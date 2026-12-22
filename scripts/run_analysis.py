"""Run the whole analysis and save figures and aggregate results.

Uses data/raw when it exists and data/synthetic otherwise. Synthetic runs write to
reports/synthetic, so they never overwrite the published results.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import pandas as pd

from credit_bonds import plots
from credit_bonds.analysis import run_all
from credit_bonds.data import load_dataset


def plain(value):
    """Nested structure that JSON can store, without any per-bond table."""
    if isinstance(value, pd.DataFrame):
        value = value.copy()
        value.index = value.index.map(str)
        value.columns = value.columns.map(str)
        return {k: plain(v) for k, v in value.to_dict("index").items()}
    if isinstance(value, pd.Series):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if hasattr(value, "item"):
        value = value.item()
    return round(value, 6) if isinstance(value, float) else value


def aggregates(results: dict) -> dict:
    """Leave out holdings, series and anything that would rebuild the original data.

    Of the curve only the gap is kept, and monthly iTraxx changes are dropped: both inputs
    could otherwise be recovered from this file.
    """
    results = {**results, "curve": results["curve"][["years", "gap_bp"]]}
    skip = {
        "equal_weight": {"returns", "series"},
        "mandate": {"weights"},
        "walk_forward": {"series", "start"},
        "spreads": {"residual"},
        "relative_value": {"by_ticker", "months", "worst_months"},
    }
    return {
        section: plain({k: v for k, v in content.items() if k not in skip.get(section, set())})
        if isinstance(content, dict)
        else plain(content)
        for section, content in results.items()
        if section != "snapshot"
    }


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--data", type=Path)
parser.add_argument("--output", type=Path)
args = parser.parse_args()
real = Path("data/raw/universo.csv").exists()
data = args.data or Path("data/raw" if real else "data/synthetic")
output = args.output or Path("reports" if data.name == "raw" else "reports/synthetic")

results = run_all(load_dataset(data))
plots.save_all(results, output / "figures")
(output / "results.json").write_text(json.dumps(aggregates(results), indent=2), encoding="utf-8")
print(results["mandate"]["table"].T.to_string())
print(f"Figures and results.json written to {output}")
