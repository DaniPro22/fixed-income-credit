import pandas as pd
import pytest

from credit_bonds.data import load_dataset
from credit_bonds.synthetic import generate


@pytest.fixture(scope="session")
def dataset(tmp_path_factory):
    return load_dataset(generate(tmp_path_factory.mktemp("data"), bonds=250))


@pytest.fixture
def make_bond():
    """One-row universe with sensible defaults."""

    def build(**changes):
        row = {
            "Maturity": pd.Timestamp("2030-10-01"), "Next Call Date": pd.NaT, "Coupon": 5.0,
            "Coupon Frequency": 1, "Coupon Type": "FIXED", "First Coupon Date": pd.Timestamp("2021-10-01"),
            "Issue date": pd.Timestamp("2020-10-01"),
        }  # fmt: skip
        return pd.DataFrame([{**row, **changes}], index=pd.Index(["TEST"], name="ISIN"))

    return build
