"""Data buatan kecil dengan skema Kaggle, supaya tes jalan tanpa mengunduh data."""

import os

import numpy as np
import pandas as pd
import pytest

from src.data import build_panel, clean_panel
from src.features import FeatureBuilder

# Di GPU, dua latihan yang sama bisa berbeda sedikit; di prosesor hasilnya selalu sama.
os.environ["STORE_SALES_DEVICE"] = "cpu"


@pytest.fixture(scope="session")
def tables() -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(0)
    days = pd.date_range("2015-01-01", "2017-08-15")
    days = days[~((days.month == 12) & (days.day == 25))]
    rows = pd.MultiIndex.from_product(
        [days, [1, 2], ["BEVERAGES", "BOOKS"]], names=["date", "store_nbr", "family"]
    ).to_frame(index=False)
    payday = (rows["date"].dt.day == 15) | rows["date"].dt.is_month_end
    level = np.where(rows["family"] == "BEVERAGES", 200.0, 5.0)
    rows["sales"] = level * (1 + 0.3 * payday) * rng.lognormal(0, 0.05, len(rows))
    rows["onpromotion"] = rng.integers(0, 5, len(rows))
    future = pd.MultiIndex.from_product(
        [pd.date_range("2017-08-16", "2017-08-31"), [1, 2], ["BEVERAGES", "BOOKS"]],
        names=["date", "store_nbr", "family"],
    ).to_frame(index=False).assign(onpromotion=1)
    holiday_rows = [
        ("2016-08-10", "Holiday", "National", "Ecuador", "Independencia", False),
        ("2017-08-10", "Holiday", "National", "Ecuador", "Independencia", True),
        ("2017-08-11", "Transfer", "National", "Ecuador", "Traslado Independencia", False),
        ("2017-07-25", "Holiday", "Local", "Guayaquil", "Fundacion de Guayaquil", False),
        ("2016-04-17", "Event", "National", "Ecuador", "Terremoto Manabi+1", False),
        ("2016-05-08", "Event", "National", "Ecuador", "Dia de la Madre", False),
    ]
    holidays = pd.DataFrame(
        holiday_rows,
        columns=["date", "type", "locale", "locale_name", "description", "transferred"],
    ).assign(date=lambda frame: pd.to_datetime(frame["date"]))
    return {
        "train": rows,
        "test": future,
        "stores": pd.DataFrame({
            "store_nbr": [1, 2], "city": ["Quito", "Guayaquil"],
            "state": ["Pichincha", "Guayas"], "type": ["A", "B"], "cluster": [1, 2],
        }),
        "holidays_events": holidays,
        "oil": pd.DataFrame({"date": days, "dcoilwtico": np.linspace(50, 45, len(days))}),
        "transactions": rows[["date", "store_nbr"]].drop_duplicates().assign(transactions=1000),
    }


def make_builder(tables: dict[str, pd.DataFrame]) -> FeatureBuilder:
    return FeatureBuilder(
        panel=clean_panel(build_panel(tables["train"], tables["test"])), stores=tables["stores"],
        holidays=tables["holidays_events"], transactions=tables["transactions"], oil=tables["oil"],
    )


@pytest.fixture(scope="session")
def builder(tables) -> FeatureBuilder:
    return make_builder(tables)
