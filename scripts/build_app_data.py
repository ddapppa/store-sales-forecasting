"""
Siapkan data ringkas untuk demo Streamlit: python scripts/build_app_data.py

Butuh data Kaggle di data/raw/ dan hasil notebook 02, 04, dan 05.
"""

import shutil
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config
from src.modeling.experiments import (
    CV_PATH, HOLDOUT_PATH, forecast_future, load_builder, run_cross_validation, select_model,
)

APP_DATA_DIR = config.PROJECT_ROOT / "streamlit_app" / "data"
HISTORY_DAYS = 90
COPIED_FILES = (
    CV_PATH, HOLDOUT_PATH, config.TABLES_DIR / "effects_overall.csv",
    config.TABLES_DIR / "effects_by_family.csv", config.TABLES_DIR / "payday_curve.csv",
)


def main() -> None:
    missing = [str(path) for path in COPIED_FILES if not path.exists()]
    if missing:
        raise SystemExit("Jalankan notebook 02-05 dulu. Belum ada: " + ", ".join(missing))

    APP_DATA_DIR.mkdir(parents=True, exist_ok=True)
    for path in COPIED_FILES:
        shutil.copy2(path, APP_DATA_DIR / path.name)

    builder, tables = load_builder()
    train = tables["train"]
    first_day = pd.Timestamp(config.HOLDOUT_ORIGIN) - pd.Timedelta(days=HISTORY_DAYS)
    history = train.loc[train["date"] >= first_day, ["date", "store_nbr", "family", "sales"]]
    history.to_parquet(APP_DATA_DIR / "history.parquet", index=False)
    tables["stores"].to_csv(APP_DATA_DIR / "stores.csv", index=False)

    scores, settings = run_cross_validation(builder)
    best = select_model(scores)
    forecast_future(builder, best, settings[best]).to_parquet(
        APP_DATA_DIR / "future_forecast.parquet", index=False
    )
    size = sum(path.stat().st_size for path in APP_DATA_DIR.iterdir()) / 1e6
    print(f"Model: {best}. Data demo tersimpan di {APP_DATA_DIR} ({size:.1f} MB)")


if __name__ == "__main__":
    main()
