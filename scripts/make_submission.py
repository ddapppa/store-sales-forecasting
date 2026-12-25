"""
Buat file submission Kaggle: latih dengan seluruh data berlabel (s.d. 15 Agustus 2017),
prediksi 16-31 Agustus 2017, lalu tulis submissions/<nama>.csv untuk diunggah.

Model terpilih saja        : python scripts/make_submission.py
Digabung dengan CatBoost   : python scripts/make_submission.py --models "Model gabungan" CatBoost

Prediksi tiap model disimpan di data/processed/future_predictions.parquet, jadi
kombinasi lain bisa dibuat tanpa melatih ulang model yang sudah ada.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config
from src.modeling import experiments
from src.modeling.ensemble import ENSEMBLE
from src.modeling.tabular_models import TABULAR_MODELS, use_gpu

KEYS = ["date", "store_nbr", "family"]
CACHE_PATH = config.PROCESSED_DATA_DIR / "future_predictions.parquet"
SUBMISSION_DIR = config.PROJECT_ROOT / "submissions"


def _load_cache() -> pd.DataFrame | None:
    return pd.read_parquet(CACHE_PATH) if CACHE_PATH.exists() else None


def forecast_models(names: list[str]) -> pd.DataFrame:
    """Prediksi 16 hari ke depan untuk tiap model; model yang sudah tersimpan dilewati."""
    cache = _load_cache()
    missing = [n for n in names if cache is None or n not in cache.columns]
    if not missing:
        return cache

    print("Perangkat:", "GPU" if use_gpu() else "prosesor", flush=True)
    builder, _ = experiments.load_builder()
    settings = json.loads(experiments.SETTINGS_PATH.read_text())
    saved = cache
    for name in missing:
        print(f"Melatih {name} ...", flush=True)
        forecast = experiments.forecast_future(builder, name, settings)
        forecast = forecast.assign(family=forecast["family"].astype(str))
        forecast = forecast[[*KEYS, "prediction"]].rename(columns={"prediction": name})
        # Simpan setelah tiap model, supaya hasil tidak hilang bila proses terhenti.
        saved = forecast if saved is None else saved.merge(forecast, on=KEYS)
        CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        saved.to_parquet(CACHE_PATH, index=False)
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--models", nargs="+", default=[ENSEMBLE],
                        choices=[ENSEMBLE, *TABULAR_MODELS])
    names = parser.parse_args().models

    predictions = forecast_models(names)
    # Rata-rata dalam skala log, sesuai cara RMSLE mengukur kesalahan.
    blend = np.expm1(np.mean([np.log1p(predictions[n].to_numpy()) for n in names], axis=0))
    predictions = predictions[KEYS].assign(sales=np.clip(blend, 0, None))

    test = pd.read_csv(config.RAW_DATA_DIR / "test.csv", parse_dates=["date"])
    submission = test.merge(predictions, on=KEYS, how="left")[["id", "sales"]]
    if len(submission) != len(test) or submission["sales"].isna().any():
        raise RuntimeError("Ada baris test.csv yang tidak punya prediksi.")

    SUBMISSION_DIR.mkdir(exist_ok=True)
    slug = "_".join(n.lower().replace(" ", "-") for n in names)
    path = SUBMISSION_DIR / f"submission_{slug}.csv"
    submission.to_csv(path, index=False)
    print(f"Tersimpan: {path} ({len(submission):,} baris, total penjualan {submission['sales'].sum():,.0f})")


if __name__ == "__main__":
    main()
