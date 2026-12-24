"""Ukuran kesalahan prakiraan."""

import numpy as np
import pandas as pd


def rmsle(actual, predicted) -> float:
    """Kesalahan relatif: meleset 10 dari 20 dihitung jauh lebih berat daripada 10 dari 2.000."""
    actual, predicted = np.asarray(actual, float), np.clip(np.asarray(predicted, float), 0, None)
    return float(np.sqrt(np.mean((np.log1p(predicted) - np.log1p(actual)) ** 2)))


def wape(actual, predicted) -> float:
    """Total selisih dibagi total penjualan. 0,15 = meleset 15% dari volume."""
    actual, predicted = np.asarray(actual, float), np.asarray(predicted, float)
    return float(np.abs(predicted - actual).sum() / actual.sum())


def bias(actual, predicted) -> float:
    """Positif = total prediksi terlalu tinggi; negatif = terlalu rendah."""
    actual, predicted = np.asarray(actual, float), np.asarray(predicted, float)
    return float(predicted.sum() / actual.sum() - 1)


def score(actual, predicted) -> dict[str, float]:
    return {
        "RMSLE": rmsle(actual, predicted),
        "WAPE": wape(actual, predicted),
        "Bias": bias(actual, predicted),
    }


def score_models(frame: pd.DataFrame, models: list[str], by: str | None = None) -> pd.DataFrame:
    """Nilai beberapa kolom prediksi terhadap `sales`, opsional per kelompok."""
    groups = [("semua", frame)] if by is None else frame.groupby(by, observed=True)
    rows = [
        {by or "data": name, "model": model, **score(group["sales"], group[model])}
        for name, group in groups for model in models
    ]
    return pd.DataFrame(rows)
