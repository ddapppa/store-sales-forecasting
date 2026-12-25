"""Ridge per kategori sebagai model tersendiri. Cara kerjanya ada di src/calendar_ridge.py."""

import numpy as np
import pandas as pd

from src import config
from src.features import FeatureBuilder
from src.modeling.evaluate import rmsle

FAMILY_RIDGE = "Ridge per kategori"
CANDIDATE_HALF_LIVES = (5, 7, 10, 14, 20)


def forecast_family_ridge(builder: FeatureBuilder, origin, half_life: float) -> np.ndarray:
    """Prediksi 16 hari dari penjualan sebelum `origin`. Urutan baris sama dengan FeatureBuilder.build."""
    forecast = builder.calendar_ridge.forecast(builder.panel.position(origin), (half_life,))[half_life]
    return np.expm1(forecast).ravel(order="F")


def validate_family_ridge(builder: FeatureBuilder, origin,
                          half_lives: tuple[float, ...] = CANDIDATE_HALF_LIVES) -> pd.DataFrame:
    """
    RMSLE satu jendela untuk beberapa half_life: dalam berapa hari pengaruh sebuah hari
    terhadap tingkat penjualan tinggal separuh.
    """
    start = builder.panel.position(origin)
    actual = builder.panel.sales[:, start : start + config.HORIZON]
    forecasts = builder.calendar_ridge.forecast(start, half_lives)
    scores = {half_life: rmsle(actual, np.expm1(values)) for half_life, values in forecasts.items()}
    return pd.DataFrame({origin: scores}).rename_axis("setting")
