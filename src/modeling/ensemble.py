"""
Model akhir: rata-rata dua model yang cara belajarnya berbeda.

- LightGBM (tabular_models.py): pohon keputusan yang menebak tiap toko x kategori sendiri-sendiri.
- Jaringan saraf (neural_model.py): menebak ke-33 kategori satu toko sekaligus.

Keduanya hampir sama akurat, tetapi letak kesalahannya berbeda, sehingga rata-ratanya lebih baik
daripada masing-masing.
"""

import numpy as np
import pandas as pd

from src.features import FeatureBuilder
from src.modeling.neural_model import NEURAL_MODEL, forecast_neural
from src.modeling.tabular_models import predict, train_model

ENSEMBLE = "Model gabungan"
TREE_MODEL = "LightGBM"
COMPONENTS = (TREE_MODEL, NEURAL_MODEL)


def combine(*forecasts: np.ndarray) -> np.ndarray:
    """Rata-rata dalam skala log, sesuai cara RMSLE mengukur kesalahan."""
    return np.expm1(np.mean([np.log1p(forecast) for forecast in forecasts], axis=0))


def forecast_components(builder: FeatureBuilder, origin, settings: dict, **training_options) -> pd.DataFrame:
    """
    Latih kedua model penyusun dengan data sebelum `origin`, lalu prediksi 16 hari.
    Satu kolom per model; urutan baris sama dengan builder.build(origin).
    """
    training = builder.build_training_set(origin, **training_options)
    model, columns = train_model(TREE_MODEL, training, settings[TREE_MODEL])
    return pd.DataFrame({
        TREE_MODEL: predict(TREE_MODEL, model, builder.build(origin), columns),
        NEURAL_MODEL: forecast_neural(builder, origin, steps=settings[NEURAL_MODEL]),
    })


def forecast_ensemble(builder: FeatureBuilder, origin, settings: dict, **training_options) -> np.ndarray:
    """Prediksi model gabungan untuk 16 hari mulai `origin`."""
    forecasts = forecast_components(builder, origin, settings, **training_options)
    return combine(*(forecasts[name] for name in COMPONENTS))
