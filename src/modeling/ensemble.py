"""
Model akhir: rata-rata tiga model yang cara melihat masalahnya berbeda.

- LightGBM umum: satu model untuk semua kategori, menebak ke-16 hari sekaligus. Belajar
  pola yang berlaku di mana-mana.
- XGBoost per kategori: tiap kategori punya model kecil sendiri, sehingga kebiasaan
  khusus kategori itu tertangkap.
- LightGBM berantai (recursive_model.py): satu model yang menebak sehari demi sehari.

Letak kesalahan ketiganya berbeda, sehingga rata-ratanya lebih baik daripada masing-masing.
"""

import numpy as np
import pandas as pd
import xgboost as xgb

from src.extended_features import PREFIX
from src.features import FeatureBuilder, feature_columns
from src.modeling.recursive_model import RECURSIVE_MODEL, forecast_recursive
from src.modeling.tabular_models import model_params, predict, target, train_model

ENSEMBLE = "Model gabungan"
GENERAL_MODEL = "LightGBM"
FAMILY_MODEL = "XGBoost per kategori"
COMPONENTS = (GENERAL_MODEL, FAMILY_MODEL, RECURSIVE_MODEL)
# Data tiap kategori jauh lebih sedikit, jadi pohonnya lebih dangkal.
FAMILY_PARAMS = {"max_depth": 6, "min_child_weight": 30, "colsample_bytree": 0.4}


def _family_columns(frame: pd.DataFrame) -> list[str]:
    return [c for c in feature_columns(frame) if c != "family"]


def train_family_models(data: pd.DataFrame, rounds: int, valid: pd.DataFrame | None = None):
    """Satu model per kategori. Bila `valid` diberikan, kembalikan juga RMSLE tiap putaran."""
    columns, params = _family_columns(data), model_params("XGBoost", FAMILY_PARAMS)
    models, squared_error = {}, np.zeros(rounds)
    for family in data["family"].cat.categories:
        rows = data[data["family"] == family]
        if rows.empty:
            continue
        train_set = xgb.QuantileDMatrix(
            rows[columns], target(rows), weight=rows["weight"], enable_categorical=True
        )
        evals, history = [], {}
        if valid is not None:
            checked = valid[valid["family"] == family]
            evals = [(xgb.DMatrix(checked[columns], target(checked), enable_categorical=True), "valid")]
        models[family] = xgb.train(params, train_set, rounds, evals=evals, evals_result=history,
                                   verbose_eval=False)
        if valid is not None:
            squared_error += np.square(history["valid"]["rmse"]) * len(checked)
    curve = np.sqrt(squared_error / len(valid)) if valid is not None else None
    return models, curve


def predict_family_models(models: dict, frame: pd.DataFrame) -> np.ndarray:
    prediction, columns = np.zeros(len(frame)), _family_columns(frame)
    for family, model in models.items():
        rows = (frame["family"] == family).to_numpy()
        if rows.any():
            data = xgb.DMatrix(frame.loc[rows, columns], enable_categorical=True)
            prediction[rows] = np.clip(np.expm1(model.predict(data)), 0, None)
    return prediction


def combine(*forecasts: np.ndarray) -> np.ndarray:
    """Rata-rata dalam skala log, sesuai cara RMSLE mengukur kesalahan."""
    return np.expm1(np.mean([np.log1p(forecast) for forecast in forecasts], axis=0))


def forecast_components(builder: FeatureBuilder, origin, settings: dict, names: tuple[str, ...] = COMPONENTS,
                        **training_options) -> pd.DataFrame:
    """
    Latih model-model penyusun gabungan dengan data sebelum `origin`, lalu prediksi 16 hari.
    Satu kolom per model; urutan baris sama dengan builder.build(origin).
    """
    forecasts = {}
    if GENERAL_MODEL in names or FAMILY_MODEL in names:
        training = builder.build_training_set(origin, extended=True, **training_options)
        frame = builder.build(origin, extended=True)
    if GENERAL_MODEL in names:
        # Fitur tambahan hanya terbukti membantu model per kategori.
        extended = tuple(column for column in training if column.startswith(PREFIX))
        model, columns = train_model(GENERAL_MODEL, training, settings[GENERAL_MODEL], drop_features=extended)
        forecasts[GENERAL_MODEL] = predict(GENERAL_MODEL, model, frame, columns)
    if FAMILY_MODEL in names:
        models, _ = train_family_models(training, settings[FAMILY_MODEL])
        forecasts[FAMILY_MODEL] = predict_family_models(models, frame)
    if RECURSIVE_MODEL in names:
        forecasts[RECURSIVE_MODEL] = forecast_recursive(builder, origin, settings[RECURSIVE_MODEL])
    return pd.DataFrame(forecasts)


def forecast_ensemble(builder: FeatureBuilder, origin, settings: dict, **training_options) -> np.ndarray:
    """Prediksi model gabungan untuk 16 hari mulai `origin`."""
    forecasts = forecast_components(builder, origin, settings, **training_options)
    return combine(*(forecasts[name] for name in COMPONENTS))
