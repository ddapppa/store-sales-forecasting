"""
Gabungan dua XGBoost: satu model untuk semua kategori, dan satu model kecil khusus
tiap kategori. Model umum belajar pola yang berlaku di mana-mana; model per kategori
menangkap kebiasaan khusus. Kesalahan keduanya berbeda, sehingga rata-ratanya lebih baik.
"""

import numpy as np
import pandas as pd
import xgboost as xgb

from src.features import feature_columns
from src.modeling.tabular_models import model_params, predict, target, train_model

ENSEMBLE = "Gabungan XGBoost"
FAMILY_MODEL = "XGBoost per kategori"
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


def combine(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Rata-rata dalam skala log, sesuai cara RMSLE mengukur kesalahan."""
    return np.expm1((np.log1p(first) + np.log1p(second)) / 2)


def train_and_predict(data: pd.DataFrame, frame: pd.DataFrame, settings: dict) -> np.ndarray:
    """Latih kedua model lalu gabungkan prediksinya untuk `frame`."""
    general, columns = train_model("XGBoost", data, settings["XGBoost"])
    by_family, _ = train_family_models(data, settings[FAMILY_MODEL])
    return combine(predict("XGBoost", general, frame, columns), predict_family_models(by_family, frame))
