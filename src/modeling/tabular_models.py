"""
Empat model yang belajar dari tabel fitur yang sama: Ridge, LightGBM, XGBoost,
dan CatBoost. Tiap model adalah satu model untuk semua toko, kategori, dan 16 hari.

Target dilatih dalam skala log1p dengan loss kuadrat, sehingga yang diminimalkan
langsung RMSLE.

Tiap model punya satu pengaturan yang dipilih lewat validasi:
- Ridge: alpha (seberapa kuat koefisien ditahan agar tidak berlebihan)
- tiga model lainnya: jumlah putaran (berapa pohon keputusan yang dipakai)
"""

import os
from functools import lru_cache

import catboost as cb
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost.utils import get_gpu_device_count
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import config
from src.features import CATEGORICAL_FEATURES, FeatureBuilder, feature_columns
from src.modeling.ridge_gpu import ChunkedRidge

TABULAR_MODELS = ("Ridge", "LightGBM", "XGBoost", "CatBoost")
RIDGE_ALPHAS = (10.0, 100.0, 1_000.0, 10_000.0, 100_000.0)

DEFAULT_PARAMS = {
    "Ridge": {},
    "LightGBM": {
        "objective": "regression", "metric": "rmse", "learning_rate": 0.05,
        "num_leaves": 127, "min_data_in_leaf": 200, "feature_fraction": 0.7,
        "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 5.0,
        "seed": config.RANDOM_SEED, "verbosity": -1,
    },
    "XGBoost": {
        "objective": "reg:squarederror", "eval_metric": "rmse", "tree_method": "hist",
        "learning_rate": 0.05, "max_depth": 8, "min_child_weight": 200,
        "colsample_bytree": 0.7, "subsample": 0.8, "reg_lambda": 5.0,
        "seed": config.RANDOM_SEED,
    },
    "CatBoost": {
        "loss_function": "RMSE", "learning_rate": 0.08, "depth": 8, "l2_leaf_reg": 5.0,
        # Tanpa kombinasi antarkategori: jauh lebih cepat pada jutaan baris.
        "max_ctr_complexity": 1,
        "random_seed": config.RANDOM_SEED, "verbose": False, "allow_writing_files": False,
    },
}

# Pengaturan tambahan agar model berjalan di kartu grafis (GPU). Ridge memakai GPU
# lewat CuPy (ridge_gpu.py), jaringan saraf lewat PyTorch (neural_model.py). LightGBM
# dikunci di 4.6.0, karena paket pip 4.7.0 untuk Windows dibuat tanpa dukungan GPU.
# Prophet hanya tersedia untuk prosesor.
GPU_PARAMS = {
    "LightGBM": {"device_type": "gpu", "gpu_use_dp": False},
    "XGBoost": {"device": "cuda"},
    "CatBoost": {"task_type": "GPU", "devices": "0"},
}


@lru_cache
def use_gpu(neural: bool = False) -> bool:
    """
    GPU dipakai otomatis bila ada. Variabel lingkungan STORE_SALES_DEVICE mengubahnya:
    "cpu" = semua model di prosesor; "shared" = jaringan saraf yang ringan di GPU dan model
    lain di prosesor, untuk kartu grafis yang tidak kuat bekerja berat.
    """
    device = os.environ.get("STORE_SALES_DEVICE", "").lower()
    allowed = neural if device == "shared" else device != "cpu"
    return allowed and get_gpu_device_count() > 0


def describe_devices() -> str:
    """Kalimat untuk layar: model mana berjalan di mana."""
    device = {True: "GPU", False: "prosesor"}
    return f"Jaringan saraf di {device[use_gpu(neural=True)]}, model lain di {device[use_gpu()]}"


def model_params(name: str, extra: dict | None = None) -> dict:
    """Pengaturan bawaan + pengaturan GPU bila tersedia + pengaturan tambahan."""
    return {**DEFAULT_PARAMS[name], **(GPU_PARAMS.get(name, {}) if use_gpu() else {}), **(extra or {})}


def target(frame: pd.DataFrame) -> np.ndarray:
    return np.log1p(frame["sales"].to_numpy(dtype=float))


def _categorical(columns: list[str]) -> list[str]:
    return [c for c in CATEGORICAL_FEATURES if c in columns]


def _ridge(columns: list[str], alpha: float):
    # Nama hari dan bulan bukan besaran (Minggu bukan "6 kali" Senin), jadi ikut dipecah.
    one_hot = [c for c in [*CATEGORICAL_FEATURES, "day_of_week", "month"] if c in columns]
    numeric = [c for c in columns if c not in one_hot]
    return make_pipeline(
        ColumnTransformer([
            ("one_hot", OneHotEncoder(handle_unknown="ignore"), one_hot),
            ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ]),
        ChunkedRidge(alpha=alpha, use_gpu=use_gpu()),
    )


def _fit(name: str, train: pd.DataFrame, columns: list[str], setting, params: dict,
         valid: pd.DataFrame | None = None):
    """Latih satu model. Bila `valid` diberikan, kembalikan juga RMSLE tiap putaran."""
    x, y, weight = train[columns], target(train), train["weight"]
    history: dict = {}

    if name == "Ridge":
        return _ridge(columns, setting).fit(x, y, chunkedridge__sample_weight=weight), None

    if name == "LightGBM":
        train_set = lgb.Dataset(x, y, weight=weight, categorical_feature=_categorical(columns))
        valid_sets, callbacks = [], []
        if valid is not None:
            valid_sets = [lgb.Dataset(valid[columns], target(valid), reference=train_set)]
            callbacks = [lgb.record_evaluation(history)]
        model = lgb.train(params, train_set, setting, valid_sets=valid_sets,
                          valid_names=["valid"] if valid_sets else None, callbacks=callbacks)
        return model, history["valid"]["rmse"] if history else None

    if name == "XGBoost":
        evals = []
        if valid is not None:
            evals = [(xgb.DMatrix(valid[columns], target(valid), enable_categorical=True), "valid")]
        train_set = xgb.QuantileDMatrix(x, y, weight=weight, enable_categorical=True)
        model = xgb.train(params, train_set, setting,
                          evals=evals, evals_result=history, verbose_eval=False)
        return model, history["valid"]["rmse"] if history else None

    if name == "CatBoost":
        model = cb.CatBoostRegressor(iterations=setting, use_best_model=False, **params)
        eval_set = None
        if valid is not None:
            eval_set = cb.Pool(valid[columns], target(valid), cat_features=_categorical(columns))
        model.fit(x, y, sample_weight=weight, cat_features=_categorical(columns), eval_set=eval_set)
        curve = model.get_evals_result()["validation"]["RMSE"] if valid is not None else None
        return model, curve

    raise ValueError(f"Model tidak dikenal: {name}. Pilihan: {', '.join(TABULAR_MODELS)}")


def predict(name: str, model, frame: pd.DataFrame, columns: list[str]) -> np.ndarray:
    """Prediksi dalam satuan penjualan asli, tidak pernah negatif."""
    data = frame[columns]
    if name == "XGBoost":
        data = xgb.DMatrix(data, enable_categorical=True)
    return np.clip(np.expm1(model.predict(data)), 0, None)


def train_model(name: str, data: pd.DataFrame, setting, params: dict | None = None,
                drop_features: tuple[str, ...] = ()):
    """Latih model akhir dengan pengaturan yang sudah dipilih. Hasil: (model, kolom)."""
    columns = [c for c in feature_columns(data) if c not in drop_features]
    model, _ = _fit(name, data, columns, setting, model_params(name, params))
    return model, columns


def build_folds(builder: FeatureBuilder, origins=config.VALIDATION_ORIGINS, **training_options):
    """Pasangan (data latih, data uji) per jendela. Dibuat sekali, dipakai semua model."""
    folds = {}
    for origin in origins:
        valid = builder.build(origin)
        folds[origin] = (
            builder.build_training_set(origin, **training_options),
            valid[valid["sales"].notna()].reset_index(drop=True),
        )
    return folds


def cross_validate(name: str, folds: dict, max_rounds: int = 1000, params: dict | None = None,
                   drop_features: tuple[str, ...] = ()) -> tuple[pd.DataFrame, float]:
    """
    Tabel RMSLE (baris = nilai pengaturan, kolom = jendela) dan pengaturan dengan
    rata-rata terbaik. Satu pengaturan dipakai untuk semua jendela, supaya nilainya
    tidak terlalu optimistis akibat memilih yang terbaik di tiap jendela.
    """
    params = model_params(name, params)
    curves = {}
    for origin, (train, valid) in folds.items():
        columns = [c for c in feature_columns(train) if c not in drop_features]
        if name == "Ridge":
            model, _ = _fit(name, train, columns, RIDGE_ALPHAS[0], params)
            prepared, scores = model[:-1].transform(valid[columns]), {}
            for alpha in RIDGE_ALPHAS:
                error = np.clip(model[-1].refit(alpha).predict(prepared), 0, None) - target(valid)
                scores[alpha] = float(np.sqrt(np.mean(error**2)))
            curves[origin] = pd.Series(scores)
        else:
            _, curve = _fit(name, train, columns, max_rounds, params, valid)
            curves[origin] = pd.Series(curve, index=range(1, len(curve) + 1))
    table = pd.DataFrame(curves).rename_axis("setting")
    best = table.mean(axis=1).idxmin()
    return table, best if name == "Ridge" else int(best)


def shap_importance(name: str, model, frame: pd.DataFrame, columns: list[str],
                    n_rows: int = 5000) -> pd.Series:
    """
    Seberapa besar rata-rata pengaruh tiap fitur terhadap prediksi (nilai SHAP mutlak,
    dalam skala log). Dihitung pada sampel acak supaya cepat.
    """
    sample = frame.sample(min(n_rows, len(frame)), random_state=config.RANDOM_SEED)
    x = sample[columns]
    if name == "LightGBM":
        values = model.predict(x, pred_contrib=True)
    elif name == "XGBoost":
        values = model.predict(xgb.DMatrix(x, enable_categorical=True), pred_contribs=True)
    elif name == "CatBoost":
        pool = cb.Pool(x, cat_features=_categorical(columns))
        values = model.get_feature_importance(pool, type="ShapValues")
    else:
        raise ValueError(f"SHAP hanya disediakan untuk model pohon, bukan {name}.")
    # Kolom terakhir adalah nilai dasar, bukan fitur.
    return pd.Series(np.abs(values[:, :-1]).mean(axis=0), index=columns)
