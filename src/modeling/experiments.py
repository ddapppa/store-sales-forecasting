"""
Menjalankan perbandingan model dan menyimpan hasilnya ke reports/tables/.

Pelatihan lengkap memakan waktu lama, jadi tiap fungsi memuat hasil yang sudah
tersimpan. Pakai force=True untuk menghitung ulang.
"""

import json
import time

import joblib
import numpy as np
import pandas as pd

from src import config
from src.data import build_panel, load_raw_tables
from src.features import RECURRING_EFFECTS, FeatureBuilder
from src.modeling import baselines, prophet_model
from src.modeling.ensemble import (
    ENSEMBLE, FAMILY_MODEL, combine, predict_family_models, train_and_predict, train_family_models,
)
from src.modeling.evaluate import rmsle
from src.modeling.tabular_models import (
    TABULAR_MODELS, build_folds, cross_validate, predict, train_model,
)

BASELINES = ("Minggu lalu", "Rata-rata 4 minggu")
MODELS = ("Prophet", *TABULAR_MODELS)
MAX_ROUNDS = {"LightGBM": 800, "XGBoost": 800, "CatBoost": 1000, FAMILY_MODEL: 300}

CV_PATH = config.TABLES_DIR / "cv_rmsle.csv"
CURVES_DIR = config.TABLES_DIR / "cv_curves"
SETTINGS_PATH = config.TABLES_DIR / "selected_settings.json"
ABLATION_PATH = config.TABLES_DIR / "ablation_rmsle.csv"
HOLIDAY_ABLATION_PATH = config.TABLES_DIR / "ablation_holiday_windows.csv"
HOLDOUT_PATH = config.PROCESSED_DATA_DIR / "holdout_predictions.parquet"

ABLATIONS = {
    "Tanpa hari raya": ("is_holiday", "is_additional", "is_event", "is_makeup_workday",
                        "days_to_holiday", "days_since_holiday", "is_local_holiday"),
    # Tanggal ikut dibuang: tanpa itu model masih bisa menebak gajian dari tanggal 15.
    "Tanpa gajian": (
        "is_payday", "days_to_payday", "days_since_payday", "day_of_month",
        "last_week_days_since_payday",
        *(name + suffix for name, _, _ in RECURRING_EFFECTS for suffix in ("", "_family", "_store")),
    ),
    "Tanpa promosi": ("promo_mean_past_14", "promo_mean_plan", "promo_today", "promo_yesterday",
                      "promo_tomorrow", "promo_weekday_last", "promo_weekday_mean_4w", "promo_vs_usual"),
    "Tanpa transaksi": ("transactions_mean_28",),
    "Tanpa harga minyak": ("oil_vs_90d",),
}

HOLIDAY_WINDOWS = {
    "Hari Arwah (2-4 Nov)": "2016-10-25",
    "Natal": "2016-12-12",
    "Karnaval (27-28 Feb)": "2017-02-18",
    "Jumat Agung (14 Apr)": "2017-04-06",
    "Pichincha (26 Mei)": "2017-05-12",
}


def load_builder() -> tuple[FeatureBuilder, dict[str, pd.DataFrame]]:
    """Muat data Kaggle dan siapkan pembuat fitur."""
    tables = load_raw_tables()
    builder = FeatureBuilder(
        panel=build_panel(tables["train"], tables["test"]), stores=tables["stores"],
        holidays=tables["holidays_events"], transactions=tables["transactions"], oil=tables["oil"],
    )
    return builder, tables


def _untrained_forecasts(builder: FeatureBuilder, origin) -> dict[str, np.ndarray]:
    """Prediksi yang tidak memakai tabel fitur: dua baseline dan Prophet."""
    return {
        "Minggu lalu": baselines.seasonal_naive(builder.panel, origin),
        "Rata-rata 4 minggu": baselines.weekday_average(builder.panel, origin),
        "Prophet": prophet_model.forecast(builder.panel, builder.holidays, origin),
    }


def validate_model(builder: FeatureBuilder, name: str, force: bool = False) -> pd.DataFrame:
    """RMSLE satu model tabel untuk tiap pengaturan (baris) dan jendela validasi (kolom)."""
    path = CURVES_DIR / f"{name.lower().replace(' ', '_')}.csv"
    if path.exists() and not force:
        return pd.read_csv(path, index_col="setting")
    tables = []
    for origin in config.VALIDATION_ORIGINS:
        began = time.time()
        folds = build_folds(builder, [origin])
        if name == FAMILY_MODEL:
            _, curve = train_family_models(folds[origin][0], MAX_ROUNDS[name], folds[origin][1])
            table = pd.DataFrame({origin: curve}, index=pd.RangeIndex(1, len(curve) + 1, name="setting"))
        else:
            table, _ = cross_validate(name, folds, max_rounds=MAX_ROUNDS.get(name, 0))
        tables.append(table)
        print(f"{origin} {name}: {table.min().iloc[0]:.4f} ({time.time() - began:.0f} dtk)", flush=True)
    result = pd.concat(tables, axis=1)
    path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(path)
    return result


def best_setting(name: str, table: pd.DataFrame):
    """Pengaturan dengan rata-rata RMSLE terkecil di keempat jendela."""
    best = table.mean(axis=1).idxmin()
    return float(best) if name == "Ridge" else int(best)


def run_cross_validation(builder: FeatureBuilder, force: bool = False) -> tuple[pd.DataFrame, dict]:
    """RMSLE tiap model di empat jendela validasi, dan pengaturan terpilih per model."""
    if CV_PATH.exists() and SETTINGS_PATH.exists() and not force:
        return pd.read_csv(CV_PATH, index_col="model"), json.loads(SETTINGS_PATH.read_text())

    scores: dict[str, dict] = {}
    for origin in config.VALIDATION_ORIGINS:
        start = builder.panel.position(origin)
        actual = builder.panel.sales[:, start : start + config.HORIZON]
        for name, forecast in _untrained_forecasts(builder, origin).items():
            scores.setdefault(name, {})[origin] = rmsle(actual, forecast)

    settings = {}
    for name in TABULAR_MODELS:
        table = validate_model(builder, name)
        settings[name] = best_setting(name, table)
        scores[name] = table.loc[settings[name]].to_dict()

    settings[FAMILY_MODEL] = best_setting(FAMILY_MODEL, validate_model(builder, FAMILY_MODEL))
    for origin in config.VALIDATION_ORIGINS:
        train, valid = build_folds(builder, [origin])[origin]
        prediction = train_and_predict(train, valid, settings)
        scores.setdefault(ENSEMBLE, {})[origin] = rmsle(valid["sales"], prediction)

    windows = list(config.VALIDATION_ORIGINS)
    result = pd.DataFrame(scores).T.rename_axis("model")[windows]
    result.insert(0, "mean", result[windows].mean(axis=1))
    result.insert(1, "std", result[windows].std(axis=1))
    result = result.sort_values("mean")
    result.to_csv(CV_PATH)
    SETTINGS_PATH.write_text(json.dumps(settings, indent=2))
    return result, settings


def select_model(scores: pd.DataFrame) -> str:
    """Model dengan rata-rata RMSLE validasi terkecil. Holdout tidak ikut menentukan."""
    return scores.loc[[*TABULAR_MODELS, ENSEMBLE], "mean"].idxmin()


def run_ablation(builder: FeatureBuilder, rounds: int, name: str = "XGBoost",
                 force: bool = False) -> pd.DataFrame:
    """Buang satu kelompok fitur, latih ulang, lihat seberapa buruk hasilnya."""
    if ABLATION_PATH.exists() and not force:
        return pd.read_csv(ABLATION_PATH, index_col="variant")
    scores: dict[str, dict] = {}
    for origin in config.VALIDATION_ORIGINS:
        train, valid = build_folds(builder, [origin])[origin]
        for variant, dropped in {"Semua fitur": (), **ABLATIONS}.items():
            model, columns = train_model(name, train, rounds, drop_features=dropped)
            scores.setdefault(variant, {})[origin] = rmsle(
                valid["sales"], predict(name, model, valid, columns)
            )
    result = pd.DataFrame(scores).T.rename_axis("variant")
    result.insert(0, "mean", result.mean(axis=1))
    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    result.to_csv(ABLATION_PATH)
    return result


def run_holiday_ablation(builder: FeatureBuilder, rounds: int, name: str = "XGBoost",
                         force: bool = False) -> pd.DataFrame:
    """
    Uji manfaat fitur hari raya pada jendela yang memang memuat hari raya. Keempat
    jendela validasi utama hampir tidak punya, sehingga tidak bisa menjawabnya.
    """
    if HOLIDAY_ABLATION_PATH.exists() and not force:
        return pd.read_csv(HOLIDAY_ABLATION_PATH, index_col="window")
    rows = {}
    for window, origin in HOLIDAY_WINDOWS.items():
        train, valid = build_folds(builder, [origin])[origin]
        for column, dropped in (("dengan", ()), ("tanpa", ABLATIONS["Tanpa hari raya"])):
            model, columns = train_model(name, train, rounds, drop_features=dropped)
            rows.setdefault(window, {"mulai": origin})[column] = rmsle(
                valid["sales"], predict(name, model, valid, columns)
            )
    result = pd.DataFrame(rows).T.rename_axis("window")
    result.to_csv(HOLIDAY_ABLATION_PATH)
    return result


def run_holdout(builder: FeatureBuilder, settings: dict, force: bool = False) -> pd.DataFrame:
    """
    Ujian akhir: latih semua model dari data sebelum holdout, prediksi 16 hari.
    Dijalankan setelah model dipilih lewat validasi, bukan untuk memilih model.
    """
    if HOLDOUT_PATH.exists() and not force:
        return pd.read_parquet(HOLDOUT_PATH)
    origin = config.HOLDOUT_ORIGIN
    frame = builder.build(origin)
    result = frame[["date", "horizon", "store_nbr", "family", "sales"]].copy()
    for name, forecast in _untrained_forecasts(builder, origin).items():
        # Baris frame berurutan per hari, jadi matriks dibaca kolom demi kolom.
        result[name] = forecast.ravel(order="F")
    training = builder.build_training_set(origin)
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    for name in TABULAR_MODELS:
        model, columns = train_model(name, training, settings[name])
        result[name] = predict(name, model, frame, columns)
        joblib.dump({"model": model, "columns": columns},
                    config.MODELS_DIR / f"{name.lower()}_holdout.joblib")
    by_family, _ = train_family_models(training, settings[FAMILY_MODEL])
    result[ENSEMBLE] = combine(result["XGBoost"], predict_family_models(by_family, frame))
    HOLDOUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    result.to_parquet(HOLDOUT_PATH, index=False)
    return result


def forecast_future(builder: FeatureBuilder, name: str, settings: dict) -> pd.DataFrame:
    """Latih model terpilih dengan seluruh data, lalu prediksi 16 hari setelahnya."""
    origin = builder.panel.dates[builder.panel.n_sales_days]
    frame = builder.build(origin)
    training = builder.build_training_set(origin)
    if name == ENSEMBLE:
        prediction = train_and_predict(training, frame, settings)
    else:
        model, columns = train_model(name, training, settings[name])
        prediction = predict(name, model, frame, columns)
    return frame[["date", "horizon", "store_nbr", "family"]].assign(prediction=prediction)
