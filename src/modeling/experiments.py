"""
Menjalankan perbandingan model dan menyimpan hasilnya ke reports/tables/.

Pelatihan lengkap memakan waktu lama, jadi tiap fungsi memuat hasil yang sudah
tersimpan. Pakai force=True untuk menghitung ulang.
"""

import json
import time
from dataclasses import replace

import joblib
import numpy as np
import pandas as pd

from src import config
from src.data import build_panel, clean_panel, load_raw_tables, repair_promotions
from src.features import RECURRING_EFFECTS, FeatureBuilder
from src.modeling import baselines, prophet_model
from src.modeling.ensemble import (
    COMPONENTS, ENSEMBLE, TREE_MODEL, combine, forecast_components, forecast_ensemble,
)
from src.modeling.evaluate import rmsle
from src.modeling.family_ridge import FAMILY_RIDGE, forecast_family_ridge, validate_family_ridge
from src.modeling.neural_model import NEURAL_MODEL, STEPS, forecast_neural
from src.modeling.tabular_models import (
    TABULAR_MODELS, build_folds, cross_validate, predict, train_model,
)

BASELINES = ("Minggu lalu", "Rata-rata 4 minggu")
MODELS = ("Prophet", *TABULAR_MODELS)
# Di luar perbandingan lima model: garis lurus yang menjadi fitur, dan pasangan LightGBM di model gabungan.
EXTRA_MODELS = (FAMILY_RIDGE, NEURAL_MODEL)
MAX_ROUNDS = {"LightGBM": 800, "XGBoost": 800, "CatBoost": 1000}

CV_PATH = config.TABLES_DIR / "cv_rmsle.csv"
CURVES_DIR = config.TABLES_DIR / "cv_curves"
SETTINGS_PATH = config.TABLES_DIR / "selected_settings.json"
ABLATION_PATH = config.TABLES_DIR / "ablation_rmsle.csv"
HOLIDAY_ABLATION_PATH = config.TABLES_DIR / "ablation_holiday_windows.csv"
HOLDOUT_PATH = config.PROCESSED_DATA_DIR / "holdout_predictions.parquet"

# Tebakan garis lurus sudah memuat efek gajian, hari raya, dan promosi. Karena itu ia dibuang dari
# semua uji fitur, supaya yang terukur benar-benar manfaat kelompok fitur itu sendiri. Tanpa tebakan
# itu, LightGBM butuh lebih banyak pohon daripada yang terpilih di validasi; mulai 200 hasilnya datar.
RIDGE_HINTS = ("ridge_forecast", "ridge_vs_mean")
ABLATION_ROUNDS = 200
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
        panel=clean_panel(build_panel(tables["train"], tables["test"])), stores=tables["stores"],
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
        if name == FAMILY_RIDGE:
            table = validate_family_ridge(builder, origin)
        else:
            folds = build_folds(builder, [origin])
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
    for name in (*TABULAR_MODELS, FAMILY_RIDGE):
        table = validate_model(builder, name)
        settings[name] = best_setting(name, table)
        scores[name] = table.loc[settings[name]].to_dict()

    settings[NEURAL_MODEL] = STEPS
    for origin in config.VALIDATION_ORIGINS:
        actual = builder.build(origin)["sales"]
        parts = forecast_components(builder, origin, settings)
        scores.setdefault(NEURAL_MODEL, {})[origin] = rmsle(actual, parts[NEURAL_MODEL])
        scores.setdefault(ENSEMBLE, {})[origin] = rmsle(actual, combine(*(parts[name] for name in COMPONENTS)))
        print(f"{origin} {ENSEMBLE}: {scores[ENSEMBLE][origin]:.4f}", flush=True)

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
    return scores.loc[[*TABULAR_MODELS, *EXTRA_MODELS, ENSEMBLE], "mean"].idxmin()


def run_ablation(builder: FeatureBuilder, rounds: int = ABLATION_ROUNDS, name: str = TREE_MODEL,
                 force: bool = False) -> pd.DataFrame:
    """Buang satu kelompok fitur, latih ulang, lihat seberapa buruk hasilnya."""
    if ABLATION_PATH.exists() and not force:
        return pd.read_csv(ABLATION_PATH, index_col="variant")
    scores: dict[str, dict] = {}
    for origin in config.VALIDATION_ORIGINS:
        train, valid = build_folds(builder, [origin])[origin]
        for variant, dropped in {"Semua fitur": (), **ABLATIONS}.items():
            model, columns = train_model(name, train, rounds, drop_features=(*RIDGE_HINTS, *dropped))
            scores.setdefault(variant, {})[origin] = rmsle(
                valid["sales"], predict(name, model, valid, columns)
            )
    result = pd.DataFrame(scores).T.rename_axis("variant")
    result.insert(0, "mean", result.mean(axis=1))
    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    result.to_csv(ABLATION_PATH)
    return result


def run_holiday_ablation(builder: FeatureBuilder, rounds: int = ABLATION_ROUNDS, name: str = TREE_MODEL,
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
            model, columns = train_model(name, train, rounds, drop_features=(*RIDGE_HINTS, *dropped))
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
    Model yang prediksinya sudah tersimpan tidak dilatih ulang, kecuali force=True.
    """
    names = (*BASELINES, *MODELS, *EXTRA_MODELS, ENSEMBLE)
    origin = config.HOLDOUT_ORIGIN
    if HOLDOUT_PATH.exists() and not force:
        result = pd.read_parquet(HOLDOUT_PATH)
    else:
        result = builder.build(origin)[["date", "horizon", "store_nbr", "family", "sales"]].copy()
    missing = [name for name in names if name not in result]
    if not missing:
        return result

    if not set(missing).isdisjoint((*BASELINES, "Prophet")):
        for name, forecast in _untrained_forecasts(builder, origin).items():
            # Baris frame berurutan per hari, jadi matriks dibaca kolom demi kolom.
            result[name] = forecast.ravel(order="F")
    tabular = [name for name in TABULAR_MODELS if name in missing]
    if tabular:
        frame, training = builder.build(origin), builder.build_training_set(origin)
        config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
        for name in tabular:
            model, columns = train_model(name, training, settings[name])
            result[name] = predict(name, model, frame, columns)
            joblib.dump({"model": model, "columns": columns},
                        config.MODELS_DIR / f"{name.lower()}_holdout.joblib")
    if FAMILY_RIDGE in missing:
        result[FAMILY_RIDGE] = forecast_family_ridge(builder, origin, settings[FAMILY_RIDGE])
    if NEURAL_MODEL in missing:
        result[NEURAL_MODEL] = forecast_neural(builder, origin, steps=settings[NEURAL_MODEL])
    result[ENSEMBLE] = combine(*(result[name] for name in COMPONENTS))
    result = result[["date", "horizon", "store_nbr", "family", "sales", *names]]
    HOLDOUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    result.to_parquet(HOLDOUT_PATH, index=False)
    return result


def simulate_broken_promotions(builder: FeatureBuilder, tables: dict[str, pd.DataFrame],
                               days: tuple[str, ...] = ("2017-08-02", "2017-08-09")) -> pd.DataFrame:
    """
    Seberapa besar kerugiannya bila jadwal promosi suatu hari Rabu serusak jadwal 16 Agustus 2017?
    RMSLE hari itu dengan jadwal yang benar, yang rusak, dan yang rusak lalu diperbaiki, memakai
    LightGBM yang sudah dilatih oleh run_holdout.
    """
    saved = joblib.load(config.MODELS_DIR / f"{TREE_MODEL.lower()}_holdout.joblib")
    recorded = build_panel(tables["train"], tables["test"])
    broken_schedule = recorded.promo[:, recorded.position("2017-08-16")]

    def error(promo: np.ndarray, day: str) -> float:
        frame = FeatureBuilder(
            panel=replace(builder.panel, promo=promo), stores=builder.stores, holidays=builder.holidays,
            transactions=builder.transactions, oil=builder.oil,
        ).build(config.HOLDOUT_ORIGIN)
        frame = frame[frame["date"] == day]
        return rmsle(frame["sales"], predict(TREE_MODEL, saved["model"], frame, saved["columns"]))

    rows = {}
    for day in days:
        broken = builder.panel.promo.copy()
        broken[:, builder.panel.position(day)] = broken_schedule
        repaired = repair_promotions(replace(builder.panel, promo=broken)).promo
        rows[day] = {"jadwal benar": error(builder.panel.promo, day), "jadwal rusak": error(broken, day),
                     "rusak lalu diperbaiki": error(repaired, day)}
    return pd.DataFrame(rows).T.rename_axis("hari")


def forecast_future(builder: FeatureBuilder, name: str, settings: dict) -> pd.DataFrame:
    """Latih model terpilih dengan seluruh data, lalu prediksi 16 hari setelahnya."""
    origin = builder.panel.dates[builder.panel.n_sales_days]
    frame = builder.build(origin)
    if name == ENSEMBLE:
        prediction = forecast_ensemble(builder, origin, settings)
    elif name == NEURAL_MODEL:
        prediction = forecast_neural(builder, origin, steps=settings[name])
    elif name == FAMILY_RIDGE:
        prediction = forecast_family_ridge(builder, origin, settings[name])
    else:
        model, columns = train_model(name, builder.build_training_set(origin), settings[name])
        prediction = predict(name, model, frame, columns)
    return frame[["date", "horizon", "store_nbr", "family"]].assign(prediction=prediction)
