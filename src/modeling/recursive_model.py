"""
LightGBM berantai: satu model yang hanya belajar menebak penjualan BESOK. Tebakan untuk
besok lalu dianggap sebagai riwayat untuk menebak lusa, dan seterusnya sampai 16 hari.

Model tabel lain menebak ke-16 hari sekaligus dari riwayat yang berhenti sebelum hari
pertama. Model berantai selalu punya "kemarin", jadi letak kesalahannya berbeda dan
rata-rata keduanya lebih baik daripada masing-masing.

Yang ditebak adalah selisih dari rata-rata 28 hari terakhir, bukan penjualannya langsung.
Pohon keputusan tidak bisa menebak di luar angka yang pernah dilihat; dengan selisih,
toko yang sedang tumbuh atau menyusut tetap terikuti.
"""

import lightgbm as lgb
import numpy as np
import pandas as pd

from src import config
from src.features import CALENDAR_FEATURES, CATEGORICAL_FEATURES, WEIGHT_HALF_LIFE_DAYS, FeatureBuilder
from src.modeling.evaluate import rmsle
from src.modeling.tabular_models import model_params
from src.windows import fill_closed_days, group_mean, running_total, window_mean

RECURSIVE_MODEL = "LightGBM berantai"
CANDIDATE_ROUNDS = (200, 300, 400, 500, 650, 800)
TRAINING_DAYS = 365

LAGS = (*range(1, 22), 28, 35, 42)
MEAN_WINDOWS = (3, 7, 14, 56, 91, 182, 364)
WEEKDAY_WINDOWS = (4, 8, 13)
# (nama, kolom kalender penanda posisi, jumlah kejadian terakhir yang dirata-rata)
RECURRING_EFFECTS = (
    ("payday_effect", "days_since_payday", 6),
    ("month_day_effect_3", "day_of_month", 3),
    ("month_day_effect_12", "day_of_month", 12),
)
# Tebakan sehari ke depan lebih mudah daripada 16 hari, jadi pohonnya cukup lebih kecil.
RECURSIVE_PARAMS = {"num_leaves": 63, "min_data_in_leaf": 150, "feature_fraction": 0.4, "cat_smooth": 20}


class DailyFeatures:
    """Fitur untuk menebak satu hari dari semua hari sebelumnya."""

    def __init__(self, builder: FeatureBuilder, origin):
        panel = builder.panel
        self.start = panel.position(origin)
        self.last_day = self.start + config.HORIZON - 1
        if self.last_day >= len(panel.dates):
            raise ValueError("Jadwal promosi tidak mencakup seluruh hari yang diprediksi.")
        self.history, self.closed = fill_closed_days(builder.log_sales[:, : self.start], panel.dates)
        self.family = builder.family_code
        self.promo, self.promo_total = builder.log_promo, running_total(builder.log_promo)
        self.basket_promo = group_mean(self.promo, builder.store_code)[builder.store_code]
        self.local_holiday = builder.local_holiday
        self.calendar = builder.calendar[CALENDAR_FEATURES].assign(day_of_year=panel.dates.dayofyear)
        self.static = builder.static.apply(lambda column: column.cat.codes)

    def recurring_effects(self, days: np.ndarray) -> dict[str, np.ndarray]:
        """Seberapa berbeda penjualan pada posisi gajian (atau tanggal) yang sama sebelumnya?"""
        sales, effects = self.history, {}
        usual = np.mean([sales[:, 56 - 7 * week : -7 * week] for week in range(1, 9)], axis=0)
        deviation = np.zeros_like(sales)
        deviation[:, 56:] = sales[:, 56:] - usual
        for name, column, count in RECURRING_EFFECTS:
            position, effect = self.calendar[column].to_numpy(), np.zeros((len(sales), len(days)))
            for i, day in enumerate(days):
                # Hanya kejadian yang juga sudah diketahui saat menebak hari ke-16.
                same = np.flatnonzero(position[: day - config.HORIZON + 1] == position[day])[-count:]
                effect[:, i] = deviation[:, same[same >= 56]].mean(axis=1)
            effects[name] = effect
            effects[f"{name}_family"] = group_mean(effect, self.family)[self.family]
        return effects

    def build(self, sales: np.ndarray, days: np.ndarray, effects: dict[str, np.ndarray]):
        """Satu baris per deret x hari. Hasil: (matriks, nama kolom, patokan = rata-rata 28 hari)."""
        def weeks_mean(values: np.ndarray, weeks: int) -> np.ndarray:
            return np.mean([values[:, days - 7 * week] for week in range(1, weeks + 1)], axis=0)

        total, zeros, squares = running_total(sales), running_total(sales <= 0), running_total(sales**2)
        family_total = running_total(group_mean(sales, self.family))
        level, family_level = window_mean(total, days, 28), window_mean(family_total, days, 28)
        year_ago = days - 364
        level_year_ago = window_mean(total, year_ago, 28)

        columns = {"level": level}
        columns |= {f"lag_{lag}": sales[:, days - lag] - level for lag in LAGS}
        for window in MEAN_WINDOWS:
            columns[f"mean_{window}"] = window_mean(total, days, window) - level
        for weeks in WEEKDAY_WINDOWS:
            columns[f"weekday_mean_{weeks}w"] = weeks_mean(sales, weeks) - level
        for window in (7, 28):
            variance = window_mean(squares, days, window) - window_mean(total, days, window) ** 2
            columns[f"std_{window}"] = np.sqrt(np.maximum(variance, 0))
        columns |= {f"zero_share_{window}": window_mean(zeros, days, window) for window in (7, 28, 91)}
        columns["year_ago"] = sales[:, year_ago] - level_year_ago
        columns["year_ago_week"] = window_mean(total, year_ago + 4, 7) - level_year_ago
        columns["family_level"] = family_level[self.family]
        columns["family_mean_7"] = (window_mean(family_total, days, 7) - family_level)[self.family]
        columns["family_lag_1"] = (window_mean(family_total, days, 1) - family_level)[self.family]

        promo, basket = self.promo, self.basket_promo
        columns |= {
            "promo_today": promo[:, days], "promo_yesterday": promo[:, days - 1],
            "promo_tomorrow": promo[:, np.minimum(days + 1, self.last_day)],
            "promo_last_week": promo[:, days - 7],
            "promo_vs_usual": promo[:, days] - weeks_mean(promo, 4),
            "promo_mean_28": window_mean(self.promo_total, days, 28),
            "promo_mean_7": window_mean(self.promo_total, days, 7),
            "basket_promo": basket[:, days],
            "basket_promo_vs_usual": basket[:, days] - weeks_mean(basket, 4),
            "family_promo": group_mean(promo[:, days], self.family)[self.family],
            **effects,
            "is_local_holiday": self.local_holiday[:, days],
        }
        columns |= {name: self.calendar[name].to_numpy()[days][None] for name in self.calendar}
        columns |= {name: self.static[name].to_numpy()[:, None] for name in CATEGORICAL_FEATURES}
        matrix = np.empty((level.size, len(columns)), dtype=np.float32)
        for i, values in enumerate(columns.values()):
            matrix[:, i] = np.broadcast_to(values, level.shape).ravel()
        return matrix, list(columns), level


def train_recursive(features: DailyFeatures, rounds: int, params: dict | None = None) -> lgb.Booster:
    """Belajar menebak besok dari setahun terakhir sebelum origin."""
    sales, days = features.history, np.arange(features.start - TRAINING_DAYS, features.start)
    matrix, names, level = features.build(sales, days, features.recurring_effects(days))
    # Hari tutup dan masa sebelum penjualan pertama tidak ikut dilatih.
    started = np.maximum.accumulate(sales > 0, axis=1)[:, days - 1]
    usable = (started & ~features.closed[:, days]).ravel()
    weight = np.broadcast_to(0.5 ** ((features.start - days) / WEIGHT_HALF_LIFE_DAYS), level.shape)
    data = lgb.Dataset(
        matrix[usable], (sales[:, days] - level).ravel()[usable], weight=weight.ravel()[usable],
        feature_name=names, categorical_feature=CATEGORICAL_FEATURES,
    )
    return lgb.train(model_params("LightGBM", {**RECURSIVE_PARAMS, **(params or {})}), data, rounds)


def predict_recursive(features: DailyFeatures, model: lgb.Booster, rounds: int | None = None) -> np.ndarray:
    """Tebakan 16 hari (deret x hari) dalam satuan penjualan. Tiap tebakan menjadi riwayat hari berikutnya."""
    days = np.arange(features.start, features.start + config.HORIZON)
    effects, sales = features.recurring_effects(days), features.history
    for i, day in enumerate(days):
        today = {name: values[:, [i]] for name, values in effects.items()}
        matrix, _, level = features.build(sales, np.array([day]), today)
        guess = np.maximum(model.predict(matrix, num_iteration=rounds) + level[:, 0], 0)
        sales = np.column_stack([sales, guess.astype(np.float32)])
    return np.expm1(sales[:, features.start :])


def forecast_recursive(builder: FeatureBuilder, origin, rounds: int) -> np.ndarray:
    """Latih lalu prediksi 16 hari. Urutan baris sama dengan FeatureBuilder.build."""
    features = DailyFeatures(builder, origin)
    return predict_recursive(features, train_recursive(features, rounds)).ravel(order="F")


def validate_recursive(builder: FeatureBuilder, origin,
                       rounds: tuple[int, ...] = CANDIDATE_ROUNDS) -> pd.DataFrame:
    """RMSLE satu jendela untuk beberapa jumlah pohon, dari satu kali pelatihan."""
    features = DailyFeatures(builder, origin)
    model = train_recursive(features, max(rounds))
    actual = builder.panel.sales[:, features.start : features.start + config.HORIZON]
    scores = {count: rmsle(actual, predict_recursive(features, model, count)) for count in rounds}
    return pd.DataFrame({origin: scores}).rename_axis("setting")
