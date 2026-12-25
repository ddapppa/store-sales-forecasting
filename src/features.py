"""
Fitur untuk prakiraan 16 hari.

Istilah: "origin" = hari pertama yang diprediksi. Semua fitur riwayat dihitung
hanya dari hari SEBELUM origin. Yang boleh diambil dari hari depan hanya hal yang
memang sudah diketahui sebelumnya: kalender dan jadwal promosi.
"""

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src import config
from src.calendar_features import build_local_holiday_matrix, build_national_calendar
from src.calendar_ridge import LEVEL_HALF_LIFE, CalendarRidge
from src.data import SalesPanel

MEAN_WINDOWS = (3, 7, 14, 28, 56, 112)
WEEKDAY_WINDOWS = (4, 8)
MIN_HISTORY_DAYS = 364
CATEGORICAL_FEATURES = ["store_nbr", "family", "city", "state", "store_type", "cluster"]
CALENDAR_FEATURES = [
    "day_of_week", "day_of_month", "month", "is_holiday", "is_additional", "is_event",
    "is_makeup_workday", "days_to_holiday", "days_since_holiday", "is_payday",
    "days_to_payday", "days_since_payday",
]
ID_COLUMNS = ["origin", "date", "horizon", "sales", "weight"]

# Data latih: origin tiap 5 hari selama setahun terakhir, ditambah origin yang sangat
# baru. Bobot data berkurang separuh setiap 120 hari, supaya pola terbaru lebih berpengaruh.
TRAINING_ORIGINS, TRAINING_STEP = 73, 5
RECENT_OFFSETS = (3, 6, 9, 12, 15)
WEIGHT_HALF_LIFE_DAYS = 120
RECENT_LAGS = range(1, 15)
GROUP_WINDOWS = (7, 28)
# (nama, jenis kejadian, jumlah kejadian terakhir yang dirata-rata)
RECURRING_EFFECTS = (("payday_effect_6", "payday", 6), ("payday_effect_12", "payday", 12),
                     ("month_day_effect_3", "month_day", 3), ("month_day_effect_12", "month_day", 12))


def _nanmean(values: np.ndarray, axis: int) -> np.ndarray:
    """Rata-rata yang mengabaikan NaN, tanpa peringatan bila seluruhnya NaN."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(values, axis=axis)


def _group_mean(values: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Rata-rata per kelompok (misalnya per kategori) untuk tiap hari."""
    return np.stack([_nanmean(values[groups == g], axis=0) for g in range(groups.max() + 1)])


def _deviation_from_usual(log_sales: np.ndarray, weeks: int = 8) -> np.ndarray:
    """Selisih penjualan tiap hari dari rata-rata hari bernama sama di 8 minggu sebelumnya."""
    past = np.full((weeks, *log_sales.shape), np.nan, dtype=np.float32)
    for week in range(1, weeks + 1):
        past[week - 1, :, 7 * week :] = log_sales[:, : -7 * week]
    return (log_sales - _nanmean(past, axis=0)).astype(np.float32)


@dataclass
class FeatureBuilder:
    """Menyimpan panel dan tabel pendukung, lalu membuat fitur untuk origin mana pun."""

    panel: SalesPanel
    stores: pd.DataFrame
    holidays: pd.DataFrame
    transactions: pd.DataFrame
    oil: pd.DataFrame

    def __post_init__(self):
        panel = self.panel
        self.log_sales = np.log1p(panel.sales)
        self.calendar = build_national_calendar(panel.dates, self.holidays)
        self.local_holiday = (
            build_local_holiday_matrix(panel.dates, self.holidays, self.stores)
            .loc[panel.series["store_nbr"]].to_numpy()
        )
        sales_days = panel.dates[: panel.n_sales_days]
        self.log_transactions = np.log1p(
            self.transactions.pivot(index="store_nbr", columns="date", values="transactions")
            .reindex(index=panel.series["store_nbr"], columns=sales_days)
            .to_numpy(dtype=np.float32)
        )
        # ffill saja: mengisi dari hari berikutnya berarti memakai harga masa depan.
        self.oil_price = (
            self.oil.set_index("date")["dcoilwtico"].reindex(sales_days).ffill().to_numpy()
        )
        static = panel.series.merge(
            self.stores.rename(columns={"type": "store_type"}), on="store_nbr", how="left"
        )
        self.static = static[CATEGORICAL_FEATURES].apply(lambda column: column.astype("category"))

        recorded = self.log_sales[:, : panel.n_sales_days]
        self.log_promo = np.log1p(panel.promo).astype(np.float32)
        self.family_code = pd.factorize(panel.series["family"])[0]
        self.store_code = pd.factorize(panel.series["store_nbr"])[0]
        self.family_sales = _group_mean(recorded, self.family_code)
        self.store_sales = _group_mean(recorded, self.store_code)
        self.deviation = _deviation_from_usual(recorded)
        self.family_deviation = _group_mean(self.deviation, self.family_code)
        self.store_deviation = _group_mean(self.deviation, self.store_code)
        self.event_position = {
            "payday": self.calendar["days_since_payday"].to_numpy(),
            "month_day": self.calendar["day_of_month"].to_numpy(),
        }

        self.calendar_ridge = CalendarRidge(self)
        self._ridge_forecasts: dict[int, np.ndarray] = {}

    def ridge_forecast(self, start: int) -> np.ndarray:
        """Tebakan garis lurus 16 hari mulai hari ke-`start` (deret x hari). Dihitung sekali per hari awal."""
        if start not in self._ridge_forecasts:
            forecast = self.calendar_ridge.forecast(start)[LEVEL_HALF_LIFE]
            self._ridge_forecasts[start] = forecast.astype(np.float32)
        return self._ridge_forecasts[start]

    def build(self, origin, horizon: int = config.HORIZON) -> pd.DataFrame:
        """Satu baris per toko x kategori x hari. Kolom sales NaN bila belum terjadi."""
        panel, start = self.panel, self.panel.position(origin)
        if not MIN_HISTORY_DAYS <= start <= panel.n_sales_days:
            raise ValueError(f"Origin {origin} di luar rentang yang punya cukup riwayat.")
        if start + horizon > len(panel.dates):
            raise ValueError("Jadwal promosi tidak mencakup seluruh hari yang diprediksi.")

        history = self.log_sales[:, :start]
        per_series = self._series_features(history, start, horizon)
        frames = [
            self._day_features(history, per_series, start, step) for step in range(horizon)
        ]
        return pd.concat(frames, ignore_index=True)

    def _series_features(self, history: np.ndarray, start: int, horizon: int) -> pd.DataFrame:
        """Fitur yang nilainya sama untuk seluruh 16 hari."""
        features = self.static.copy()
        for window in MEAN_WINDOWS:
            features[f"sales_mean_{window}"] = _nanmean(history[:, -window:], axis=1)
        features["sales_trend"] = features["sales_mean_7"] - features["sales_mean_28"]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            features["sales_std_28"] = np.nanstd(history[:, -28:], axis=1)
            features["sales_median_28"] = np.nanmedian(history[:, -28:], axis=1)
        features["zero_share_28"] = (history[:, -28:] == 0).mean(axis=1)
        for lag in RECENT_LAGS:
            features[f"sales_lag_{lag}"] = history[:, -lag]
        for window in GROUP_WINDOWS:
            days = slice(start - window, start)
            features[f"family_mean_{window}"] = _nanmean(self.family_sales[:, days], 1)[self.family_code]
            features[f"store_mean_{window}"] = _nanmean(self.store_sales[:, days], 1)[self.store_code]
        features["deviation_mean_7"] = _nanmean(self.deviation[:, start - 7 : start], axis=1)
        sold = history[:, -60:] > 0
        features["days_since_sale"] = np.where(
            sold.any(axis=1), np.argmax(sold[:, ::-1], axis=1), 60
        )

        promo_past = self.panel.promo[:, :start]
        promo_plan = self.panel.promo[:, start : start + horizon]
        features["promo_mean_past_14"] = np.log1p(promo_past[:, -14:].mean(axis=1))
        features["promo_mean_plan"] = np.log1p(promo_plan.mean(axis=1))

        features["transactions_mean_28"] = _nanmean(
            self.log_transactions[:, start - 28 : start], axis=1
        )
        recent_oil = self.oil_price[start - 90 : start]
        features["oil_vs_90d"] = recent_oil[-1] / np.nanmean(recent_oil) - 1
        return features

    def _day_features(
        self, history: np.ndarray, per_series: pd.DataFrame, start: int, step: int
    ) -> pd.DataFrame:
        """Tambahkan fitur khusus satu hari target."""
        panel, target = self.panel, start + step
        frame = per_series.copy()
        frame["horizon"] = step + 1
        # Tebakan garis lurus dari penjualan sebelum origin, sebagai titik tolak bagi model lain.
        frame["ridge_forecast"] = self.ridge_forecast(start)[:, step]
        frame["ridge_vs_mean"] = frame["ridge_forecast"] - frame["sales_mean_28"]

        # Hari yang sama di minggu-minggu sebelum origin (Senin dibandingkan Senin).
        latest_same_weekday = start - 7 + step % 7
        for weeks in WEEKDAY_WINDOWS:
            positions = latest_same_weekday - 7 * np.arange(weeks)
            frame[f"weekday_mean_{weeks}w"] = _nanmean(history[:, positions], axis=1)
        frame["weekday_last"] = history[:, latest_same_weekday]
        # 364 hari = tepat 52 minggu, jadi nama harinya sama.
        year_ago = target - 364
        frame["sales_year_ago"] = history[:, year_ago]
        frame["sales_year_ago_week"] = _nanmean(
            history[:, max(year_ago - 3, 0) : year_ago + 4], axis=1
        )

        frame["weekday_2w_ago"] = history[:, latest_same_weekday - 7]
        frame["weekday_3w_ago"] = history[:, latest_same_weekday - 14]

        # Seberapa berbeda penjualan pada posisi gajian (atau tanggal) yang sama sebelumnya?
        for name, event, count in RECURRING_EFFECTS:
            position = self.event_position[event]
            days = np.flatnonzero(position[:start] == position[target])[-count:]
            frame[name] = _nanmean(self.deviation[:, days], axis=1)
            frame[f"{name}_family"] = _nanmean(self.family_deviation[:, days], 1)[self.family_code]
            frame[f"{name}_store"] = _nanmean(self.store_deviation[:, days], 1)[self.store_code]
        frame["family_effect_year_ago"] = _nanmean(
            self.family_deviation[:, max(year_ago - 1, 0) : year_ago + 2], axis=1
        )[self.family_code]
        # Apakah hari pembanding di minggu lalu juga dekat gajian?
        frame["last_week_days_since_payday"] = self.event_position["payday"][latest_same_weekday]

        frame["promo_today"] = self.log_promo[:, target]
        frame["promo_yesterday"] = self.log_promo[:, target - 1]
        frame["promo_tomorrow"] = self.log_promo[:, min(target + 1, start + config.HORIZON - 1)]
        frame["promo_weekday_last"] = self.log_promo[:, latest_same_weekday]
        frame["promo_weekday_mean_4w"] = self.log_promo[
            :, latest_same_weekday - 7 * np.arange(4)
        ].mean(axis=1)
        frame["promo_vs_usual"] = frame["promo_today"] - frame["promo_weekday_mean_4w"]
        frame["is_local_holiday"] = self.local_holiday[:, target]
        for column in CALENDAR_FEATURES:
            frame[column] = self.calendar[column].iat[target]

        frame["origin"] = panel.dates[start]
        frame["date"] = panel.dates[target]
        frame["sales"] = panel.sales[:, target] if target < panel.n_sales_days else np.nan
        # float32 menghemat separuh memori tanpa mengubah hasil secara berarti.
        wide = frame.select_dtypes("float64").columns.difference(["sales"])
        return frame.astype({column: np.float32 for column in wide})

    def build_training_set(self, origin, n_origins: int = TRAINING_ORIGINS,
                           step: int = TRAINING_STEP) -> pd.DataFrame:
        """
        Data latih untuk memprediksi mulai `origin`: tiru situasi prakiraan di banyak
        origin yang lebih lama. Origin yang kurang dari 16 hari sebelumnya ikut dipakai,
        tetapi hanya hari target yang sudah lewat, sehingga tidak ada kebocoran.
        """
        origin = pd.Timestamp(origin)
        offsets = [config.HORIZON + step * i for i in range(n_origins)] + list(RECENT_OFFSETS)
        candidates = [origin - pd.Timedelta(days=offset) for offset in offsets]
        valid = [day for day in candidates if self.panel.position(day) >= MIN_HISTORY_DAYS]
        if not valid:
            raise ValueError(f"Tidak ada cukup riwayat sebelum {origin} untuk data latih.")
        frames = (self.build(day) for day in valid)
        rows = pd.concat([frame[frame["date"] < origin] for frame in frames], ignore_index=True)
        rows["weight"] = np.float32(0.5) ** ((origin - rows["origin"]).dt.days / WEIGHT_HALF_LIFE_DAYS)
        in_earthquake = rows["date"].between(config.EARTHQUAKE_START, config.EARTHQUAKE_END)
        # Hampir semua toko tutup pada 1 Januari. Bila ikut dilatih, model menyimpulkan
        # "hari libur = penjualan nol" dan prediksi hari libur lain menjadi terlalu rendah.
        new_year = (rows["date"].dt.month == 1) & (rows["date"].dt.day == 1)
        return rows[rows["sales"].notna() & ~in_earthquake & ~new_year].reset_index(drop=True)


def feature_columns(frame: pd.DataFrame) -> list[str]:
    """Kolom masukan model. `horizon` ikut dipakai; tanggal dan target tidak."""
    return [c for c in frame.columns if c not in ID_COLUMNS or c == "horizon"]
