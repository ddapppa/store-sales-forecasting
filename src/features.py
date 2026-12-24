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
ID_COLUMNS = ["origin", "date", "horizon", "sales"]


def _nanmean(values: np.ndarray, axis: int) -> np.ndarray:
    """Rata-rata yang mengabaikan NaN, tanpa peringatan bila seluruhnya NaN."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(values, axis=axis)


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
        features["zero_share_28"] = (history[:, -28:] == 0).mean(axis=1)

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

        frame["promo_today"] = np.log1p(panel.promo[:, target])
        frame["is_local_holiday"] = self.local_holiday[:, target]
        for column in CALENDAR_FEATURES:
            frame[column] = self.calendar[column].iat[target]

        frame["origin"] = panel.dates[start]
        frame["date"] = panel.dates[target]
        frame["sales"] = panel.sales[:, target] if target < panel.n_sales_days else np.nan
        return frame

    def build_training_set(self, origin, n_origins: int = 50, step: int = 6) -> pd.DataFrame:
        """
        Data latih untuk memprediksi mulai `origin`: tiru situasi prakiraan di banyak
        origin yang lebih lama. Origin terbaru = origin - HORIZON, sehingga hari target
        terakhirnya tepat sehari sebelum `origin`.
        """
        latest = pd.Timestamp(origin) - pd.Timedelta(days=config.HORIZON)
        candidates = [latest - pd.Timedelta(days=step * i) for i in range(n_origins)]
        valid = [day for day in candidates if self.panel.position(day) >= MIN_HISTORY_DAYS]
        if not valid:
            raise ValueError(f"Tidak ada cukup riwayat sebelum {origin} untuk data latih.")
        rows = pd.concat([self.build(day) for day in valid], ignore_index=True)
        in_earthquake = rows["date"].between(config.EARTHQUAKE_START, config.EARTHQUAKE_END)
        # Hampir semua toko tutup pada 1 Januari. Bila ikut dilatih, model menyimpulkan
        # "hari libur = penjualan nol" dan prediksi hari libur lain menjadi terlalu rendah.
        new_year = (rows["date"].dt.month == 1) & (rows["date"].dt.day == 1)
        return rows[rows["sales"].notna() & ~in_earthquake & ~new_year].reset_index(drop=True)


def feature_columns(frame: pd.DataFrame) -> list[str]:
    """Kolom masukan model. `horizon` ikut dipakai; tanggal dan target tidak."""
    return [c for c in frame.columns if c not in ID_COLUMNS or c == "horizon"]
