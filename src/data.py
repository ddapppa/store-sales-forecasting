"""Memuat data mentah Kaggle dan menyusunnya menjadi panel penjualan."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src import config


def load_raw_tables(raw_dir: Path = config.RAW_DATA_DIR) -> dict[str, pd.DataFrame]:
    """Baca keenam CSV Kaggle. Kunci dict = nama file tanpa .csv."""
    raw_dir = Path(raw_dir)
    missing = [name for name in config.RAW_FILES if not (raw_dir / name).exists()]
    if missing:
        raise FileNotFoundError(
            f"File belum ada di {raw_dir}: {', '.join(missing)}. "
            "Unduh dari https://www.kaggle.com/competitions/"
            "store-sales-time-series-forecasting/data"
        )
    tables = {}
    for name in config.RAW_FILES:
        header = pd.read_csv(raw_dir / name, nrows=0).columns
        tables[name.removesuffix(".csv")] = pd.read_csv(
            raw_dir / name, parse_dates=["date"] if "date" in header else None
        )
    return tables


@dataclass
class SalesPanel:
    """
    Penjualan dalam bentuk matriks: baris = pasangan toko x kategori, kolom = hari.

    sales : penjualan asli; NaN berarti tidak ada catatan (misalnya 25 Desember).
    promo : jumlah produk yang dipromosikan. Boleh lebih panjang dari sales,
            karena jadwal promosi hari depan sudah diketahui.
    """

    series: pd.DataFrame
    dates: pd.DatetimeIndex
    sales: np.ndarray
    promo: np.ndarray

    def position(self, date) -> int:
        """Nomor kolom untuk sebuah tanggal."""
        return int((pd.Timestamp(date) - self.dates[0]).days)

    @property
    def n_sales_days(self) -> int:
        return self.sales.shape[1]


def build_panel(train: pd.DataFrame, test: pd.DataFrame | None = None) -> SalesPanel:
    """Susun tabel panjang Kaggle menjadi SalesPanel dengan tanggal tanpa bolong."""
    keys = ["store_nbr", "family"]
    sales_days = pd.date_range(train["date"].min(), train["date"].max())
    last_day = sales_days[-1] if test is None else test["date"].max()
    all_days = pd.date_range(sales_days[0], last_day)

    sales = train.pivot(index=keys, columns="date", values="sales").reindex(columns=sales_days)
    promo_source = train if test is None else pd.concat([train, test], ignore_index=True)
    promo = (
        promo_source.pivot(index=keys, columns="date", values="onpromotion")
        .reindex(index=sales.index, columns=all_days)
        .fillna(0)
    )
    return SalesPanel(
        series=sales.index.to_frame(index=False),
        dates=all_days,
        sales=sales.to_numpy(dtype=np.float32),
        promo=promo.to_numpy(dtype=np.float32),
    )


def stable_start(daily_total: pd.Series, threshold: float = 0.2) -> pd.Timestamp:
    """
    Tanggal mulai pencatatan yang stabil untuk satu kategori.

    Sebelum pertengahan 2015 beberapa kategori (misalnya PRODUCE) hampir tidak
    tercatat, lalu melonjak ribuan kali lipat. Itu perubahan pencatatan, bukan pola
    belanja. Aturannya: mulai setelah hari terakhir ketika median 28 hari masih di
    bawah 20% median setahun terakhir. Hanya memakai data pada deret yang diberikan.
    """
    typical = daily_total.iloc[-365:].median()
    level = daily_total.rolling(28, min_periods=1).median()
    too_low = level.index[level < threshold * typical]
    if len(too_low) == 0:
        return daily_total.index[0]
    after = daily_total.index[daily_total.index > too_low[-1]]
    return after[0] if len(after) else daily_total.index[0]


def not_sold_days(daily_total: pd.Series, min_level: float = 100.0) -> pd.Series:
    """
    Tandai hari ketika sebuah kategori praktis tidak dijual di seluruh toko.

    Contoh: LIQUOR,WINE,BEER bernilai nol setiap Minggu sampai Mei 2016. Itu bukan
    turunnya minat belanja. Kategori yang memang jarang laku (median < min_level)
    dilewati, karena nol di sana adalah hal biasa.
    """
    typical = daily_total.rolling(28, min_periods=5).median()
    return (typical >= min_level) & (daily_total < 0.05 * typical)
