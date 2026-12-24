"""Tebakan sederhana yang harus dikalahkan model."""

import warnings

import numpy as np

from src import config
from src.data import SalesPanel


def seasonal_naive(panel: SalesPanel, origin, horizon: int = config.HORIZON) -> np.ndarray:
    """
    'Sama seperti minggu lalu'. Mulai hari ke-8, minggu sebelumnya pun belum terjadi,
    sehingga yang diulang adalah minggu terakhir yang benar-benar diketahui.
    Hasil: matriks toko-kategori x hari.
    """
    return weekday_average(panel, origin, weeks=1, horizon=horizon)


def weekday_average(
    panel: SalesPanel, origin, weeks: int = 4, horizon: int = config.HORIZON
) -> np.ndarray:
    """Rata-rata hari yang sama selama beberapa minggu terakhir. Baseline yang lebih kuat."""
    start = panel.position(origin)
    columns = []
    for step in range(horizon):
        positions = start - 7 + step % 7 - 7 * np.arange(weeks)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            columns.append(np.nanmean(panel.sales[:, positions], axis=1))
    return np.nan_to_num(np.column_stack(columns))
