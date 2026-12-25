"""Alat hitung bersama untuk fitur riwayat: rata-rata jendela waktu dan rata-rata kelompok."""

import numpy as np
import pandas as pd


def fill_closed_days(log_sales: np.ndarray, dates: pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray]:
    """
    Isi hari tutup dengan penjualan seminggu sebelumnya: 25 Desember (tidak tercatat) dan
    1 Januari (hampir semua toko tutup). Tanpa ini, hari-hari sesudahnya mengira penjualan
    anjlok. Hasil: (matriks terisi, tanda hari yang diisi).
    """
    dates = dates[: log_sales.shape[1]]
    closed = np.isnan(log_sales) | ((dates.month == 1) & (dates.day == 1))
    filled = log_sales.copy()
    for day in np.flatnonzero(closed.any(axis=0)):
        week_before = filled[:, day - 7] if day >= 7 else 0
        filled[:, day] = np.where(closed[:, day], week_before, filled[:, day])
    return filled, closed


def running_total(values: np.ndarray) -> np.ndarray:
    """Jumlah berjalan: rata-rata jendela mana pun cukup satu pengurangan."""
    return np.concatenate(
        [np.zeros((len(values), 1)), np.cumsum(values, axis=1, dtype=np.float64)], axis=1
    )


def window_mean(total: np.ndarray, end, days: int) -> np.ndarray:
    """Rata-rata `days` hari sebelum tiap hari pada `end` (hari `end` sendiri tidak ikut)."""
    end = np.asarray(end)
    return (total[:, end] - total[:, np.maximum(end - days, 0)]) / days


def group_mean(values: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Rata-rata per kelompok untuk tiap hari (baris = kelompok)."""
    totals = np.zeros((groups.max() + 1, values.shape[1]))
    np.add.at(totals, groups, values)
    return totals / np.bincount(groups)[:, None]
