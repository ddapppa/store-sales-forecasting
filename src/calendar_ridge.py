"""
Garis lurus per kategori: tingkat penjualan terbaru + efek kalender dan promosi.

Penjualan (skala log) dipecah menjadi dua bagian:
- tingkat : rata-rata terbaru tiap toko x kategori; hari yang lebih baru lebih berpengaruh
- efek    : naik turunnya karena nama hari, tanggal, gajian, hari libur, dan promosi

Efek dipelajari terpisah untuk tiap kategori dari dua tahun terakhir, setelah perubahan
jangka panjangnya dibuang. Kebiasaan hari tiap toko ditarik mendekati kebiasaan
kategorinya, supaya toko yang datanya berisik tidak menghafal kebetulan.

Seluruh kategori dihitung sekaligus dengan operasi matriks, sehingga satu prakiraan 16
hari selesai kurang dari satu detik. Karena secepat itu, hasilnya bisa dipakai dua kali:
sebagai model tersendiri dan sebagai fitur untuk model pohon.
"""

import numpy as np
from scipy import sparse

from src import config

HISTORY_DAYS, EFFECT_HALF_LIFE = 728, 240
# Dalam 10 hari, pengaruh sebuah hari terhadap tingkat penjualan tinggal separuh.
LEVEL_DAYS, LEVEL_HALF_LIFE = 56, 10
SMOOTHING_DAYS = 28
# Seberapa kuat tiap kelompok efek ditahan mendekati nol.
PENALTY = {"store_weekday": 3.0, "weekday": 1.0, "day_of_month": 20.0, "calendar": 20.0}
PROMO_PENALTY = 5.0
# Kejadian yang melenceng lebih dari ini (skala log) dipotong, supaya satu hari aneh tidak menggeser efek.
MAX_SURPRISE = 0.5
HOLIDAY_FLAGS = ("is_holiday", "is_additional", "is_event", "is_makeup_workday")


def _smooth(values: np.ndarray, radius: int = SMOOTHING_DAYS) -> np.ndarray:
    """Rata-rata hari-hari di sekitarnya (NaN diabaikan) = tingkat jangka panjang."""
    def running(array: np.ndarray) -> np.ndarray:
        return np.concatenate([np.zeros((len(array), 1)), np.cumsum(array, axis=1)], axis=1)

    known, days = ~np.isnan(values), np.arange(values.shape[1])
    first, last = np.maximum(days - radius, 0), np.minimum(days + radius + 1, len(days))
    total, count = running(np.where(known, values, 0)), running(known.astype(float))
    return (total[:, last] - total[:, first]) / np.maximum(count[:, last] - count[:, first], 1)


def _one_hot(codes: np.ndarray, size: int) -> sparse.csr_matrix:
    rows = np.arange(len(codes))
    return sparse.csr_matrix((np.ones(len(codes)), (rows, codes)), shape=(len(codes), size))


class CalendarRidge:
    """Dibuat sekali dari FeatureBuilder, lalu bisa memprediksi dari hari mana pun."""

    def __init__(self, builder):
        self.calendar = builder.calendar
        # Deret diurutkan menurut kategori lalu toko, supaya bisa dilipat menjadi kategori x (toko x hari).
        self.order = np.lexsort((builder.store_code, builder.family_code))
        self.n_stores, self.n_families = builder.store_code.max() + 1, builder.family_code.max() + 1
        self.local_holiday = builder.local_holiday[self.order[: self.n_stores]]
        self.promo = builder.log_promo[self.order].astype(float)
        self.sales = builder.log_sales[self.order].astype(float)
        # 1 Januari hampir semua toko tutup; nol sebelum penjualan pertama bukan permintaan.
        month, day = (self.calendar[name].to_numpy()[: self.sales.shape[1]] for name in ("month", "day_of_month"))
        self.sales[:, (month == 1) & (day == 1)] = np.nan
        self.sales[np.nancumsum(self.sales, axis=1) == 0] = np.nan

    def _effect_table(self, days: np.ndarray) -> tuple[sparse.csr_matrix, np.ndarray]:
        """Baris: semua hari toko pertama, lalu toko kedua, dst. Hasil: (tabel, penahan tiap kolom)."""
        calendar = self.calendar.iloc[days]
        flags = [calendar["days_since_payday"] == day for day in range(6)]
        flags += [calendar["days_to_payday"] == day for day in (1, 2)]
        flags += [calendar[name] for name in HOLIDAY_FLAGS]
        flags += [calendar["days_to_holiday"] == day for day in (1, 2)]
        flags += [calendar["days_since_holiday"] == 1]
        flags = np.tile(np.column_stack(flags).astype(float), (self.n_stores, 1))

        store = np.repeat(np.arange(self.n_stores), len(days))
        weekday = np.tile(calendar["day_of_week"].to_numpy(int), self.n_stores)
        day_of_month = np.tile(calendar["day_of_month"].to_numpy(int) - 1, self.n_stores)
        blocks = {
            "store_weekday": _one_hot(store * 7 + weekday, self.n_stores * 7),
            "weekday": _one_hot(weekday, 7),
            "day_of_month": _one_hot(day_of_month, 31),
            "calendar": sparse.csr_matrix(np.column_stack([flags, self.local_holiday[:, days].ravel()])),
        }
        penalty = np.concatenate([np.full(block.shape[1], PENALTY[name]) for name, block in blocks.items()])
        return sparse.hstack(list(blocks.values()), format="csr"), penalty

    def _learn_effects(self, table, penalty, change, promo_change, weight) -> tuple[np.ndarray, np.ndarray]:
        """
        Regresi ridge untuk semua kategori sekaligus. Kolom kalendernya sama bagi semua kategori,
        jadi cukup sekali dibalik; kolom promosi, yang berbeda-beda, ditambahkan belakangan.
        Hasil: (efek kalender: kolom x kategori, efek promosi per kategori).
        """
        weighted = table.multiply(weight[:, None]).T.tocsr()
        inverse = np.linalg.inv((weighted @ table).toarray() + np.diag(penalty))
        shared = weighted @ promo_change
        overlap = inverse @ shared
        own = (promo_change**2 * weight[:, None]).sum(axis=0) + PROMO_PENALTY - (shared * overlap).sum(axis=0)
        target = change
        for _ in range(3):
            calendar_only = weighted @ target
            promo_only = (promo_change * target * weight[:, None]).sum(axis=0)
            promo_effect = (promo_only - (overlap * calendar_only).sum(axis=0)) / own
            calendar_effect = inverse @ calendar_only - overlap * promo_effect
            fitted = table @ calendar_effect + promo_change * promo_effect
            target = fitted + np.clip(change - fitted, -MAX_SURPRISE, MAX_SURPRISE)
        return calendar_effect, promo_effect

    def forecast(self, start: int, half_lives: tuple[float, ...] = (LEVEL_HALF_LIFE,)) -> dict[float, np.ndarray]:
        """
        Prediksi 16 hari (skala log) dari penjualan sebelum hari ke-`start`, untuk tiap half_life.
        Hasil: matriks deret x hari, urutan deret sama dengan panel.
        """
        past = np.arange(max(start - HISTORY_DAYS, 0), start)
        ahead, age = np.arange(start, start + config.HORIZON), start - past
        (table, penalty), (table_ahead, _) = self._effect_table(past), self._effect_table(ahead)
        sales, promo = self.sales[:, past], self.promo[:, past]
        known = ~np.isnan(sales)

        def by_family(values: np.ndarray) -> np.ndarray:
            return values.reshape(self.n_families, -1).T

        def by_series(values: np.ndarray) -> np.ndarray:
            return values.T.reshape(len(sales), -1)

        calendar_effect, promo_effect = self._learn_effects(
            table, penalty, by_family(np.where(known, sales - _smooth(sales), 0)),
            by_family(promo - _smooth(promo)), np.tile(0.5 ** (age / EFFECT_HALF_LIFE), self.n_stores),
        )
        promo_effect = np.repeat(promo_effect, self.n_stores)[:, None]
        without_effects = np.nan_to_num(sales) - by_series(table @ calendar_effect) - promo_effect * promo
        effect_ahead = by_series(table_ahead @ calendar_effect) + promo_effect * self.promo[:, ahead]
        forecasts = {}
        for half_life in half_lives:
            recent = known * 0.5 ** (age / half_life) * (age <= LEVEL_DAYS)
            level = (without_effects * recent).sum(axis=1) / np.maximum(recent.sum(axis=1), 1e-9)
            forecasts[half_life] = np.empty_like(effect_ahead)
            forecasts[half_life][self.order] = np.maximum(level[:, None] + effect_ahead, 0)
        return forecasts
