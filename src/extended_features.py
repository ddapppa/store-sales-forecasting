"""
Fitur tambahan untuk model per kategori. Tiap kategori hanya punya 54 deret, sehingga
model kecil itu terbantu oleh informasi yang sudah diringkas:

- toko sejenis : penjualan kategori yang sama di toko setipe, seprovinsi, dan seklaster
- keranjang    : promosi kategori lain di toko yang sama
- riwayat jauh : rata-rata setengah tahun sampai setahun
- tahun lalu   : naik turunnya penjualan pada minggu yang sama setahun dan dua tahun lalu

Aturan sama dengan features.py: penjualan hanya dari hari sebelum origin.
"""

import numpy as np
import pandas as pd

from src.windows import fill_closed_days, group_mean, running_total, window_mean

PEER_GROUPS = ("store_type", "state", "cluster")
# Awalan nama kolom, supaya mudah dipisahkan dari fitur dasar.
PREFIX = "ext_"


class ExtendedFeatures:
    """Hitung sekali jumlah berjalannya, lalu buat fitur untuk origin mana pun."""

    def __init__(self, builder):
        self.family, self.store = builder.family_code, builder.store_code
        self.sales, _ = fill_closed_days(builder.log_sales, builder.panel.dates)
        self.total, self.zeros = running_total(self.sales), running_total(self.sales <= 0)
        self.family_total = running_total(group_mean(self.sales, self.family))
        self.promo = builder.log_promo
        self.store_promo, self.family_promo = group_mean(self.promo, self.store), group_mean(self.promo, self.family)
        self.peers = {}
        for column in PEER_GROUPS:
            # Kelompok = kategori yang sama di toko dengan ciri yang sama.
            code = builder.static.groupby([column, "family"], observed=True).ngroup().to_numpy()
            sales = group_mean(self.sales, code)
            self.peers[column] = (code, sales, running_total(sales))

    def build(self, start: int, horizon: int) -> pd.DataFrame:
        """Baris berurutan seperti FeatureBuilder.build: seluruh deret untuk hari 1, lalu hari 2, dst."""
        days = np.arange(start, start + horizon)
        # Hari bernama sama yang terakhir diketahui sebelum origin.
        same_weekday = start - 7 + (days - start) % 7
        def weekday_mean(values: np.ndarray, weeks: int) -> np.ndarray:
            return np.mean([values[:, same_weekday - 7 * week] for week in range(weeks)], axis=0)

        level = window_mean(self.total, [start], 28)
        shape, columns = (len(level), horizon), {}

        for window in (182, 364):
            columns[f"long_mean_{window}"] = window_mean(self.total, [start], window) - level
        for weeks in (13, 26):
            columns[f"long_weekday_mean_{weeks}w"] = weekday_mean(self.sales, weeks) - level
        for window in (7, 91, 364):
            columns[f"long_zero_share_{window}"] = window_mean(self.zeros, [start], window)

        for years in (1, 2):
            back = 364 * years
            for radius in (3, 10):
                name, width = f"{years}y_ago_{radius}d", 2 * radius + 1
                if start - back - 28 < 0:
                    columns[f"sales_{name}"] = columns[f"family_{name}"] = np.full((1, 1), np.nan)
                    continue
                around, before = days - back + radius + 1, [start - back]
                for source, total in (("sales", self.total), ("family", self.family_total)):
                    change = window_mean(total, around, width) - window_mean(total, before, 28)
                    columns[f"{source}_{name}"] = change if source == "sales" else change[self.family]

        for name, (code, sales, total) in self.peers.items():
            peer_level = window_mean(total, [start], 28)
            columns[f"peer_{name}_level"] = peer_level[code] - level
            columns[f"peer_{name}_trend"] = (window_mean(total, [start], 7) - peer_level)[code]
            columns[f"peer_{name}_weekday"] = (weekday_mean(sales, 8) - peer_level)[code]

        store_promo, family_promo = self.store_promo[:, days], self.family_promo[:, days]
        columns["basket_promo"] = store_promo[self.store]
        columns["basket_promo_vs_usual"] = (store_promo - weekday_mean(self.store_promo, 4))[self.store]
        columns["basket_promo_vs_stores"] = (store_promo - store_promo.mean(axis=0))[self.store]
        columns["family_promo"] = family_promo[self.family]
        columns["family_promo_vs_usual"] = (family_promo - weekday_mean(self.family_promo, 4))[self.family]
        return pd.DataFrame({
            PREFIX + name: np.broadcast_to(values, shape).ravel(order="F").astype(np.float32)
            for name, values in columns.items()
        })
