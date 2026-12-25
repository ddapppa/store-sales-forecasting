"""
Jaringan saraf kecil: satu contoh = satu toko pada satu hari, dan ke-33 kategorinya ditebak bersama.

Dengan begitu tebakan satu kategori ikut melihat keadaan kategori lain di toko yang sama, sesuatu yang
tidak dilihat model pohon. Jaringan mengeluarkan dua angka per kategori, yaitu peluang ada penjualan dan
besarnya bila ada, karena banyak kategori sering tidak laku sama sekali. Hasil kalinya adalah prediksi
penjualan dalam skala log.

Gagasan contoh per toko dan dua keluaran itu berasal dari Rouaa Naim, "Store Sales - Neural Demand
Forecasts" (Kaggle). Jaringannya kecil: satu latihan sekitar 45 detik di GPU atau 1,5 menit di prosesor.
"""

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional

from src import config
from src.features import FeatureBuilder
from src.modeling.tabular_models import use_gpu

NEURAL_MODEL = "Jaringan saraf"
# Hasil jaringan sedikit bergantung pada titik awal acaknya, jadi beberapa latihan dirata-ratakan.
SEEDS = (1, 2)
STEPS, STORE_DAYS_PER_STEP, LEARNING_RATE, WEIGHT_DECAY = 4200, 80, 1.8e-3, 5e-3
# Hampir separuh contoh diambil dari 290 hari terakhir, sisanya dari 1.000 hari terakhir.
RECENT_DAYS, TRAINING_DAYS, RECENT_SHARE = 290, 1000, 0.48
# Setahun ke belakang harus sudah tersedia untuk fitur "periode yang sama tahun lalu".
FIRST_TARGET_DAY = 380


class RunningTotal:
    """Jumlah berjalan hari x toko x kategori, supaya rata-rata jendela apa pun cukup satu pengurangan."""

    def __init__(self, values: np.ndarray, step: int = 1):
        # step=7: hanya hari yang sama dalam pekan yang dijumlahkan.
        self.step, self.total = step, np.zeros((len(values) + step, *values.shape[1:]))
        for offset in range(step):
            self.total[step + offset :: step] = np.cumsum(values[offset::step], axis=0, dtype=float)

    def window(self, end: np.ndarray, length: int, store: np.ndarray) -> np.ndarray:
        """Jumlah `length` titik terakhir sebelum hari `end`."""
        end = np.maximum(end, 0)
        start = np.maximum(end - self.step * length, end % self.step)
        return self.total[end, store] - self.total[start, store]


class StoreDays:
    """Membuat contoh latihan dan masukan prediksi dari penjualan sebelum `origin`."""

    def __init__(self, builder: FeatureBuilder, origin):
        self.start = builder.panel.position(origin)
        self.store, self.family = builder.store_code.astype(int), builder.family_code.astype(int)
        self.n_stores, self.n_families = self.store.max() + 1, self.family.max() + 1
        days = self.start + config.HORIZON
        sales = self._cube(builder.panel.sales[:, : self.start])
        self.promo = np.log1p(self._cube(np.nan_to_num(builder.panel.promo[:, :days])))
        # Toko yang tutup seharian tidak memberi tahu apa pun tentang permintaan.
        opened = np.nansum(sales, axis=2, keepdims=True) > 0
        self.seen = np.isfinite(sales) & opened
        self.log = np.where(self.seen, np.log1p(np.nan_to_num(sales)), 0)
        self.store_type = np.empty(self.n_stores, dtype=int)
        self.store_type[self.store] = builder.static["store_type"].cat.codes
        self.local_holiday = np.zeros((days, self.n_stores), dtype=np.float32)
        self.local_holiday[:, self.store] = builder.local_holiday[:, :days].T
        self._sum_history()
        self._read_calendar(builder.calendar.iloc[:days], builder.panel.dates[:days])

    def _cube(self, series_by_day: np.ndarray) -> np.ndarray:
        """Matriks deret x hari -> hari x toko x kategori."""
        cube = np.full((series_by_day.shape[1], self.n_stores, self.n_families), np.nan, dtype=np.float32)
        cube[:, self.store, self.family] = series_by_day.T
        return cube

    def _sum_history(self) -> None:
        promo = self.promo[: self.start]
        on_promo = (promo > 0) & self.seen
        daily = {
            "log": self.log, "seen": self.seen, "sold": self.log > 0, "promo": promo * self.seen,
            "square": self.log**2, "on_promo": on_promo, "log_on_promo": self.log * on_promo,
            "log_x_promo": self.log * promo, "promo_square": promo**2 * self.seen,
        }
        # Rata-rata seluruh toko, dan rata-rata toko yang tipenya sama.
        for name, groups in (("chain", np.zeros_like(self.store_type)), ("type", self.store_type)):
            average = np.empty_like(self.log)
            for group in np.unique(groups):
                members = groups == group
                count = np.maximum(self.seen[:, members].sum(axis=1, keepdims=True), 1)
                average[:, members] = self.log[:, members].sum(axis=1, keepdims=True) / count
            daily[name] = average
        self.daily = {name: RunningTotal(values) for name, values in daily.items()}
        self.weekly = {name: RunningTotal(daily[name], step=7)
                       for name in ("log", "seen", "sold", "promo", "chain", "type")}

    def _read_calendar(self, calendar: pd.DataFrame, dates: pd.DatetimeIndex) -> None:
        day = calendar["day_of_month"].to_numpy(float)
        year_angle = 2 * np.pi * (dates.day_of_year.to_numpy() - 1) / 365.25
        payday_angle = 2 * np.pi * np.where(day < 16, day - 1, day - 16) / 15
        waves = [wave(k * angle) for angle, count in ((year_angle, 4), (payday_angle, 2))
                 for k in range(1, count + 1) for wave in (np.sin, np.cos)]
        flags = [calendar[name] for name in
                 ("is_holiday", "is_additional", "is_event", "is_makeup_workday", "is_payday")]
        flags += [calendar["days_to_holiday"] == 1, calendar["days_since_holiday"] == 1]
        flags += [calendar["days_since_payday"] <= 3, calendar["days_to_payday"] <= 2]
        distance = [np.minimum(calendar[name], 8) / 8 for name in ("days_since_payday", "days_to_payday")]
        self.calendar = np.column_stack([day / 31, *waves, *flags, *distance]).astype(np.float32)
        self.weekday = calendar["day_of_week"].to_numpy(int)
        self.month = calendar["month"].to_numpy(int) - 1

    def features(self, origin: np.ndarray, target: np.ndarray, store: np.ndarray) -> tuple[torch.Tensor, ...]:
        """
        Masukan untuk menebak hari `target` dari hari `origin`. Ringkasan penjualan selalu berakhir sebelum
        `origin`; yang boleh melewatinya hanya jadwal promosi dan kalender.
        """
        same_weekday = origin + (target - origin) % 7

        def mean(name: str, end: np.ndarray, days: int) -> np.ndarray:
            count = self.daily["seen"].window(end, days, store)
            return self.daily[name].window(end, days, store) / np.maximum(count, 1)

        def weekly_mean(name: str, weeks: int) -> np.ndarray:
            count = self.weekly["seen"].window(same_weekday, weeks, store)
            return self.weekly[name].window(same_weekday, weeks, store) / np.maximum(count, 1)

        level, promo = mean("log", origin, 28), self.promo[target, store]
        chain_promo, usual_promo = self.promo[target].mean(axis=1), mean("promo", origin, 28)
        # Empat kolom pertama juga menjadi ringkasan keadaan toko (lihat StoreNetwork.SIGNALS).
        columns = [level, mean("log", origin, 7) - level, weekly_mean("log", 8) - level, promo]
        # Tingkat dan tren penjualan
        columns += [mean("log", origin, days) - level for days in (3, 14, 56, 91, 182, 365)]
        columns += [weekly_mean("log", weeks) - level for weeks in (2, 4, 13, 26)]
        columns += [mean("sold", origin, days) for days in (7, 28, 91)] + [weekly_mean("sold", 8)]
        for weeks in (1, 2, 3, 4):
            day = same_weekday - 7 * weeks
            columns += [np.where(self.seen[day, store], self.log[day, store] - level, 0),
                        self.promo[day, store] - promo]
        # Promosi dibanding toko lain, kebiasaan, dan hari-hari di sekitarnya
        columns += [promo - chain_promo, chain_promo, promo - usual_promo, usual_promo, promo - weekly_mean("promo", 4)]
        last_known = origin + config.HORIZON - 1
        columns += [self.promo[np.clip(target + shift, 0, last_known), store] - promo for shift in (-3, -1, 1, 3)]
        for days in (28, 91):
            average, count = mean("log", origin, days), self.daily["on_promo"].window(origin, days, store)
            promoted = (self.daily["log_on_promo"].window(origin, days, store) + 3 * average) / (count + 3)
            columns += [np.sqrt(np.maximum(mean("square", origin, days) - average**2, 0)), promoted - average,
                        mean("on_promo", origin, days)]
        # Seberapa besar penjualan naik per promosi, dipelajari dari riwayat deret itu sendiri
        for days in (91, 365):
            average = mean("promo", origin, days)
            covariance = mean("log_x_promo", origin, days) - average * mean("log", origin, days)
            variance = np.maximum(mean("promo_square", origin, days) - average**2, 0)
            slope = np.clip(covariance / (variance + 0.08), -1.25, 2.5)
            columns += [slope, np.clip(slope * (promo - average), -3.5, 4.5)]
        # Periode yang sama satu dan dua tahun lalu
        for days_ago in (364, 728):
            around = target - days_ago + 8
            columns += [mean("log", around, 15) - level, mean("sold", around, 15),
                        mean("log", around, 15) - mean("log", origin - days_ago, 28)]
        # Rata-rata seluruh toko dan toko setipe
        for name in ("chain", "type"):
            usual = self.daily[name].window(origin, 28, store) / 28
            columns += [usual, self.daily[name].window(origin, 7, store) / 7 - usual,
                        self.weekly[name].window(same_weekday, 8, store) / 8 - usual]
        for days_ago in (364, 728):
            before = self.daily["type"].window(origin - days_ago, 28, store) / 28
            columns += [self.daily["type"].window(target - days_ago + days // 2 + 1, days, store) / days - before
                        for days in (7, 35)]
        columns += [self.daily["seen"].window(origin, days, store) / days for days in (7, 28)]
        context = [self.calendar[target], self.local_holiday[target, store], (target - origin + 1) / config.HORIZON]
        labels = np.column_stack([store, self.store_type[store], self.weekday[target], self.month[target]])
        return (torch.from_numpy(np.stack(columns, axis=-1).astype(np.float32)),
                torch.from_numpy(np.column_stack(context).astype(np.float32)), torch.from_numpy(labels))

    def draw(self, rng: np.random.Generator, size: int) -> tuple[torch.Tensor, ...]:
        """Contoh latihan acak: hari yang sudah terjadi, ditebak dari 1 sampai 16 hari sebelumnya."""
        oldest = np.where(rng.random(size) < RECENT_SHARE, self.start - RECENT_DAYS, self.start - TRAINING_DAYS)
        target = rng.integers(np.maximum(oldest, FIRST_TARGET_DAY), self.start)
        store = rng.integers(self.n_stores, size=size)
        opened = self.seen[target, store].any(axis=1)
        target, store = target[opened], store[opened]
        origin = target - rng.integers(config.HORIZON, size=len(target))
        known = self.seen[target, store].astype(np.float32)
        return *self.features(origin, target, store), torch.from_numpy(self.log[target, store]), torch.from_numpy(known)

    def future(self) -> tuple[torch.Tensor, ...]:
        """Masukan untuk 16 hari mulai origin, semua toko."""
        target = np.repeat(np.arange(self.start, self.start + config.HORIZON), self.n_stores)
        store = np.tile(np.arange(self.n_stores), config.HORIZON)
        return self.features(np.full_like(target, self.start), target, store)


class StoreNetwork(nn.Module):
    """Keadaan toko + keadaan tiap kategori -> peluang laku dan besar penjualan tiap kategori."""

    SIGNALS, WIDTH, INNER = 4, 48, 80

    def __init__(self, days: StoreDays, n_columns: int, n_context: int):
        super().__init__()
        width, inner, families = self.WIDTH, self.INNER, days.n_families
        self.register_buffer("family_numbers", torch.arange(families))
        self.labels = nn.ModuleList(
            nn.Embedding(count, size) for count, size in
            ((days.n_stores, 12), (days.store_type.max() + 1, 4), (7, 6), (12, 4)))
        self.family, self.series = nn.Embedding(families, 16), nn.Embedding(days.n_stores * families, 6)
        self.whole_store = nn.Sequential(
            nn.Linear(n_context + 26 + self.SIGNALS * families, inner), nn.SiLU(), nn.Linear(inner, width))
        self.each_family = nn.Sequential(nn.Linear(n_columns + 22, inner), nn.SiLU(), nn.Linear(inner, width))
        self.mix = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, inner), nn.SiLU(), nn.Dropout(0.04), nn.Linear(inner, width))
        self.output = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 2))
        self.family_output = nn.Parameter(torch.zeros(families, width, 2))
        # Titik awal: besar penjualan = rata-rata 28 hari terakhir (kolom pertama).
        self.direct = nn.Linear(n_columns, 2)
        with torch.no_grad():
            self.direct.weight.zero_()
            self.direct.bias.zero_()
            self.direct.weight[1, 0] = 1

    def forward(self, columns: torch.Tensor, context: torch.Tensor,
                labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        family = self.family_numbers
        described = [embedding(label) for embedding, label in zip(self.labels, labels.T)]
        store = self.whole_store(torch.cat([context, *described, columns[:, :, : self.SIGNALS].flatten(1)], dim=1))
        identity = [self.family(family).expand(len(columns), -1, -1), self.series(labels[:, :1] * len(family) + family)]
        state = self.each_family(torch.cat([columns, *identity], dim=2)) + store[:, None]
        state = state + self.mix(state)
        result = self.direct(columns) + self.output(state) + torch.einsum("sfw,fwk->sfk", state, self.family_output)
        return result[..., 0], functional.softplus(result[..., 1])


def _loss(logit: torch.Tensor, size: torch.Tensor, actual: torch.Tensor, known: torch.Tensor) -> torch.Tensor:
    """Kuadrat kesalahan skala log, sama dengan RMSLE, ditambah bimbingan kecil untuk tiap keluaran."""
    sold, total = (actual > 0).float(), known.sum()
    error = ((torch.sigmoid(logit) * size - actual) ** 2 * known).sum() / total
    chance = (functional.binary_cross_entropy_with_logits(logit, sold, reduction="none") * known).sum() / total
    amount = ((size - actual) ** 2 * sold).sum() / sold.sum().clamp_min(1)
    return error + 0.22 * chance + 0.14 * amount


def _train(days: StoreDays, seed: int, steps: int, device: torch.device) -> StoreNetwork:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    columns, context, *_ = days.draw(rng, 8)
    network = StoreNetwork(days, columns.shape[2], context.shape[1]).to(device)
    optimizer = torch.optim.AdamW(network.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=1e-4)
    batch, done = STORE_DAYS_PER_STEP, 0
    while done < steps:
        # Contoh dibuat untuk 40 langkah sekaligus, jauh lebih cepat daripada satu per satu.
        examples = [part.to(device) for part in days.draw(rng, batch * 40)]
        for first in range(0, len(examples[0]) - batch + 1, batch)[: steps - done]:
            columns, context, labels, actual, known = (part[first : first + batch] for part in examples)
            loss = _loss(*network(columns, context, labels), actual, known)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(network.parameters(), 3)
            optimizer.step()
            schedule.step()
            done += 1
    return network.eval()


def forecast_neural(builder: FeatureBuilder, origin, seeds: tuple[int, ...] = SEEDS, steps: int = STEPS) -> np.ndarray:
    """
    Prediksi 16 hari dari penjualan sebelum `origin`: rata-rata (skala log) satu jaringan per seed.
    Urutan baris sama dengan FeatureBuilder.build.
    """
    device = torch.device("cuda" if use_gpu(neural=True) and torch.cuda.is_available() else "cpu")
    days = StoreDays(builder, origin)
    inputs, forecasts = [part.to(device) for part in days.future()], []
    for seed in seeds:
        network = _train(days, seed, steps, device)
        with torch.inference_mode():
            logit, size = network(*inputs)
        forecast = (torch.sigmoid(logit) * size).cpu().numpy().reshape(config.HORIZON, days.n_stores, days.n_families)
        forecasts.append(forecast[:, days.store, days.family].ravel())
    return np.expm1(np.mean(forecasts, axis=0))
