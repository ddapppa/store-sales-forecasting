"""
Prophet: satu model per kategori produk pada total penjualan semua toko, lalu
dibagi ke tiap toko menurut porsinya selama 8 minggu terakhir.
"""

import logging

import numpy as np
import pandas as pd
from prophet import Prophet

from src import config
from src.calendar_features import DAY_OFF_TYPES, clean_holidays, is_payday
from src.data import SalesPanel, not_sold_days, stable_start

HISTORY_DAYS = 1095
SHARE_WEEKS = 8


def prophet_holidays(holidays: pd.DataFrame) -> pd.DataFrame:
    """Hari libur nasional beserta tiga hari sebelumnya (belanja persiapan)."""
    national = clean_holidays(holidays).query("locale == 'National'")
    national = national[national["type"].isin(DAY_OFF_TYPES)]
    # Satu nama untuk semua: tiap hari raya hanya muncul beberapa kali dalam jendela latih.
    return pd.DataFrame({
        "holiday": "national_holiday", "ds": national["date"].unique(),
        "lower_window": -3, "upper_window": 1,
    })


def _with_regressors(dates: pd.DatetimeIndex, promo: np.ndarray) -> pd.DataFrame:
    payday = is_payday(dates).astype(float)
    after = is_payday(dates - pd.Timedelta(days=1)) | is_payday(dates - pd.Timedelta(days=2))
    return pd.DataFrame({
        "ds": dates, "promo": np.log1p(promo), "payday": payday, "after_payday": after.astype(float),
    })


def _store_shares(panel: SalesPanel, rows: np.ndarray, start: int, horizon: int) -> np.ndarray:
    """Porsi tiap toko dalam satu kategori, dihitung per nama hari."""
    shares = []
    for step in range(horizon):
        positions = start - 7 + step % 7 - 7 * np.arange(SHARE_WEEKS)
        volume = np.nansum(panel.sales[np.ix_(rows, positions)], axis=1)
        shares.append(volume / volume.sum() if volume.sum() > 0 else np.zeros(len(rows)))
    return np.column_stack(shares)


def forecast(
    panel: SalesPanel, holidays: pd.DataFrame, origin, horizon: int = config.HORIZON
) -> np.ndarray:
    """Matriks prediksi toko-kategori x hari, urutannya sama dengan panel.series."""
    logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
    start = panel.position(origin)
    history = slice(max(start - HISTORY_DAYS, 0), start)
    future = slice(start, start + horizon)
    holiday_table = prophet_holidays(holidays)
    result = np.zeros((len(panel.series), horizon))

    for _, group in panel.series.groupby("family"):
        rows = group.index.to_numpy()
        past = _with_regressors(panel.dates[history], panel.promo[rows, history].sum(axis=0))
        observed = panel.sales[rows, history]
        total = np.nansum(observed, axis=0)
        past["y"] = np.log1p(total)
        # Hari tutup (25 Desember, 1 Januari) dan masa gempa bukan pola belanja.
        closed = np.isnan(observed).all(axis=0) | ((past["ds"].dt.month == 1) & (past["ds"].dt.day == 1))
        quake = past["ds"].between(config.EARTHQUAKE_START, config.EARTHQUAKE_END)
        not_sold = not_sold_days(pd.Series(total)).to_numpy()
        past.loc[closed | quake | not_sold, "y"] = np.nan
        past = past[past["ds"] >= stable_start(pd.Series(total, index=past["ds"]))]

        model = Prophet(
            holidays=holiday_table, weekly_seasonality=True, daily_seasonality=False,
            yearly_seasonality=len(past) > 730, uncertainty_samples=0,
        )
        for name in ("promo", "payday", "after_payday"):
            model.add_regressor(name)
        model.fit(past, seed=config.RANDOM_SEED)
        ahead = _with_regressors(panel.dates[future], panel.promo[rows, future].sum(axis=0))
        ahead_total = np.clip(np.expm1(model.predict(ahead)["yhat"].to_numpy()), 0, None)
        result[rows] = ahead_total * _store_shares(panel, rows, start, horizon)
    return result
