"""Fitur kalender: hari raya, hari gajian, dan jaraknya. Semua diketahui jauh hari."""

import numpy as np
import pandas as pd

from src import config

DAY_OFF_TYPES = ("Holiday", "Transfer", "Bridge")
MAX_DISTANCE = 30


def is_payday(dates: pd.DatetimeIndex) -> np.ndarray:
    """Gaji sektor publik Ekuador dibayar tanggal 15 dan hari terakhir bulan."""
    return np.asarray((dates.day == 15) | dates.is_month_end)


def _days_since(flags: np.ndarray) -> np.ndarray:
    """Jarak hari ke kejadian terakhir (0 = hari itu sendiri), dibatasi MAX_DISTANCE."""
    result = np.empty(len(flags), dtype=np.int16)
    distance = MAX_DISTANCE
    for i, flag in enumerate(flags):
        distance = 0 if flag else min(distance + 1, MAX_DISTANCE)
        result[i] = distance
    return result


def _days_until(flags: np.ndarray) -> np.ndarray:
    return _days_since(flags[::-1])[::-1]


def clean_holidays(holidays: pd.DataFrame) -> pd.DataFrame:
    """
    Buang baris transferred=True: liburnya dipindah, jadi tanggal itu hari kerja
    biasa. Tanggal penggantinya tercatat terpisah dengan type 'Transfer'.
    """
    return holidays.loc[~holidays["transferred"].astype(bool)].copy()


def build_national_calendar(dates: pd.DatetimeIndex, holidays: pd.DataFrame) -> pd.DataFrame:
    """Satu baris per tanggal, berlaku untuk semua toko."""
    # Diberi kelonggaran di kedua ujung supaya jarak ke hari raya/gajian tidak terpotong.
    padded = pd.date_range(
        dates[0] - pd.Timedelta(days=MAX_DISTANCE), dates[-1] + pd.Timedelta(days=MAX_DISTANCE)
    )
    national = clean_holidays(holidays).query("locale == 'National'")

    def flag(mask: pd.Series) -> np.ndarray:
        return padded.isin(national.loc[mask, "date"])

    earthquake = national["description"].str.contains("Terremoto", na=False)
    calendar = pd.DataFrame(index=padded)
    calendar["day_of_week"] = padded.day_of_week
    calendar["day_of_month"] = padded.day
    calendar["month"] = padded.month
    calendar["is_holiday"] = flag(national["type"].isin(DAY_OFF_TYPES))
    calendar["is_additional"] = flag(national["type"].eq("Additional"))
    calendar["is_event"] = flag(national["type"].eq("Event") & ~earthquake)
    calendar["is_makeup_workday"] = flag(national["type"].eq("Work Day"))
    calendar["days_to_holiday"] = _days_until(calendar["is_holiday"].to_numpy())
    calendar["days_since_holiday"] = _days_since(calendar["is_holiday"].to_numpy())
    calendar["is_payday"] = is_payday(padded)
    calendar["days_to_payday"] = _days_until(calendar["is_payday"].to_numpy())
    calendar["days_since_payday"] = _days_since(calendar["is_payday"].to_numpy())
    calendar["is_earthquake"] = np.asarray(
        (padded >= config.EARTHQUAKE_START) & (padded <= config.EARTHQUAKE_END)
    )
    flags = calendar.columns[calendar.dtypes == bool]
    calendar[flags] = calendar[flags].astype(np.int8)
    return calendar.loc[dates]


def build_local_holiday_matrix(
    dates: pd.DatetimeIndex, holidays: pd.DataFrame, stores: pd.DataFrame
) -> pd.DataFrame:
    """Matriks toko x tanggal: 1 jika kota atau provinsi toko itu sedang libur."""
    active = clean_holidays(holidays)
    active = active[active["type"].isin(DAY_OFF_TYPES + ("Additional",))]
    matrix = pd.DataFrame(0, index=stores["store_nbr"], columns=dates, dtype=np.int8)
    for locale, column in (("Local", "city"), ("Regional", "state")):
        for name, group in active[active["locale"] == locale].groupby("locale_name"):
            matching_stores = stores.loc[stores[column] == name, "store_nbr"]
            matrix.loc[matching_stores, dates.intersection(group["date"])] = 1
    return matrix
