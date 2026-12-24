"""
Mengukur berapa persen penjualan berubah saat hari raya dan hari gajian.

Perbandingan rata-rata mentah bisa menyesatkan: hari raya bisa kebetulan jatuh di
akhir pekan, saat promosi, atau di tahun yang penjualannya memang lebih tinggi.
Regresi di sini membandingkan hari-hari yang setara untuk faktor-faktor tersebut.
"""

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

from src.data import not_sold_days, stable_start

EFFECT_LABELS = {
    "payday_window": "Gajian (hari H s.d. H+2)",
    "pre_holiday": "Menjelang libur nasional (H-3 s.d. H-1)",
    "holiday": "Hari libur nasional",
    "christmas_rush": "Menjelang Natal (14-24 Des)",
}


def add_effect_flags(calendar: pd.DataFrame) -> pd.DataFrame:
    """Tandai tiap tanggal. Periode Natal dan akhir tahun dipisah dari libur lain."""
    days = calendar.index
    flags = pd.DataFrame(index=days)
    rush = (days.month == 12) & (days.day >= 14) & (days.day <= 24)
    year_end = ((days.month == 12) & (days.day >= 26)) | ((days.month == 1) & (days.day <= 2))
    season = rush | year_end
    holiday = calendar["is_holiday"].to_numpy() == 1
    flags["payday_window"] = calendar["days_since_payday"].to_numpy() <= 2
    flags["holiday"] = holiday & ~season
    flags["pre_holiday"] = calendar["days_to_holiday"].between(1, 3).to_numpy() & ~holiday & ~season
    flags["christmas_rush"] = rush
    flags["year_end"] = year_end
    flags["event"] = calendar["is_event"].to_numpy() == 1
    flags["earthquake"] = calendar["is_earthquake"].to_numpy() == 1
    # Hampir semua toko tutup pada 25 Desember dan 1 Januari.
    flags["closed"] = ((days.month == 12) & (days.day == 25)) | ((days.month == 1) & (days.day == 1))
    return flags.astype(int)


def raw_uplift(sales: pd.Series, flags: pd.DataFrame, effect: str) -> float:
    """Selisih rata-rata mentah terhadap hari biasa, sebagai pembanding hasil regresi."""
    special = ["holiday", "pre_holiday", "christmas_rush", "year_end", "event", "earthquake", "closed"]
    if effect == "payday_window":
        ordinary = (flags[special].sum(axis=1) == 0)
        return float(sales[ordinary & flags[effect].eq(1)].mean()
                     / sales[ordinary & flags[effect].eq(0)].mean() - 1)
    ordinary = flags[special].sum(axis=1) == 0
    return float(sales[flags[effect].eq(1) & flags["closed"].eq(0)].mean() / sales[ordinary].mean() - 1)


def estimate_effects(sales: pd.Series, promo: pd.Series, flags: pd.DataFrame) -> pd.DataFrame:
    """
    Efek dalam persen untuk satu deret harian, dengan rentang kepercayaan 95%.
    Dikontrol: nama hari, bulan-tahun, promosi, event, akhir tahun, dan gempa.
    """
    data = flags.assign(
        y=np.log1p(sales), promo=np.log1p(promo),
        weekday=flags.index.day_of_week, period=flags.index.strftime("%Y-%m"),
    )
    data = data[(data["closed"] == 0) & data["y"].notna()]
    # Kontrol yang nilainya tidak pernah berubah pada deret ini tidak bisa diukur.
    controls = [c for c in ("promo", "event", "year_end", "earthquake") if data[c].nunique() > 1]
    formula = "y ~ C(weekday) + C(period) + " + " + ".join([*controls, *EFFECT_LABELS])
    # HAC: rentang kepercayaan tetap wajar walau penjualan antarhari saling mirip.
    fit = smf.ols(formula, data=data).fit(cov_type="HAC", cov_kwds={"maxlags": 14})
    interval = fit.conf_int()
    return pd.DataFrame([
        {
            "effect": effect,
            "uplift": np.expm1(fit.params[effect]),
            "ci_low": np.expm1(interval.loc[effect, 0]),
            "ci_high": np.expm1(interval.loc[effect, 1]),
            "p_value": fit.pvalues[effect],
            "raw_uplift": raw_uplift(sales, flags, effect),
            "n_days": int(data[effect].sum()),
        }
        for effect in EFFECT_LABELS
    ])


def payday_profile(
    sales: pd.Series, promo: pd.Series, flags: pd.DataFrame, calendar: pd.DataFrame,
    reference: int = 10, last_day: int = 13,
) -> pd.DataFrame:
    """Penjualan tiap hari setelah gajian dibanding H+reference, dengan kontrol yang sama."""
    data = flags.assign(
        y=np.log1p(sales), promo=np.log1p(promo), weekday=flags.index.day_of_week,
        period=flags.index.strftime("%Y-%m"),
        since=calendar["days_since_payday"].clip(upper=last_day + 1),
    )
    data = data[(data["closed"] == 0) & data["y"].notna()]
    term = f"C(since, Treatment({reference}))"
    fit = smf.ols(
        f"y ~ C(weekday) + C(period) + promo + event + year_end + earthquake + holiday"
        f" + pre_holiday + christmas_rush + {term}", data=data,
    ).fit(cov_type="HAC", cov_kwds={"maxlags": 14})
    interval, rows = fit.conf_int(), {}
    for day in range(last_day + 1):
        name = f"{term}[T.{day}]"
        rows[day] = (0.0, 0.0, 0.0) if day == reference else (
            np.expm1(fit.params[name]), *np.expm1(interval.loc[name])
        )
    return pd.DataFrame(rows, index=["uplift", "ci_low", "ci_high"]).T


def estimate_effects_by_family(train: pd.DataFrame, flags: pd.DataFrame) -> pd.DataFrame:
    """
    Ulangi per kategori produk. Karena mengetes puluhan kategori, p-value dikoreksi
    (Benjamini-Hochberg) supaya temuan yang hanya kebetulan tidak ikut terpilih.
    """
    daily = train.groupby(["family", "date"])[["sales", "onpromotion"]].sum()
    results = []
    for family, group in daily.groupby(level="family"):
        group = group.droplevel("family").reindex(flags.index)
        group["onpromotion"] = group["onpromotion"].fillna(0)
        start = stable_start(group["sales"])
        group["sales"] = group["sales"].mask(not_sold_days(group["sales"]))
        group, window = group.loc[start:], flags.loc[start:]
        results.append(
            estimate_effects(group["sales"], group["onpromotion"], window).assign(family=family, start=start)
        )
    table = pd.concat(results, ignore_index=True)
    table["p_adjusted"] = table.groupby("effect")["p_value"].transform(
        lambda p: multipletests(p, method="fdr_bh")[1]
    )
    table["significant"] = table["p_adjusted"] < 0.05
    return table
