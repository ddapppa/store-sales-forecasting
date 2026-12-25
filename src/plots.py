"""Grafik untuk notebook dan README. Semua disimpan ke reports/figures/."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, PercentFormatter

from src import config
from src.effects import EFFECT_LABELS

# Palet yang tetap terbaca oleh orang buta warna.
BLUE, ORANGE, AQUA, RED = "#257de0", "#f47230", "#00b894", "#ec4647"
INK, MUTED, GRID, NEUTRAL = "#191919", "#666666", "#e6e6e6", "#c4c4c4"
DAY_NAMES = ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"]


def set_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 160, "savefig.bbox": "tight",
        "figure.facecolor": "white", "axes.facecolor": "white", "font.size": 10.5,
        "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
        "axes.edgecolor": NEUTRAL, "axes.grid": True, "axes.axisbelow": True,
        "grid.color": GRID, "grid.linewidth": 0.8, "axes.titlesize": 13,
        "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 12,
        "axes.labelcolor": MUTED, "text.color": INK, "xtick.color": MUTED,
        "ytick.color": MUTED, "xtick.major.size": 0, "ytick.major.size": 0,
        "lines.linewidth": 2, "lines.solid_capstyle": "round", "legend.frameon": False,
    })


def save(figure: plt.Figure, name: str) -> plt.Figure:
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    figure.savefig(config.FIGURES_DIR / f"{name}.png")
    return figure


def compact(value: float, _=None) -> str:
    """1250000 -> 1,25 jt; 12000 -> 12 rb."""
    if abs(value) >= 1e6:
        return f"{value / 1e6:.2f}".rstrip("0").rstrip(".").replace(".", ",") + " jt"
    if abs(value) >= 1e3:
        return f"{value / 1e3:.0f} rb"
    return f"{value:.0f}"


def percent(value: float, digits: int = 0) -> str:
    text = f"{value * 100:+.{digits}f}%"
    return (text if text.strip("+-0.%") else "0%").replace(".", ",")


def _horizontal_bars(ax, labels, values, colors, texts) -> None:
    ax.barh(range(len(labels)), values, height=0.6, color=colors)
    ax.set_yticks(range(len(labels)), labels, color=INK)
    ax.set_ylim(len(labels) - 0.4, -0.6)
    ax.grid(axis="y", visible=False)
    for i, (value, text) in enumerate(zip(values, texts)):
        ax.annotate(text, (value, i), xytext=(5 if value >= 0 else -5, 0),
                    textcoords="offset points", va="center",
                    ha="left" if value >= 0 else "right")


def daily_sales(total: pd.Series) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(total.index, total, color=NEUTRAL, lw=0.7, label="Harian")
    ax.plot(total.index, total.rolling(28, center=True, min_periods=7).mean(), color=BLUE,
            label="Rata-rata 28 hari")
    ax.axvspan(pd.Timestamp(config.EARTHQUAKE_START), pd.Timestamp(config.EARTHQUAKE_END),
               color=ORANGE, alpha=0.18, lw=0)
    ax.annotate("Gempa\nApril 2016", (pd.Timestamp(config.EARTHQUAKE_START), total.max()),
                xytext=(-6, 0), textcoords="offset points", ha="right", va="top", color=MUTED)
    ax.yaxis.set_major_formatter(FuncFormatter(compact))
    ax.set(title="Penjualan harian seluruh toko", ylabel="Unit penjualan", ylim=(0, None))
    ax.legend(loc="upper left", ncols=2)
    return fig


def weekday_profile(total: pd.Series) -> plt.Figure:
    average = total.groupby(total.index.day_of_week).mean()
    relative = average / total.mean() - 1
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.bar(DAY_NAMES, relative, width=0.55, color=[BLUE if v > 0 else NEUTRAL for v in relative])
    ax.axhline(0, color=MUTED, lw=1)
    for i, value in enumerate(relative):
        ax.annotate(percent(value), (i, value), xytext=(0, 4 if value >= 0 else -4),
                    textcoords="offset points", ha="center", va="bottom" if value >= 0 else "top")
    ax.set(title="Penjualan per hari dibanding rata-rata", yticks=[])
    ax.margins(y=0.18)
    ax.grid(visible=False)
    return fig


def recording_change(train: pd.DataFrame, families: list[str]) -> plt.Figure:
    fig, axes = plt.subplots(1, len(families), figsize=(11, 3), sharex=True)
    for ax, family in zip(axes, families):
        series = train[train["family"] == family].groupby("date")["sales"].sum()
        ax.plot(series.rolling(7).mean(), color=BLUE, lw=1.4)
        ax.set_title(family, fontsize=10.5)
        ax.yaxis.set_major_formatter(FuncFormatter(compact))
        ax.set_ylim(0, None)
        ax.xaxis.set_major_locator(plt.matplotlib.dates.YearLocator())
        ax.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter("%Y"))
    fig.suptitle("Sebagian kategori baru tercatat penuh sejak pertengahan 2015",
                 x=0.01, ha="left", fontweight="bold", fontsize=13)
    fig.tight_layout()
    return fig


def broken_promotions(usual: pd.Series, broken: pd.Series, broken_label: str) -> plt.Figure:
    """Jumlah produk berpromosi tiap toko: pada hari biasa dan pada hari yang jadwalnya salah isi."""
    usual = usual.sort_values()
    fig, ax = plt.subplots(figsize=(9, 3.6))
    for values, color, label in ((usual, BLUE, "Rabu biasa"), (broken[usual.index], ORANGE, broken_label)):
        ax.plot(range(len(values)), values, "o", ms=7, color=color, mec="white", mew=1, label=label)
    ax.set(title="Pada 16 Agustus, toko kecil malah tercatat paling banyak berpromosi",
           xlabel="Tiap titik = satu toko, urut dari yang biasanya paling sedikit berpromosi",
           ylabel="Produk yang dipromosikan", ylim=(0, None), xticks=[])
    ax.legend(ncols=2, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    return fig


def payday_curve(curve: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.fill_between(curve.index, curve["ci_low"], curve["ci_high"], color=BLUE, alpha=0.12, lw=0)
    ax.plot(curve.index, curve["uplift"], color=BLUE, marker="o", ms=7, mec="white", mew=1.5)
    ax.axhline(0, color=MUTED, lw=1)
    peak = curve["uplift"].idxmax()
    ax.annotate(f"Puncak H+{peak}: {percent(curve.loc[peak, 'uplift'])}",
                (peak, curve.loc[peak, "uplift"]), xytext=(12, 4), textcoords="offset points",
                fontweight="bold")
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_xticks(curve.index, ["Gajian" if d == 0 else f"H+{d}" for d in curve.index])
    ax.set(title="Belanja memuncak sehari setelah gajian",
           ylabel="Dibanding H+10")
    return fig


def overall_effects(table: pd.DataFrame) -> plt.Figure:
    data = table.set_index("effect").loc[list(EFFECT_LABELS)]
    y = np.arange(len(data))
    fig, ax = plt.subplots(figsize=(9, 3.2))
    ax.hlines(y, data["ci_low"], data["ci_high"], color=BLUE, lw=3, alpha=0.35)
    ax.plot(data["uplift"], y, "o", ms=9, color=BLUE, mec="white", mew=1.5)
    for i, value in enumerate(data["uplift"]):
        ax.annotate(percent(value), (value, i), xytext=(0, 9), textcoords="offset points",
                    ha="center", fontweight="bold")
    ax.axvline(0, color=MUTED, lw=1)
    ax.set_yticks(y, EFFECT_LABELS.values(), color=INK)
    ax.set_ylim(len(data) - 0.5, -0.7)
    ax.grid(axis="y", visible=False)
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_title("Perubahan penjualan total (garis = rentang kepercayaan 95%)")
    return fig


def family_effects(table: pd.DataFrame, effect: str, top: int | None = None) -> plt.Figure:
    data = table[table["effect"] == effect].sort_values("uplift", ascending=False)
    if top:
        data = pd.concat([data.head(top), data.tail(top)])
    colors = [NEUTRAL if not s else BLUE if u > 0 else RED
              for u, s in zip(data["uplift"], data["significant"])]
    fig, ax = plt.subplots(figsize=(9, 0.27 * len(data) + 1.2))
    _horizontal_bars(ax, data["family"], data["uplift"], colors,
                     [percent(u) for u in data["uplift"]])
    ax.axvline(0, color=MUTED, lw=1)
    ax.set_xticks([])
    ax.margins(x=0.12)
    ax.set_title(f"{EFFECT_LABELS[effect]}\nAbu-abu = belum cukup bukti", fontsize=12)
    return fig


def model_comparison(scores: pd.Series, title: str, best: str, unit: str = "RMSLE") -> plt.Figure:
    data = scores.sort_values()
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(data) + 1.1))
    texts = [f"{v:.3f}" if unit == "RMSLE" else f"{v * 100:.1f}%" for v in data]
    _horizontal_bars(ax, data.index, data, [BLUE if n == best else NEUTRAL for n in data.index],
                     [t.replace(".", ",") for t in texts])
    ax.set_xticks([])
    ax.margins(x=0.1)
    ax.set_title(title)
    return fig


def learning_curves(curves: dict[str, pd.DataFrame], settings: dict) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(8, 3.8))
    lowest = np.inf
    for name, color in (("LightGBM", BLUE), ("XGBoost", ORANGE), ("CatBoost", AQUA)):
        mean = curves[name].mean(axis=1)
        ax.plot(mean.index, mean, color=color, label=name)
        ax.plot(settings[name], mean.loc[settings[name]], "o", ms=8, color=color, mec="white", mew=1.5)
        lowest = min(lowest, mean.min())
    ax.set_ylim(lowest - 0.005, lowest + 0.06)
    ax.set(title="Kesalahan validasi menurut jumlah pohon (titik = yang dipilih)",
           xlabel="Jumlah pohon", ylabel="RMSLE")
    ax.legend()
    return fig


def forecast_vs_actual(history: pd.Series, daily: pd.DataFrame, model: str,
                       title: str = "Total penjualan: prediksi dan kenyataan") -> plt.Figure:
    fig, ax = plt.subplots(figsize=(11, 4))
    joined = pd.concat([history, daily["sales"]])
    ax.plot(joined.index, joined, color=INK, label="Kenyataan")
    ax.plot(daily.index, daily["Minggu lalu"], color=ORANGE, lw=1.6, label="Tebakan minggu lalu")
    ax.plot(daily.index, daily[model], color=BLUE, lw=2.4, label=f"Prediksi {model}")
    ax.axvline(daily.index[0] - pd.Timedelta(hours=12), color=MUTED, lw=1)
    ax.yaxis.set_major_formatter(FuncFormatter(compact))
    ax.set(title=title, ylabel="Unit penjualan")
    ax.legend(ncols=3, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    return fig


def error_by_horizon(table: pd.DataFrame, model: str) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(9, 3.6))
    for name, color in ((model, BLUE), ("Minggu lalu", ORANGE)):
        data = table[table["model"] == name]
        ax.plot(data["horizon"], data["RMSLE"], color=color, marker="o", ms=6, mec="white", label=name)
    ax.set(title="Kesalahan menurut jarak hari prediksi", xlabel="Hari ke-", ylabel="RMSLE",
           ylim=(0, None), xticks=range(1, config.HORIZON + 1))
    ax.legend(ncols=2)
    return fig


def feature_importance(importance: pd.Series, title: str, top: int = 15) -> plt.Figure:
    data = importance.sort_values(ascending=False).head(top)
    fig, ax = plt.subplots(figsize=(8, 0.3 * len(data) + 1))
    _horizontal_bars(ax, data.index, data, BLUE, [f"{v:.3f}".replace(".", ",") for v in data])
    ax.set_xticks([])
    ax.set_title(title)
    return fig
