"""Grafik berbahasa Inggris untuk README: python scripts/build_readme_figures.py"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.dates import DateFormatter
from matplotlib.ticker import FuncFormatter, PercentFormatter

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config, plots
from src.data import load_raw_tables
from src.modeling.ensemble import ENSEMBLE
from src.modeling.experiments import CV_PATH, HOLDOUT_PATH, select_model
from src.plots import BLUE, INK, MUTED, ORANGE


def payday_curve() -> plt.Figure:
    curve = pd.read_csv(config.TABLES_DIR / "payday_curve.csv", index_col="days_since_payday")
    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.fill_between(curve.index, curve["ci_low"], curve["ci_high"], color=BLUE, alpha=0.12, lw=0)
    ax.plot(curve.index, curve["uplift"], color=BLUE, marker="o", ms=7, mec="white", mew=1.5)
    ax.axhline(0, color=MUTED, lw=1)
    peak = curve["uplift"].idxmax()
    ax.annotate(f"{curve.loc[peak, 'uplift']:+.0%}", (peak, curve.loc[peak, "uplift"]),
                xytext=(10, 4), textcoords="offset points", fontweight="bold")
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_xticks(curve.index, ["Payday" if day == 0 else f"+{day}" for day in curve.index])
    ax.set(title="Shopping peaks the day after payday", xlabel="Days since payday",
           ylabel="Sales vs. day +10")
    return fig


def family_effects(top: int = 6) -> plt.Figure:
    table = pd.read_csv(config.TABLES_DIR / "effects_by_family.csv")
    panels = (("payday_window", "Payday (day 0 to +2)"), ("holiday", "National holiday"),
              ("christmas_rush", "Before Christmas (14-24 Dec)"))
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.2))
    for ax, (effect, title) in zip(axes, panels):
        data = table.query("effect == @effect and significant").nlargest(top, "uplift")
        ax.barh(np.arange(len(data)), data["uplift"], height=0.6, color=BLUE)
        names = data["family"].str.title().replace({" Ii": " II", " And ": " and ", ",": ", "}, regex=True)
        ax.set_yticks(np.arange(len(data)), names, color=INK)
        ax.set_ylim(len(data) - 0.4, -0.6)
        for i, value in enumerate(data["uplift"]):
            ax.annotate(f"{value:+.0%}", (value, i), xytext=(4, 0), textcoords="offset points", va="center")
        ax.set_xticks([])
        ax.grid(visible=False)
        ax.margins(x=0.2)
        ax.set_title(title, fontsize=11.5)
    fig.tight_layout()
    return fig


def broken_promotions(tables: dict[str, pd.DataFrame]) -> plt.Figure:
    promo = pd.concat([tables["train"], tables["test"]]).pivot_table(
        index="date", columns="store_nbr", values="onpromotion", aggfunc="sum")
    broken = promo.loc["2017-08-16"]
    usual = promo.loc[[broken.name - pd.Timedelta(weeks=week) for week in range(1, 5)]].median().sort_values()
    fig, ax = plt.subplots(figsize=(9, 3.6))
    for values, color, label in ((usual, BLUE, "Usual Wednesday"), (broken[usual.index], ORANGE, "16 August 2017")):
        ax.plot(range(len(values)), values, "o", ms=7, color=color, mec="white", mew=1, label=label)
    ax.set(title="On 16 August, small stores appear to promote more than large ones",
           xlabel="Each dot is one store, sorted by its usual number of promoted products",
           ylabel="Promoted products", ylim=(0, None), xticks=[])
    ax.legend(ncols=2, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    return fig


def forecast(holdout: pd.DataFrame, best: str, train: pd.DataFrame) -> plt.Figure:
    daily = holdout.groupby("date")[["sales", "Minggu lalu", best]].sum()
    total = train.groupby("date")["sales"].sum()
    fig, ax = plt.subplots(figsize=(11, 4))
    shown = total[total.index >= daily.index[0] - pd.Timedelta(days=42)]
    ax.plot(shown.index, shown, color=INK, label="Actual")
    ax.plot(daily.index, daily["Minggu lalu"], color=ORANGE, lw=1.6, label="Repeat last week")
    name = "Combined model" if best == ENSEMBLE else best
    ax.plot(daily.index, daily[best], color=BLUE, lw=2.4, label=f"{name} forecast")
    start = daily.index[0] - pd.Timedelta(hours=12)
    ax.axvline(start, color=MUTED, lw=1)
    ax.annotate("Forecast starts", (start, 1), xycoords=("data", "axes fraction"), xytext=(6, -12),
                textcoords="offset points", color=MUTED)
    ax.xaxis.set_major_formatter(DateFormatter("%d %b"))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1e6:.1f}M"))
    ax.set(title="Total sales: 16-day forecast on the test window", ylabel="Units sold")
    ax.legend(ncols=3, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    return fig


def main() -> None:
    plots.set_style()
    best = select_model(pd.read_csv(CV_PATH, index_col="model"))
    holdout, tables = pd.read_parquet(HOLDOUT_PATH), load_raw_tables()
    for name, figure in {
        "readme_payday": payday_curve(), "readme_families": family_effects(),
        "readme_forecast": forecast(holdout, best, tables["train"]),
        "readme_promotions": broken_promotions(tables),
    }.items():
        plots.save(figure, name)
        print(f"reports/figures/{name}.png")


if __name__ == "__main__":
    main()
