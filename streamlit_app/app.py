"""Demo prakiraan penjualan toko. Jalankan: streamlit run streamlit_app/app.py"""

import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.effects import EFFECT_LABELS
from src.modeling.evaluate import score

DATA_DIR = Path(__file__).resolve().parent / "data"
BLUE, ORANGE, RED, NEUTRAL = "#257de0", "#f47230", "#ec4647", "#c4c4c4"
ACTUAL = "#7b838f"  # terbaca di mode terang maupun gelap
ALL = "Semua"
NAIVE = "Minggu lalu"
MODELS = ("Prophet", "Ridge", "LightGBM", "XGBoost", "CatBoost",
          "Ridge per kategori", "Jaringan saraf", "Model gabungan")
SELECTABLE = MODELS[1:]


@st.cache_data
def load_data() -> dict[str, pd.DataFrame]:
    return {
        "history": pd.read_parquet(DATA_DIR / "history.parquet"),
        "holdout": pd.read_parquet(DATA_DIR / "holdout_predictions.parquet"),
        "future": pd.read_parquet(DATA_DIR / "future_forecast.parquet"),
        "stores": pd.read_csv(DATA_DIR / "stores.csv"),
        "cv": pd.read_csv(DATA_DIR / "cv_rmsle.csv", index_col="model"),
        "overall": pd.read_csv(DATA_DIR / "effects_overall.csv", index_col="effect"),
        "families": pd.read_csv(DATA_DIR / "effects_by_family.csv"),
        "payday": pd.read_csv(DATA_DIR / "payday_curve.csv", index_col="days_since_payday"),
    }


def number(value: float) -> str:
    return f"{value:,.0f}".replace(",", ".")


def percent(value: float, signed: bool = True) -> str:
    return (f"{value * 100:+.1f}%" if signed else f"{value * 100:.1f}%").replace(".", ",")


def decimal(value: float) -> str:
    return f"{value:.4f}".replace(".", ",")


def style(figure: go.Figure, height: int = 420) -> go.Figure:
    figure.update_layout(
        template="plotly_white", height=height, margin=dict(l=10, r=10, t=30, b=10),
        legend=dict(orientation="h", y=1.1, x=0), separators=",.",
    )
    return figure


def select_rows(frame: pd.DataFrame, store, family) -> pd.DataFrame:
    if store != ALL:
        frame = frame[frame["store_nbr"] == store]
    return frame if family == ALL else frame[frame["family"] == family]


def forecast_tab(data: dict[str, pd.DataFrame], best: str) -> None:
    stores = data["stores"].set_index("store_nbr")
    left, middle, right = st.columns([2, 2, 3])
    store = left.selectbox(
        "Toko", [ALL, *stores.index],
        format_func=lambda s: "Semua toko" if s == ALL else f"Toko {s} - {stores.loc[s, 'city']}",
    )
    family = middle.selectbox(
        "Kategori", [ALL, *sorted(data["holdout"]["family"].unique())],
        format_func=lambda f: "Semua kategori" if f == ALL else f,
    )
    period = right.radio(
        "Periode", ["Data uji (31 Jul - 15 Agu 2017)", "Hari depan (16 - 31 Agu 2017)"],
        horizontal=True, help="Pada data uji, prediksi bisa dibandingkan dengan kenyataan.",
    )
    testing = period.startswith("Data uji")

    source = select_rows(data["holdout"] if testing else data["future"], store, family)
    column = best if testing else "prediction"
    daily = source.groupby("date")[[column, NAIVE, "sales"] if testing else [column]].sum()
    history = select_rows(data["history"], store, family).groupby("date")["sales"].sum()
    past = history[history.index < daily.index[0]].tail(42)

    previous = past.tail(len(daily)).sum()
    cards = st.columns(3)
    cards[0].metric("Total prediksi 16 hari", number(daily[column].sum()),
                    percent(daily[column].sum() / previous - 1) + " dari 16 hari sebelumnya"
                    if previous > 0 else None)
    if testing:
        if source["sales"].sum() > 0:
            model_error = score(source["sales"], source[best])["WAPE"]
            naive_error = score(source["sales"], source[NAIVE])["WAPE"]
            cards[1].metric(f"Kesalahan {best} (WAPE)", percent(model_error, signed=False),
                            help="Total selisih per toko, kategori, dan hari dibagi total penjualan.")
            cards[2].metric("Kesalahan tebakan minggu lalu", percent(naive_error, signed=False))
        else:
            cards[1].info("Tidak ada penjualan pada pilihan ini.")
    else:
        busiest = daily[column].idxmax()
        cards[1].metric("Hari teramai", busiest.strftime("%d-%m-%Y"))
        cards[2].metric("Prediksi hari teramai", number(daily[column].max()))

    figure = go.Figure()
    actual = pd.concat([past, daily["sales"]]) if testing else past
    figure.add_scatter(x=actual.index, y=actual, name="Kenyataan", line=dict(color=ACTUAL, width=2.5))
    if testing:
        figure.add_scatter(x=daily.index, y=daily[NAIVE], name="Tebakan minggu lalu",
                           line=dict(color=ORANGE, width=2))
    figure.add_scatter(x=daily.index, y=daily[column], name=f"Prediksi {best}",
                       line=dict(color=BLUE, width=3))
    figure.add_vline(x=daily.index[0] - pd.Timedelta(hours=12), line=dict(color=NEUTRAL, width=1))
    figure.update_traces(hovertemplate="%{y:,.0f}")
    figure.update_layout(hovermode="x unified")
    figure.update_yaxes(rangemode="tozero", title="Unit penjualan")
    st.plotly_chart(style(figure), width="stretch")

    table = daily.rename(columns={column: "Prediksi", NAIVE: "Tebakan minggu lalu", "sales": "Kenyataan"})
    table.index = table.index.strftime("%Y-%m-%d").rename("Tanggal")
    with st.expander("Lihat angka per hari"):
        st.dataframe(table.round(0), width="stretch")
        st.download_button("Unduh CSV", table.to_csv(), "prakiraan.csv", "text/csv")


def effects_tab(data: dict[str, pd.DataFrame]) -> None:
    overall = data["overall"]
    for card, (effect, label) in zip(st.columns(len(EFFECT_LABELS)), EFFECT_LABELS.items()):
        row = overall.loc[effect]
        card.metric(label, percent(row["uplift"]),
                    help=f"Rentang kepercayaan 95%: {percent(row['ci_low'])} s.d. {percent(row['ci_high'])}")

    effect = st.selectbox("Efek per kategori", list(EFFECT_LABELS), format_func=EFFECT_LABELS.get)
    table = data["families"].query("effect == @effect").sort_values("uplift")
    colors = [NEUTRAL if not proven else BLUE if uplift > 0 else RED
              for uplift, proven in zip(table["uplift"], table["significant"])]
    bars = go.Figure(go.Bar(
        x=table["uplift"], y=table["family"], orientation="h", marker_color=colors,
        customdata=table[["ci_low", "ci_high"]],
        hovertemplate="%{y}: %{x:+.1%}<br>Rentang: %{customdata[0]:+.1%} s.d. %{customdata[1]:+.1%}<extra></extra>",
    ))
    bars.update_xaxes(tickformat="+.0%")
    st.plotly_chart(style(bars, 780), width="stretch")
    st.caption("Biru = naik, merah = turun, abu-abu = belum cukup bukti.")

    st.subheader("Kapan orang belanja setelah gajian?")
    curve = data["payday"]
    line = go.Figure(go.Scatter(
        x=["Gajian" if day == 0 else f"H+{day}" for day in curve.index], y=curve["uplift"],
        mode="lines+markers", line=dict(color=BLUE, width=3), marker=dict(size=9),
        hovertemplate="%{x}: %{y:+.1%}<extra></extra>",
    ))
    line.update_yaxes(tickformat="+.0%", title="Dibanding H+10")
    st.plotly_chart(style(line, 340), width="stretch")


def models_tab(data: dict[str, pd.DataFrame], best: str) -> None:
    holdout = data["holdout"]
    names = [NAIVE, "Rata-rata 4 minggu", *MODELS]
    final = pd.DataFrame({name: score(holdout["sales"], holdout[name]) for name in names}).T
    table = final.assign(Validasi=data["cv"]["mean"]).sort_values("RMSLE")
    ordered = table["RMSLE"][::-1]
    bars = go.Figure(go.Bar(
        x=ordered, y=ordered.index, orientation="h", text=[f"{value:.3f}".replace(".", ",") for value in ordered],
        textposition="outside", marker_color=[BLUE if name == best else NEUTRAL for name in ordered.index],
        hovertemplate="%{y}: %{x:.4f}<extra></extra>",
    ))
    bars.update_xaxes(title="RMSLE pada data uji (makin kecil makin baik)")
    st.plotly_chart(style(bars, 420), width="stretch")
    st.dataframe(
        table[["Validasi", "RMSLE", "WAPE", "Bias"]].rename(
            columns={"Validasi": "RMSLE validasi", "RMSLE": "RMSLE data uji"}
        ).style.format({"RMSLE validasi": decimal, "RMSLE data uji": decimal,
                        "WAPE": lambda value: percent(value, signed=False), "Bias": percent}),
        width="stretch",
    )
    st.caption(f"{best} dipilih dari hasil validasi, bukan dari data uji. Model gabungan adalah rata-rata "
               "LightGBM, yang menebak tiap toko dan kategori sendiri-sendiri, dan jaringan saraf kecil, yang "
               "menebak 33 kategori satu toko sekaligus. Ridge per kategori adalah model garis lurus yang "
               "tebakannya juga dipakai sebagai fitur oleh model lain.")


def main() -> None:
    st.set_page_config(page_title="Prakiraan Penjualan Toko", page_icon=":bar_chart:", layout="wide")
    st.title("Prakiraan Penjualan Toko")
    st.caption("Studi kasus supermarket Favorita, Ekuador: 54 toko, 33 kategori, 16 hari ke depan.")
    if not (DATA_DIR / "future_forecast.parquet").exists():
        st.error("Data demo belum ada. Jalankan dulu: python scripts/build_app_data.py")
        st.stop()
    data = load_data()
    best = data["cv"].loc[list(SELECTABLE), "mean"].idxmin()
    forecast, effects, models = st.tabs(["Prakiraan", "Efek hari raya dan gajian", "Perbandingan model"])
    with forecast:
        forecast_tab(data, best)
    with effects:
        effects_tab(data)
    with models:
        models_tab(data, best)


if __name__ == "__main__":
    main()
