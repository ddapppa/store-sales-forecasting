"""Tes inti: tidak ada kebocoran masa depan, kalender benar, dan metrik benar."""

import numpy as np
import pandas as pd
import pytest

from conftest import make_builder
from src import config
from src.data import SalesPanel, build_panel, mark_closed_days, not_sold_days, repair_promotions, stable_start
from src.effects import add_effect_flags, estimate_effects
from src.features import feature_columns
from src.modeling import tabular_models
from src.modeling.baselines import seasonal_naive
from src.modeling.ensemble import COMPONENTS, combine, forecast_components, forecast_ensemble
from src.modeling.evaluate import bias, rmsle, wape
from src.modeling.family_ridge import forecast_family_ridge, validate_family_ridge
from src.modeling.neural_model import StoreDays, forecast_neural
from src.modeling.tabular_models import (
    TABULAR_MODELS, build_folds, cross_validate, predict, train_model, use_gpu,
)

ORIGIN = pd.Timestamp(config.HOLDOUT_ORIGIN)


@pytest.fixture(scope="session")
def altered_builder(tables):
    """Data yang sama, tetapi semua angka mulai origin diganti dengan angka ngawur."""
    changed = {name: table.copy() for name, table in tables.items()}
    for name, column in (("train", "sales"), ("transactions", "transactions"), ("oil", "dcoilwtico")):
        future = changed[name]["date"] >= ORIGIN
        changed[name][column] = changed[name][column].astype(float).mask(future, 99_999.0)
    return make_builder(changed)


def test_features_ignore_everything_after_origin(builder, altered_builder):
    """Ubah semua angka mulai origin; fitur tidak boleh ikut berubah."""
    original, altered = builder.build(ORIGIN), altered_builder.build(ORIGIN)
    columns = feature_columns(original)
    # Toleransi hanya untuk pembulatan float32.
    pd.testing.assert_frame_equal(original[columns], altered[columns], rtol=0, atol=1e-5)
    assert not original["sales"].equals(altered["sales"])


def test_training_targets_end_before_origin(builder):
    training = builder.build_training_set(ORIGIN, n_origins=3)
    assert training["date"].max() == ORIGIN - pd.Timedelta(days=1)
    assert "sales" not in feature_columns(training)


def test_training_set_ignores_everything_after_origin(builder, altered_builder):
    """Origin yang sangat baru ikut dilatih; penjualan sejak `origin` tetap tidak boleh bocor."""
    original = builder.build_training_set(ORIGIN, n_origins=2)
    altered = altered_builder.build_training_set(ORIGIN, n_origins=2)
    assert original["origin"].max() > ORIGIN - pd.Timedelta(days=config.HORIZON)
    pd.testing.assert_frame_equal(original, altered, rtol=0, atol=1e-5)


def test_recent_rows_weigh_more(builder):
    training = builder.build_training_set(ORIGIN, n_origins=5)
    weights = training.groupby("origin")["weight"].first()
    assert weights.is_monotonic_increasing and weights.between(0, 1).all()
    assert "weight" not in feature_columns(training)


def test_future_forecast_has_features_but_no_target(builder):
    frame = builder.build("2017-08-16")
    assert frame["sales"].isna().all()
    assert len(frame) == 4 * config.HORIZON


def test_transferred_holiday_moves_to_new_date(builder):
    assert builder.calendar.loc["2017-08-10", "is_holiday"] == 0
    assert builder.calendar.loc["2017-08-11", "is_holiday"] == 1


def test_local_holiday_only_applies_to_its_city(builder):
    day = builder.panel.position("2017-07-25")
    stores = builder.panel.series["store_nbr"].to_numpy()
    assert (builder.local_holiday[stores == 2, day] == 1).all()
    assert (builder.local_holiday[stores == 1, day] == 0).all()


def test_seasonal_naive_repeats_last_known_week(builder):
    prediction = seasonal_naive(builder.panel, ORIGIN)
    start = builder.panel.position(ORIGIN)
    last_week = builder.panel.sales[:, start - 7 : start]
    np.testing.assert_allclose(prediction[:, :7], last_week)
    np.testing.assert_allclose(prediction[:, 7:14], last_week)


def test_effect_regression_recovers_known_uplift(builder):
    """Tanam kenaikan gajian 20%, lalu pastikan regresi menemukannya kembali."""
    flags = add_effect_flags(builder.calendar)
    noise = np.random.default_rng(1).normal(0, 0.02, len(flags))
    sales = pd.Series(1000 * np.exp(noise) * (1 + 0.2 * flags["payday_window"]), index=flags.index)
    result = estimate_effects(sales, pd.Series(0.0, index=flags.index), flags).set_index("effect")
    assert result.loc["payday_window", "uplift"] == pytest.approx(0.20, abs=0.01)


def test_not_sold_days_are_separated_from_low_demand():
    """Nol serempak pada kategori ramai = tidak dijual; nol pada kategori sepi = wajar."""
    days = pd.date_range("2016-01-01", periods=60)
    busy, quiet = pd.Series(1000.0, index=days), pd.Series(2.0, index=days)
    busy.iloc[40] = quiet.iloc[40] = 0
    assert list(not_sold_days(busy)[lambda flag: flag].index) == [days[40]]
    assert not not_sold_days(quiet).any()


def test_closed_days_become_unrecorded(tables):
    """Toko tutup dan kategori yang dilarang dijual = tidak tercatat; nol biasa tetap nol."""
    sales = tables["train"].copy()
    alcohol_ban = (sales["date"] == "2017-04-01") & (sales["family"] == "BEVERAGES")
    store_closed = sales["date"].between("2016-08-15", "2016-08-20") & (sales["store_nbr"] == 1)
    ordinary_zero = (sales["date"] == "2017-03-01") & (sales["store_nbr"] == 2) & (sales["family"] == "BOOKS")
    sales.loc[alcohol_ban | store_closed | ordinary_zero, "sales"] = 0
    before = build_panel(sales)
    after = mark_closed_days(before)
    newly_missing = np.isnan(after.sales) & ~np.isnan(before.sales)
    assert newly_missing.sum() == alcohol_ban.sum() + store_closed.sum()
    assert np.isnan(after.sales[:, after.position("2017-04-01")]).sum() == 2
    assert (after.sales[:, after.position("2017-03-01")] == 0).sum() == 1
    np.testing.assert_array_equal(before.sales[~newly_missing], after.sales[~newly_missing])


def test_broken_promotion_day_is_replaced_by_its_neighbours():
    """Toko besar selalu berpromosi lebih banyak; satu hari dengan jumlah tinggi yang seragam = salah isi."""
    series = pd.MultiIndex.from_product([range(1, 11), ["BEVERAGES", "BOOKS"]], names=["store_nbr", "family"])
    series = series.to_frame(index=False)
    promo = np.tile(series["store_nbr"].to_numpy(float)[:, None], (1, 120))
    broken = promo.copy()
    broken[:, 100] = 12
    days = pd.date_range("2017-01-01", periods=120)
    repaired = repair_promotions(SalesPanel(series=series, dates=days, sales=promo, promo=broken))
    np.testing.assert_array_equal(repaired.promo, promo)


def test_stable_start_skips_unrecorded_period():
    days = pd.date_range("2015-01-01", periods=600)
    sales = pd.Series(np.where(np.arange(600) < 200, 1.0, 1000.0), index=days)
    assert days[200] <= stable_start(sales) <= days[214]


def test_metrics_on_known_values():
    assert rmsle([10, 20], [10, 20]) == 0
    assert wape([100, 100], [90, 120]) == pytest.approx(0.15)
    assert bias([100, 100], [90, 120]) == pytest.approx(0.05)


@pytest.mark.parametrize("name", TABULAR_MODELS)
def test_every_tabular_model_validates_and_predicts(builder, name):
    folds = build_folds(builder, [config.VALIDATION_ORIGINS[-1]], n_origins=5)
    table, setting = cross_validate(name, folds, max_rounds=5)
    train, valid = folds[config.VALIDATION_ORIGINS[-1]]
    model, columns = train_model(name, train, setting)
    prediction = predict(name, model, valid, columns)
    assert setting in table.index
    assert len(prediction) == len(valid)
    assert np.isfinite(prediction).all() and (prediction >= 0).all()


def test_shared_mode_uses_the_gpu_only_for_the_neural_model(monkeypatch):
    monkeypatch.setattr(tabular_models, "get_gpu_device_count", lambda: 1)
    for device, expected in (("", (True, True)), ("shared", (False, True)), ("cpu", (False, False))):
        monkeypatch.setenv("STORE_SALES_DEVICE", device)
        use_gpu.cache_clear()
        assert (use_gpu(), use_gpu(neural=True)) == expected
    use_gpu.cache_clear()


def test_family_ridge_ignores_future_sales(builder, altered_builder):
    forecasts = [forecast_family_ridge(source, ORIGIN, half_life=10) for source in (builder, altered_builder)]
    np.testing.assert_array_equal(*forecasts)


def test_family_ridge_learns_the_payday_uplift(builder):
    """Data buatan naik 30% pada hari gajian; prakiraan 15 Agustus harus ikut naik."""
    frame = builder.build(ORIGIN).assign(prediction=forecast_family_ridge(builder, ORIGIN, half_life=10))
    daily = frame[frame["family"] == "BEVERAGES"].groupby("date")["prediction"].mean()
    assert daily["2017-08-15"] / daily["2017-08-08"] == pytest.approx(1.3, abs=0.1)
    assert daily["2017-08-08"] == pytest.approx(200, rel=0.05)


def test_family_ridge_validation_scores_every_setting(builder):
    table = validate_family_ridge(builder, ORIGIN, half_lives=(5, 10))
    prediction = forecast_family_ridge(builder, ORIGIN, half_life=10)
    assert list(table.index) == [5, 10]
    assert table.loc[10].item() == pytest.approx(rmsle(builder.build(ORIGIN)["sales"], prediction))


def test_neural_model_ignores_future_sales(builder, altered_builder):
    forecasts = [forecast_neural(source, ORIGIN, seeds=(1,), steps=5) for source in (builder, altered_builder)]
    np.testing.assert_array_equal(*forecasts)


def test_neural_features_match_the_feature_table(builder):
    """Kolom pertama = rata-rata 28 hari terakhir, dan urutannya bisa dikembalikan ke urutan tabel fitur."""
    days = StoreDays(builder, ORIGIN)
    level = days.future()[0][:, :, 0].numpy().reshape(config.HORIZON, days.n_stores, days.n_families)
    frame = builder.build(ORIGIN)
    np.testing.assert_allclose(level[:, days.store, days.family].ravel(), frame["sales_mean_28"], rtol=1e-4)


def test_neural_model_learns_the_level_of_each_family(builder):
    frame = builder.build(ORIGIN).assign(prediction=forecast_neural(builder, ORIGIN, seeds=(1,), steps=60))
    assert np.isfinite(frame["prediction"]).all() and (frame["prediction"] >= 0).all()
    average = frame.groupby("family")["prediction"].mean()
    assert average["BEVERAGES"] == pytest.approx(210, rel=0.25)
    assert average["BOOKS"] == pytest.approx(5.3, rel=0.4)


def test_combined_model_averages_its_components(builder):
    settings = {name: 10 for name in COMPONENTS}
    parts = forecast_components(builder, ORIGIN, settings, n_origins=5)
    combined = forecast_ensemble(builder, ORIGIN, settings, n_origins=5)
    assert len(combined) == len(builder.build(ORIGIN))
    assert np.isfinite(combined).all() and (combined >= 0).all()
    np.testing.assert_allclose(combined, combine(*(parts[name] for name in COMPONENTS)))


def test_combined_forecast_averages_in_log_scale():
    np.testing.assert_allclose(combine(np.array([0.0, 9.0]), np.array([0.0, 99.0])), [0.0, np.sqrt(1000) - 1])


def test_new_year_is_not_used_for_training(builder):
    """1 Januari = toko tutup. Jika ikut dilatih, semua hari libur diprediksi hampir nol."""
    training = builder.build_training_set("2017-01-20", n_origins=5)
    assert pd.Timestamp("2017-01-02") in set(training["date"])
    assert pd.Timestamp("2017-01-01") not in set(training["date"])
