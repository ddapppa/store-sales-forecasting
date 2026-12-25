"""Tes inti: tidak ada kebocoran masa depan, kalender benar, dan metrik benar."""

import numpy as np
import pandas as pd
import pytest

from conftest import make_builder
from src import config
from src.data import not_sold_days, stable_start
from src.effects import add_effect_flags, estimate_effects
from src.features import feature_columns
from src.modeling.baselines import seasonal_naive
from src.modeling.ensemble import (
    COMPONENTS, combine, forecast_components, forecast_ensemble, predict_family_models, train_family_models,
)
from src.modeling.evaluate import bias, rmsle, wape
from src.modeling.recursive_model import (
    DailyFeatures, forecast_recursive, predict_recursive, train_recursive, validate_recursive,
)
from src.modeling.tabular_models import TABULAR_MODELS, build_folds, cross_validate, predict, train_model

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
    original, altered = builder.build(ORIGIN, extended=True), altered_builder.build(ORIGIN, extended=True)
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
    original = builder.build_training_set(ORIGIN, n_origins=2, extended=True)
    altered = altered_builder.build_training_set(ORIGIN, n_origins=2, extended=True)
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


def test_family_models_predict_every_row(builder):
    train, valid = build_folds(builder, [ORIGIN], n_origins=5)[ORIGIN]
    models, curve = train_family_models(train, 5, valid)
    prediction = predict_family_models(models, valid)
    assert set(models) == {"BEVERAGES", "BOOKS"} and len(curve) == 5
    assert curve[-1] == pytest.approx(rmsle(valid["sales"], prediction), abs=1e-3)


def test_recursive_model_ignores_future_sales(builder, altered_builder):
    """Model berantai memakai tebakannya sendiri sebagai riwayat, bukan penjualan yang sebenarnya."""
    forecasts = [forecast_recursive(source, ORIGIN, rounds=20) for source in (builder, altered_builder)]
    np.testing.assert_array_equal(*forecasts)


def test_recursive_forecast_follows_the_row_order_of_the_feature_table(builder):
    frame = builder.build(ORIGIN).assign(prediction=forecast_recursive(builder, ORIGIN, rounds=20))
    features = DailyFeatures(builder, ORIGIN)
    matrix = predict_recursive(features, train_recursive(features, rounds=20))
    for i, row in builder.panel.series.iterrows():
        rows = frame[(frame["store_nbr"] == row["store_nbr"]) & (frame["family"] == row["family"])]
        np.testing.assert_allclose(rows.sort_values("date")["prediction"], matrix[i])


def test_recursive_validation_scores_every_setting(builder):
    table = validate_recursive(builder, ORIGIN, rounds=(5, 20))
    assert list(table.index) == [5, 20] and np.isfinite(table).all(axis=None)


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
