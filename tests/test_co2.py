import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.linear_model import LinearRegression
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cars import FEATURE_SETS, compare, load_cars  # noqa: E402
from regression import LinearRegressionGD  # noqa: E402


def test_finds_a_known_line():
    X = np.array([[50], [60], [70], [80], [90]])
    model = LinearRegressionGD().fit(X, 3 * X[:, 0] + 7)
    assert model.coef_[0] == pytest.approx(3)
    assert model.intercept_ == pytest.approx(7)


def test_error_never_goes_up():
    cars = load_cars()
    history = LinearRegressionGD().fit(cars[["ENGINESIZE"]], cars["CO2EMISSIONS"]).cost_history_
    assert (np.diff(history) <= 1e-6).all()


@pytest.mark.parametrize("features", FEATURE_SETS.values(), ids=FEATURE_SETS.keys())
def test_matches_scikit_learn(features):
    cars = load_cars()
    ours = LinearRegressionGD().fit(cars[features], cars["CO2EMISSIONS"])
    exact = LinearRegression().fit(cars[features], cars["CO2EMISSIONS"])
    assert np.allclose(ours.predict(cars[features]), exact.predict(cars[features].to_numpy()), atol=0.5)


def test_constant_column_is_harmless():
    model = LinearRegressionGD().fit([[1, 5], [2, 5], [3, 5]], [2, 4, 6])
    assert model.predict([[4, 5]])[0] == pytest.approx(8)


def test_fuel_type_improves_the_prediction():
    scores = compare(load_cars())["r2"]
    assert scores.is_monotonic_increasing
    assert scores.iloc[-1] > 0.98


def test_dashboard_reacts_to_consumption():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not app.exception
    before = int(app.metric[0].value.split()[0])
    app.sidebar.slider[1].set_value(15.0).run()
    assert not app.exception
    assert int(app.metric[0].value.split()[0]) > before + 50
