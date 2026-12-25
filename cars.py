"""Predict the CO2 emissions of cars: python cars.py"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

from regression import LinearRegressionGD

ROOT = Path(__file__).resolve().parent
FUELS = {"X": "Regular petrol", "Z": "Premium petrol", "D": "Diesel", "E": "Ethanol (E85)"}
NUMBERS = ["ENGINESIZE", "CYLINDERS", "FUELCONSUMPTION_COMB"]
FEATURE_SETS = {
    "Engine size": ["ENGINESIZE"],
    "Engine, cylinders and consumption": NUMBERS,
    "All of these and fuel type": NUMBERS + ["DIESEL", "ETHANOL"],
}


def load_cars():
    cars = pd.read_csv(ROOT / "data" / "fuel_consumption.csv")
    return cars.assign(DIESEL=(cars["FUELTYPE"] == "D").astype(int), ETHANOL=(cars["FUELTYPE"] == "E").astype(int))


def split(cars):
    return train_test_split(cars, test_size=0.2, random_state=0)


def compare(cars):
    """Test each set of features on cars the model has not seen, next to scikit-learn's exact solution."""
    train, test = split(cars)
    rows = {}
    for name, features in FEATURE_SETS.items():
        ours = LinearRegressionGD().fit(train[features], train["CO2EMISSIONS"])
        exact = LinearRegression().fit(train[features], train["CO2EMISSIONS"])
        predicted = ours.predict(test[features])
        rows[name] = {
            "r2": r2_score(test["CO2EMISSIONS"], predicted),
            "average_miss": mean_absolute_error(test["CO2EMISSIONS"], predicted),
            "difference_from_scikit_learn": float(np.abs(predicted - exact.predict(test[features])).max()),
        }
    return pd.DataFrame(rows).T


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cars = load_cars()
    print(f"Cars: {len(cars)}, average {cars['CO2EMISSIONS'].mean():.0f} g/km")
    print(compare(cars).to_string(float_format="{:.4f}".format))
    full = FEATURE_SETS["All of these and fuel type"]
    print(dict(zip(full, LinearRegressionGD().fit(cars[full], cars["CO2EMISSIONS"]).coef_.round(1))))

    figure, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2))
    for rate, color in [(0.01, "#94a3b8"), (0.1, "#2563eb"), (1.0, "#f97316")]:
        model = LinearRegressionGD(rate, 200).fit(cars[["ENGINESIZE"]], cars["CO2EMISSIONS"])
        left.plot(model.cost_history_, color=color, label=f"Learning rate {rate}")
    left.set(xlabel="Step", ylabel="Mean squared error", yscale="log", title="Gradient descent finding the line")
    left.legend()
    for fuel, color in [("X", "#2563eb"), ("Z", "#60a5fa"), ("D", "#111827"), ("E", "#f97316")]:
        group = cars[cars["FUELTYPE"] == fuel]
        right.scatter(group["FUELCONSUMPTION_COMB"], group["CO2EMISSIONS"], s=12, color=color, label=FUELS[fuel])
    right.set(xlabel="Fuel consumption (L/100 km)", ylabel="CO2 (g/km)", title="Each fuel has its own line")
    right.legend()
    for axis in (left, right):
        axis.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()
    (ROOT / "docs").mkdir(exist_ok=True)
    figure.savefig(ROOT / "docs" / "results.png", dpi=130)


if __name__ == "__main__":
    main()
