import altair as alt
import pandas as pd
import streamlit as st

from cars import FEATURE_SETS, FUELS, load_cars
from regression import LinearRegressionGD

FEATURES = FEATURE_SETS["All of these and fuel type"]

st.set_page_config(page_title="Car CO2 Predictor", page_icon="🚗", layout="wide")


@st.cache_resource
def prepare():
    cars = load_cars()
    return cars, LinearRegressionGD().fit(cars[FEATURES], cars["CO2EMISSIONS"])


cars, model = prepare()
st.title("🚗 Car CO2 Predictor")
st.write("Estimates the CO2 emissions of a car with a linear regression written from scratch.")

st.sidebar.header("Car details")
fuel = st.sidebar.selectbox("Fuel", list(FUELS), format_func=FUELS.get)
engine = st.sidebar.slider("Engine size (litres)", 1.0, 8.4, 2.0, 0.1)
cylinders = st.sidebar.select_slider("Cylinders", sorted(cars["CYLINDERS"].unique()), 4)
consumption = st.sidebar.slider("Fuel consumption (L/100 km)", 4.7, 25.8, 8.5, 0.1)

car = pd.DataFrame([[engine, cylinders, consumption, int(fuel == "D"), int(fuel == "E")]], columns=FEATURES)
emissions = float(model.predict(car)[0])
cleaner = (cars["CO2EMISSIONS"] > emissions).mean()

cells = st.columns(3)
cells[0].metric("Predicted CO2", f"{emissions:.0f} g/km")
cells[1].metric("Average car in the data", f"{cars['CO2EMISSIONS'].mean():.0f} g/km")
cells[2].metric("Cleaner than", f"{cleaner:.0%} of cars")

scale = alt.Scale(domain=list(FUELS.values()), range=["#2563eb", "#93c5fd", "#111827", "#f97316"])
axes = {
    "x": alt.X("FUELCONSUMPTION_COMB:Q", title="Fuel consumption (L/100 km)"),
    "y": alt.Y("CO2EMISSIONS:Q", title="CO2 (g/km)"),
}
others = alt.Chart(cars.assign(Fuel=cars["FUELTYPE"].map(FUELS))).mark_circle(size=45, opacity=0.6).encode(
    color=alt.Color("Fuel:N", title=None, scale=scale, legend=alt.Legend(orient="bottom")),
    tooltip=["MAKE:N", "MODEL:N", "Fuel:N", "CO2EMISSIONS:Q"], **axes,
)
yours = pd.DataFrame({"FUELCONSUMPTION_COMB": [consumption], "CO2EMISSIONS": [emissions], "label": ["Your car"]})
marker = alt.Chart(yours).mark_point(shape="diamond", size=260, filled=True, color="#dc2626", stroke="white", opacity=1)
label = alt.Chart(yours).mark_text(dx=12, dy=42, align="left", fontSize=15, fontWeight="bold", color="#dc2626")
st.altair_chart((others + marker.encode(**axes) + label.encode(text="label:N", **axes)).properties(height=420),
                use_container_width=True)
