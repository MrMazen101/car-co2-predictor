# Car CO2 Predictor: Linear Regression from Scratch

![tests](https://github.com/MrMazen101/car-co2-predictor/actions/workflows/tests.yml/badge.svg)

Predicts the CO2 emissions of a car with a linear regression trained by gradient descent. The training algorithm is
written with NumPy only.

![Dashboard](docs/dashboard.png)

## Results

Tested on 214 cars the model did not train on:

| Features | R² | Average miss |
|---|---|---|
| Engine size | 0.720 | 25.6 g/km |
| Engine, cylinders and fuel consumption | 0.860 | 18.0 g/km |
| **All of these and fuel type** | **0.993** | **3.5 g/km** |

The predictions match scikit-learn's exact solution to within 0.001 g/km.

![Training and fuel types](docs/results.png)

Fuel type makes the difference: a litre of diesel, petrol and ethanol each release a different amount of CO2, so every
fuel follows its own line.

## How it works

[`regression.py`](regression.py) scales the features, starts with zero weights, and moves them against the slope of the
error 2,000 times. A learning rate that is too small needs far more steps, as the left chart shows.

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py     # dashboard
python cars.py           # print the results
```

## Tests

```bash
pip install pytest
pytest
```

## Data

2014 [fuel consumption ratings](https://open.canada.ca/data/en/dataset/98f1a129-f628-4ce4-b24d-6f16bf24dd64) from
Natural Resources Canada, 1,067 cars.
