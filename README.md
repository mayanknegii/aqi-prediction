# AQI Prediction Using Linear Regression

A machine learning demonstration that predicts next-day Air Quality Index using current-day AQI, temperature, humidity and wind speed.

## Workflow
- Load daily observations and construct a next-day target.
- Split observations chronologically (80% training, 20% testing).
- Train a linear regression model and compare with a persistence baseline.
- Evaluate mean absolute error and R-squared; plot predictions.

## Run
```sh
pip install -r requirements.txt
python main.py
```
To regenerate the included synthetic dataset, run `python generate_sample.py`. To use your own data, run `python main.py --data your_data.csv` with columns `date`, `aqi`, `temperature` (°C), `humidity` (%), and `wind_speed` (m/s). Use consecutive daily observations.

## Data and limitations
`sample_aqi.csv` is reproducible synthetic data, not real air-quality measurements. Results demonstrate the workflow only; they do not establish real-world forecasting accuracy. This is not a tool for health or safety decisions.
