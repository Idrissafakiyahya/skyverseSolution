# Skyverse Solutions — Groundnut Machine Intelligence

A Streamlit monitoring and AI decision-support prototype for Skyverse's groundnut processing machines.

## Features

- Industrial machine monitoring dashboard
- Machine behaviour recognition
- Anomaly detection
- Workload and load-level estimation
- Predictive maintenance insights
- Temperature forecasting and operating recommendations
- Live sensor demonstration data
- Machine operator assignments and work records
- Sack and revenue tracking
- Maintenance and reporting views

## Run locally

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open the local URL shown by Streamlit.

## Streamlit Cloud

1. Push this repository to GitHub.
2. Open Streamlit Community Cloud.
3. Create a new app.
4. Select this repository and the `main` branch.
5. Set the main file path to `app.py`.
6. Deploy.

## Files

- `app.py` — Streamlit dashboard
- `machine_ai.py` — inference and recommendation engine
- `machine_fe.py` — feature engineering
- `machine_models.joblib` — trained model bundle
- `dataset/machine_sensor_features_test.csv` — demo sensor dataset
- `requirements.txt` — Python dependencies
