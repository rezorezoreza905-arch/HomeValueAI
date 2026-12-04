# HomeValue AI — House Price Prediction

A modular machine-learning project that estimates California district median house values from the scikit-learn California Housing dataset.

> **Important:** This is an educational/demo model, not a property appraisal or financial valuation. The dataset contains historical district-level median values, not live individual-property transaction prices.

## Features
- Reproducible training pipeline with a held-out test set
- Baseline comparison: DummyRegressor, RandomForestRegressor, HistGradientBoostingRegressor
- Preprocessing and model packaged together in a single artifact
- Evaluation metrics: MAE, RMSE, R²
- Streamlit dashboard for interactive predictions and model information
- Basic input validation and automated tests

## 1. Requirements
Python 3.10–3.12 is recommended.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

## 2. Train the model

The first run downloads the California Housing dataset through scikit-learn.

```bash
python -m src.train
```

This creates:
- `artifacts/house_price_pipeline.joblib`
- `artifacts/metrics.json`
- `artifacts/feature_importance.csv` (when supported)

## 3. Run the dashboard

```bash
streamlit run app/dashboard.py
```

## 4. Run tests

```bash
pytest
```

## Dataset and target
The dataset has 20,640 rows and eight numeric features describing California census block groups. The target is median house value in units of **$100,000**. The app converts the model output to USD for display.

Features:
- `MedInc`: median income in the block group
- `HouseAge`: median house age
- `AveRooms`: average rooms per household
- `AveBedrms`: average bedrooms per household
- `Population`: block-group population
- `AveOccup`: average household occupancy
- `Latitude`, `Longitude`: geographic coordinates

## Project layout

```text
HomeValueAI/
├── app/
│   └── dashboard.py
├── artifacts/              # generated after training
├── data/                   # optional local data
├── docs/
│   └── ROADMAP_FA.md
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data.py
│   ├── modeling.py
│   ├── train.py
│   └── predict.py
├── tests/
│   ├── conftest.py
│   └── test_prediction.py
├── .gitignore
└── requirements.txt
```

## Next production steps
1. Add FastAPI endpoints around `src.predict`.
2. Keep Streamlit as a prototype UI or replace it with a separate frontend.
3. Add request logging, authentication, rate limiting, monitoring and model versioning.
4. Retrain on a legally usable, current dataset relevant to the intended country/market.
5. Add geographic/time-based validation before making real-world claims.

## Limitations
- California-only historical data; it should not be used to price homes in Germany, Iran, or other regions.
- District-level averages are not individual-home valuations.
- The model may inherit historical geographic and socioeconomic biases.
- Predictions outside the training distribution can be unreliable.


## International web app (development branch)

The `international-web` branch adds a responsive browser frontend and a FastAPI service.

### Run locally

Install the project dependencies, then start the combined website and API from the repository root:

```bash
pip install -r requirements.txt
uvicorn backend.main:app --reload
```

Open http://127.0.0.1:8000. API health: http://127.0.0.1:8000/api/health. API docs: http://127.0.0.1:8000/docs.

The web form currently supports **California only**. Germany and Canada are displayed as coming soon and do not accept predictions. The API loads the existing `artifacts/house_price_pipeline.joblib` file, so keep that tracked model artifact available in the deployment.

### Deploy

A Render blueprint is included in `render.yaml`. Connect this GitHub repository, select the `international-web` branch, and deploy the blueprint. The service builds from the root and starts the FastAPI app.

Do not describe the current output as a live property valuation: the underlying training data are historical California census-district aggregates. Country expansion requires suitable local datasets, retraining, and independent validation first.
