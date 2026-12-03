import joblib
import pandas as pd

from src.config import FEATURES, MODEL_PATH, TARGET_UNIT_USD


def load_model(path=MODEL_PATH):
    if not path.exists():
        raise FileNotFoundError(
            "Trained model not found. Run `python -m src.train` first."
        )
    return joblib.load(path)


def validate_input(values: dict) -> pd.DataFrame:
    missing = set(FEATURES) - set(values)
    if missing:
        raise ValueError(f"Missing features: {', '.join(sorted(missing))}")

    row = {name: float(values[name]) for name in FEATURES}
    if not all(pd.notna(value) for value in row.values()):
        raise ValueError("All input values must be finite numbers.")

    if row["MedInc"] <= 0 or row["AveRooms"] <= 0 or row["AveOccup"] <= 0:
        raise ValueError("Income, average rooms and occupancy must be positive.")
    if row["HouseAge"] < 0 or row["Population"] < 0 or row["AveBedrms"] < 0:
        raise ValueError("Age, population and bedrooms cannot be negative.")
    if not -90 <= row["Latitude"] <= 90:
        raise ValueError("Latitude must be between -90 and 90.")
    if not -180 <= row["Longitude"] <= 180:
        raise ValueError("Longitude must be between -180 and 180.")

    return pd.DataFrame([row], columns=FEATURES)


def predict_price(values: dict, model=None) -> float:
    """Return the predicted district median value in USD."""
    estimator = model if model is not None else load_model()
    features = validate_input(values)
    prediction_in_dataset_units = float(estimator.predict(features)[0])
    # California dataset target is expressed in units of $100,000.
    return max(0.0, prediction_in_dataset_units * TARGET_UNIT_USD)
