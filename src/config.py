from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "house_price_pipeline.joblib"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"
IMPORTANCE_PATH = ARTIFACTS_DIR / "feature_importance.csv"

RANDOM_STATE = 42
TEST_SIZE = 0.20

FEATURES = [
    "MedInc", "HouseAge", "AveRooms", "AveBedrms",
    "Population", "AveOccup", "Latitude", "Longitude",
]
TARGET = "MedHouseVal"
TARGET_UNIT_USD = 100_000
