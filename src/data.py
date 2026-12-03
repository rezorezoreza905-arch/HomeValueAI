import pandas as pd
from sklearn.datasets import fetch_california_housing

from src.config import FEATURES, TARGET


def load_dataset() -> tuple[pd.DataFrame, pd.Series]:
    """Load the public California Housing dataset from scikit-learn."""
    bunch = fetch_california_housing(as_frame=True)
    frame = bunch.frame.copy()
    X = frame[FEATURES].copy()
    y = frame[TARGET].copy()
    return X, y
