from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_candidates(random_state: int = 42) -> dict:
    """Return comparable regression pipelines, including a simple baseline."""
    preprocessing = [
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]

    return {
        "dummy_baseline": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", DummyRegressor(strategy="median")),
        ]),
        "random_forest": Pipeline(preprocessing + [
            ("model", RandomForestRegressor(
                n_estimators=350,
                min_samples_leaf=2,
                max_features=1.0,
                n_jobs=-1,
                random_state=random_state,
            )),
        ]),
        "hist_gradient_boosting": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", HistGradientBoostingRegressor(
                learning_rate=0.08,
                max_iter=250,
                max_leaf_nodes=31,
                l2_regularization=0.1,
                random_state=random_state,
            )),
        ]),
    }
