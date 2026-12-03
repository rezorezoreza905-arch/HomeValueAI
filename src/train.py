import json
import joblib
import pandas as pd

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

from src.config import (
    ARTIFACTS_DIR, FEATURES, IMPORTANCE_PATH, METRICS_PATH,
    MODEL_PATH, RANDOM_STATE, TEST_SIZE, TARGET_UNIT_USD,
)
from src.data import load_dataset
from src.modeling import build_candidates


def regression_metrics(y_true, y_pred) -> dict:
    return {
        "mae_usd": float(mean_absolute_error(y_true, y_pred) * TARGET_UNIT_USD),
        "rmse_usd": float(mean_squared_error(y_true, y_pred) ** 0.5 * TARGET_UNIT_USD),
        "r2": float(r2_score(y_true, y_pred)),
    }


def main() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    X, y = load_dataset()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    results = {}
    fitted = {}
    for name, pipeline in build_candidates(RANDOM_STATE).items():
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)
        results[name] = regression_metrics(y_test, predictions)
        fitted[name] = pipeline
        print(f"{name}: {results[name]}")

    # Exclude the deliberately simple baseline from winner selection.
    winner_name = max(
        ("random_forest", "hist_gradient_boosting"),
        key=lambda name: results[name]["r2"],
    )
    winner = fitted[winner_name]

    joblib.dump(winner, MODEL_PATH)
    report = {
        "selected_model": winner_name,
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "target_unit": "USD (converted from $100,000 units)",
        "dataset": "California Housing (scikit-learn)",
        "metrics": results,
        "features": FEATURES,
    }
    METRICS_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    model = winner.named_steps["model"]
    if hasattr(model, "feature_importances_"):
        importance = pd.DataFrame({
            "feature": FEATURES,
            "importance": model.feature_importances_,
        }).sort_values("importance", ascending=False)
        importance.to_csv(IMPORTANCE_PATH, index=False)

    print(f"Selected model: {winner_name}")
    print(f"Saved model to: {MODEL_PATH}")


if __name__ == "__main__":
    main()
