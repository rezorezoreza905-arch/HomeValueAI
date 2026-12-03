import pytest
from src.predict import predict_price, validate_input

VALID = {
    "MedInc": 5.0, "HouseAge": 20.0, "AveRooms": 5.0,
    "AveBedrms": 1.0, "Population": 1000.0, "AveOccup": 3.0,
    "Latitude": 37.5, "Longitude": -119.5,
}


def test_validate_input_returns_one_row():
    frame = validate_input(VALID)
    assert frame.shape == (1, 8)


def test_missing_feature_is_rejected():
    with pytest.raises(ValueError, match="Missing features"):
        validate_input({"MedInc": 5})


def test_invalid_coordinates_are_rejected():
    values = {**VALID, "Latitude": 120}
    with pytest.raises(ValueError, match="Latitude"):
        validate_input(values)


def test_prediction_converts_target_units(fitted_dummy):
    estimate = predict_price(VALID, model=fitted_dummy)
    assert estimate == pytest.approx(200_000)
