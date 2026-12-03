import pytest
from sklearn.dummy import DummyRegressor


@pytest.fixture
def fitted_dummy():
    model = DummyRegressor(strategy="constant", constant=2.0)
    model.fit([[0] * 8, [1] * 8], [2.0, 2.0])
    return model
