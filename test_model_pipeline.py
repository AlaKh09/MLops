import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier

from model_pipeline import (
    evaluate_model, load_model, predict, prepare_data, save_model, train_model,
)


@pytest.fixture
def small_data():
    rng = np.random.RandomState(0)
    X = rng.rand(40, 4)
    y = (X[:, 0] > 0.5).astype(int)
    return X, y


# prepare_data
def test_prepare_data_normal():
    X_train, X_test, y_train, y_test = prepare_data()
    assert len(X_train) > 0 and len(X_test) > 0
    assert len(X_train) == len(y_train)


def test_prepare_data_split_sizes():
    X_train, X_test, _, _ = prepare_data()
    assert len(X_train) > len(X_test)          # edge: train is the larger part


# train_model
def test_train_model_normal(small_data):
    X, y = small_data
    model = train_model(X, y)
    assert hasattr(model, "predict")


def test_train_model_empty_data():
    with pytest.raises(ValueError):            # edge: empty data
        train_model(np.empty((0, 4)), np.empty((0,)))


# save_model / load_model
def test_save_and_load_model(tmp_path, small_data):
    X, y = small_data
    model = train_model(X, y)
    path = tmp_path / "m.joblib"
    save_model(model, str(path))
    loaded = load_model(str(path))
    assert (loaded.predict(X) == model.predict(X)).all()


def test_load_model_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):     # edge: file does not exist
        load_model(str(tmp_path / "nope.joblib"))


# evaluate_model
def test_evaluate_model_normal(small_data):
    X, y = small_data
    model = train_model(X, y)
    result = evaluate_model(model, X, y)
    assert result is not None


def test_evaluate_model_wrong_length(small_data):
    X, y = small_data
    model = train_model(X, y)
    with pytest.raises(ValueError):            # edge: X and y sizes differ
        evaluate_model(model, X, y[:5])


def test_predict_normal():
    _, X_test, _, _ = prepare_data()
    result = predict(X_test)
    assert len(result) == len(X_test)


def test_predict_wrong_features():
    _, X_test, _, _ = prepare_data()
    n_features = X_test.shape[1]
    with pytest.raises(ValueError):   # edge: one column too many
        predict(np.random.rand(3, n_features + 1))


def test_predict_returns_something_for_untrained_input():
    with pytest.raises(Exception):   # edge case: bad model
        predict(None)
