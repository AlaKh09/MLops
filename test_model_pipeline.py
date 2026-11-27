"""
Tests unitaires - cas normal + cas limite pour chaque fonction
"""

import os
import pytest
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from model_pipeline import (
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model,
    predict,
)


@pytest.fixture(scope="module")
def sample_data(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("data")
    csv_path = tmp / "tiny_churn.csv"
    df = pd.DataFrame({
        "RowNumber": range(1, 21),
        "CustomerId": range(1000, 1020),
        "Surname": [f"User{i}" for i in range(20)],
        "CreditScore": np.random.randint(300, 850, 20),
        "Geography": ["France"] * 10 + ["Spain"] * 10,
        "Gender": ["Male", "Female"] * 10,
        "Age": np.random.randint(18, 70, 20),
        "Tenure": np.random.randint(0, 10, 20),
        "Balance": np.random.uniform(0, 200000, 20),
        "NumOfProducts": np.random.randint(1, 4, 20),
        "HasCrCard": np.random.randint(0, 2, 20),
        "IsActiveMember": np.random.randint(0, 2, 20),
        "EstimatedSalary": np.random.uniform(10000, 150000, 20),
        "Exited": np.random.randint(0, 2, 20),
    })
    df.to_csv(csv_path, index=False)
    return str(csv_path)


@pytest.fixture
def prepared(sample_data, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    import shutil
    shutil.copy(sample_data, "tiny_churn.csv")
    return prepare_data("tiny_churn.csv")


# ---- prepare_data ----
def test_prepare_data_normal(sample_data, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    import shutil
    shutil.copy(sample_data, "tiny_churn.csv")
    x_train, x_test, y_train, y_test = prepare_data("tiny_churn.csv")
    assert x_train.shape[0] == 16
    assert x_test.shape[0] == 4
    assert os.path.exists("scaler.joblib")


def test_prepare_data_missing_file():
    with pytest.raises((FileNotFoundError, Exception)):
        prepare_data("fichier_inexistant.csv")


# ---- train_model ----
def test_train_model_normal(prepared):
    x_train, _, y_train, _ = prepared
    model = train_model(x_train, y_train)
    assert isinstance(model, RandomForestClassifier)


def test_train_model_empty():
    with pytest.raises(ValueError):
        train_model(np.array([]).reshape(0, 5), np.array([]))


# ---- evaluate_model ----
def test_evaluate_model_normal(prepared):
    x_train, x_test, y_train, y_test = prepared
    model = train_model(x_train, y_train)
    acc = evaluate_model(model, x_test, y_test)
    assert isinstance(acc, float)
    assert 0.0 <= acc <= 1.0


def test_evaluate_model_bad_shape(prepared):
    x_train, x_test, y_train, _ = prepared
    model = train_model(x_train, y_train)
    with pytest.raises(ValueError):
        evaluate_model(model, x_test, np.array([0, 1]))


# ---- save / load ----
def test_save_load_normal(prepared, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    x_train, x_test, y_train, y_test = prepared
    model = train_model(x_train, y_train)
    save_model(model, "test_model.joblib")
    assert os.path.exists("test_model.joblib")
    loaded = load_model("test_model.joblib")
    assert isinstance(loaded, RandomForestClassifier)


def test_load_missing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises((FileNotFoundError, Exception)):
        load_model("nexistepas.joblib")


# ---- predict ----
def test_predict_normal(prepared, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    x_train, x_test, y_train, _ = prepared
    model = train_model(x_train, y_train)
    save_model(model, "model.joblib")
    preds = predict(x_test)
    assert len(preds) == len(x_test)


def test_predict_no_model(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises((FileNotFoundError, OSError, Exception)):
        predict(np.zeros((2, 10)))
