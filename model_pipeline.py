from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
import joblib

PROJECT_DIR = Path(__file__).resolve().parent
DATA_PATH = PROJECT_DIR / "Churn_Modelling.csv"
MODEL_PATH = PROJECT_DIR / "model.joblib"
SCALER_PATH = PROJECT_DIR / "scaler.joblib"


def prepare_data(data_path=DATA_PATH, *, scaler_path=SCALER_PATH):
    encoder = LabelEncoder()
    data = pd.read_csv(data_path)
    data = data.drop(["Surname", "Geography"], axis=1)
    data["Gender"] = encoder.fit_transform(data["Gender"])
    data = data.dropna()
    X = data.drop(["Exited", "RowNumber", "CustomerId"], axis=1)
    y = data["Exited"]
    x_train, x_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=1
    )
    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)
    if scaler_path is not None:
        joblib.dump(scaler, scaler_path)
    return x_train_scaled, x_test_scaled, y_train, y_test


def train_model(x_train, y_train):
    model = RandomForestClassifier(n_estimators=100, random_state=1)
    model.fit(x_train, y_train)
    return model


def evaluate_model(model, x_test, y_test):
    y_pred = model.predict(x_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {accuracy}")
    return accuracy


def predict(features, *, model=None):
    """Predict a batch of features that have already been scaled."""
    if model is None:
        model = load_model()
    return model.predict(features)


def predict_raw(model, scaler, features):
    """Scale and predict one customer using the fitted training scaler."""
    columns = [
        "CreditScore",
        "Gender",
        "Age",
        "Tenure",
        "Balance",
        "NumOfProducts",
        "HasCrCard",
        "IsActiveMember",
        "EstimatedSalary",
    ]

    data = pd.DataFrame([features], columns=columns)

    scaled_data = scaler.transform(data)

    return predict(scaled_data, model=model)


def save_model(model, model_path=MODEL_PATH):
    joblib.dump(model, model_path)
    print(f"Model saved to {model_path}")


def load_model(model_path=MODEL_PATH):
    model = joblib.load(model_path)
    print(f"Model loaded from {model_path}")
    return model
