import getpass
import os
import shutil
import subprocess  # nosec B404
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, LabelEncoder
import joblib

PROJECT_DIR = Path(__file__).resolve().parent
DATA_PATH = PROJECT_DIR / "Churn_Modelling.csv"
MODEL_PATH = PROJECT_DIR / "model.joblib"
SCALER_PATH = PROJECT_DIR / "scaler.joblib"
RANDOM_STATE = 1
TEST_SIZE = 0.2
DEFAULT_N_ESTIMATORS = 100
MLFLOW_EXPERIMENT = "Alakhelil4DAS14"


def mlflow_tracking_uri():
    return os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")


def prepare_data(data_path=DATA_PATH, *, scaler_path=SCALER_PATH):
    data, scaler, _ = prepare_training_data(data_path)
    if scaler_path is not None:
        joblib.dump(scaler, scaler_path)
    return data


def prepare_training_data(data_path=DATA_PATH):
    encoder = LabelEncoder()
    data = pd.read_csv(data_path)
    data = data.drop(["Surname", "Geography"], axis=1)
    data["Gender"] = encoder.fit_transform(data["Gender"])
    data = data.dropna()
    X = data.drop(["Exited", "RowNumber", "CustomerId"], axis=1)
    y = data["Exited"]
    x_train, x_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)
    return (x_train_scaled, x_test_scaled, y_train, y_test), scaler, x_train.head()


def train_model(x_train, y_train, *, n_estimators=DEFAULT_N_ESTIMATORS):
    model = RandomForestClassifier(n_estimators=n_estimators, random_state=RANDOM_STATE)
    model.fit(x_train, y_train)
    return model


def train_tracked_model(training_data, n_estimators):
    import httpx
    import mlflow
    import mlflow.sklearn

    tracking_uri = mlflow_tracking_uri()
    try:
        httpx.get(f"{tracking_uri.rstrip('/')}/health", timeout=2).raise_for_status()
    except httpx.HTTPError as exc:
        raise RuntimeError(
            f"MLflow is unavailable at {tracking_uri}. Start it with 'make mlflow'."
        ) from exc

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(MLFLOW_EXPERIMENT)
    data, scaler, raw_example = training_data
    x_train, x_test, y_train, _ = data
    with mlflow.start_run(run_name=f"rf-{n_estimators}-arbres") as run:
        model = train_model(x_train, y_train, n_estimators=n_estimators)
        mlflow.log_params(
            {
                "n_estimators": model.n_estimators,
                "max_depth": model.max_depth,
                "random_state": RANDOM_STATE,
                "test_size": TEST_SIZE,
                "train_rows": len(x_train),
                "test_rows": len(x_test),
            }
        )
        git_executable = shutil.which("git")
        commit = "unknown"
        if git_executable:
            git = subprocess.run(  # nosec B603
                [git_executable, "rev-parse", "--short", "HEAD"],
                cwd=PROJECT_DIR,
                capture_output=True,
                text=True,
                check=False,
            )
            commit = git.stdout.strip() or "unknown"
        mlflow.set_tags(
            {
                "author": getpass.getuser(),
                "model_type": type(model).__name__,
                "git_commit": commit,
            }
        )
        inference = Pipeline([("scaler", scaler), ("classifier", model)])
        logged_model = mlflow.sklearn.log_model(
            inference,
            name="model",
            input_example=raw_example,
            # This tree is fitted locally above, not loaded from an external file.
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )
    return model, run.info.run_id, logged_model.model_id


def evaluate_model(model, x_test, y_test, *, tracking_ids=None):
    y_pred = model.predict(x_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {accuracy}")
    if tracking_ids is not None:
        log_evaluation(tracking_ids, y_test, y_pred, accuracy)
    return accuracy


def log_evaluation(tracking_ids, y_test, y_pred, accuracy):
    import mlflow
    from matplotlib.figure import Figure

    mlflow.set_tracking_uri(mlflow_tracking_uri())
    run_id, model_id = tracking_ids
    figure = Figure(figsize=(5, 4), layout="constrained")
    ConfusionMatrixDisplay.from_predictions(y_test, y_pred, ax=figure.subplots())
    with mlflow.start_run(run_id=run_id):
        mlflow.log_metrics(
            {"accuracy": accuracy, "f1": f1_score(y_test, y_pred, zero_division=0)},
            model_id=model_id,
        )
        mlflow.log_figure(figure, "evaluation/confusion-matrix.png")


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
