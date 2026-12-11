import argparse
import os
import subprocess  # nosec B404
import sys

import httpx
from prefect import flow, get_run_logger, task

CODE_FILES = [
    "model_pipeline.py",
    "main.py",
    "pipeline_prefect.py",
    "app.py",
    "streamlit_app.py",
    "mlflow_server.py",
]
REPO_URL = "https://github.com/AlaKh09/MLops"
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(PROJECT_DIR, "model.joblib")


def run_cmd(cmd):
    """Run a shell command and stop the task if it fails."""
    logger = get_run_logger()
    command = " ".join(cmd)
    logger.info("$ %s", command)
    # Commands are fixed in this file, no user input is used.
    result = subprocess.run(  # nosec B603
        cmd, cwd=PROJECT_DIR, capture_output=True, text=True
    )
    if result.stdout.strip():
        logger.info("%s", result.stdout.rstrip())
    if result.returncode != 0:
        raise RuntimeError(
            f"Command failed (exit {result.returncode}): {command}\n"
            f"{result.stderr.rstrip()}"
        )
    if result.stderr.strip():
        logger.info("%s", result.stderr.rstrip())


# ---------- Tasks ----------
@task(name="Sync Git repo")
def sync_repo():
    """Update the existing checkout before running the pipeline."""
    if not os.path.exists(os.path.join(PROJECT_DIR, ".git")):
        raise RuntimeError(f"Run this flow from a Git checkout of {REPO_URL}.")
    run_cmd(["git", "pull", "--ff-only"])


@task(name="Install dependencies")
def install_dependencies():
    run_cmd([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"])


@task(name="Format code")
def format_code():
    run_cmd([sys.executable, "-m", "black", *CODE_FILES])


@task(name="Code quality")
def quality_code():
    run_cmd([sys.executable, "-m", "flake8", "--max-line-length=88", *CODE_FILES])


@task(name="Code security")
def security_code():
    run_cmd([sys.executable, "-m", "bandit", "-q", *CODE_FILES])


@task(name="Unit tests")
def unit_tests():
    run_cmd([sys.executable, "-m", "pytest", "-v", "test_model_pipeline.py"])


@task(name="Prepare data")
def prepare_data_task():
    from main import prepare_data

    return prepare_data(scaler_path=None)


@task(name="Prepare training data")
def prepare_training_task():
    from model_pipeline import prepare_training_data

    return prepare_training_data()


@task(name="Train model with MLflow")
def train_model_task(training_data, n_estimators):
    from model_pipeline import train_tracked_model

    model, run_id, model_id = train_tracked_model(training_data, n_estimators)
    get_run_logger().info("MLflow run ID: %s", run_id)
    return model, (run_id, model_id)


@task(name="Save model and scaler")
def save_model_task(model, scaler):
    import joblib

    from main import save_model
    from model_pipeline import SCALER_PATH

    save_model(model, MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)


@task(name="Load model")
def load_model_task():
    from main import load_model

    return load_model(MODEL_PATH)


@task(name="Evaluate model", log_prints=True)
def evaluate_model_task(model, data, tracking_ids=None):
    from main import evaluate_model

    _, X_test, _, y_test = data
    return evaluate_model(model, X_test, y_test, tracking_ids=tracking_ids)


@task(name="Predict")
def predict_task(model, data):
    from main import predict

    _, X_test, _, _ = data
    predictions = predict(X_test, model=model)
    get_run_logger().info("Generated %d predictions.", len(predictions))
    return predictions


@task(name="Clean files")
def clean_task():
    if os.path.exists(MODEL_PATH):
        os.remove(MODEL_PATH)
    run_cmd(
        [
            "find",
            ".",
            "-name",
            "__pycache__",
            "-type",
            "d",
            "-not",
            "-path",
            "./venv/*",
            "-prune",
            "-exec",
            "rm",
            "-rf",
            "{}",
            "+",
        ]
    )


def churn_api_is_running():
    try:
        health = httpx.get("http://127.0.0.1:8000/health", timeout=1)
        health.raise_for_status()
        schema = httpx.get("http://127.0.0.1:8000/openapi.json", timeout=1)
        schema.raise_for_status()
        return (
            health.json().get("model_loaded") is True
            and schema.json().get("info", {}).get("title") == "Churn Prediction API"
        )
    except (httpx.HTTPError, ValueError, AttributeError):
        return False


@task(name="Start FastAPI")
def start_api():
    if churn_api_is_running():
        get_run_logger().info(
            "FastAPI is already running at http://127.0.0.1:8000/docs. "
            "Use the existing server for testing."
        )
        return

    subprocess.run(  # nosec B603
        [
            sys.executable,
            "-m",
            "uvicorn",
            "app:app",
            "--host",
            "127.0.0.1",
            "--port",
            "8000",
        ],
        cwd=PROJECT_DIR,
        check=True,
    )


@task(name="Start Streamlit")
def start_ui():
    url = "http://127.0.0.1:8501"
    try:
        health = httpx.get(f"{url}/_stcore/health", timeout=1)
        health.raise_for_status()
    except httpx.HTTPError:
        pass
    else:
        if health.text.strip().lower() == "ok":
            get_run_logger().info("Streamlit is already running at %s.", url)
            return

    subprocess.run(  # nosec B603
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            "streamlit_app.py",
            "--server.address",
            "127.0.0.1",
            "--server.port",
            "8501",
            "--server.headless",
            "true",
        ],
        cwd=PROJECT_DIR,
        check=True,
    )


@task(name="Start MLflow tracking server")
def start_mlflow():
    run_cmd([sys.executable, "mlflow_server.py", "start"])


# ---------- Flows ----------
@flow(name="mlflow")
def mlflow_flow():
    start_mlflow()


@flow(name="api")
def api_flow():
    start_api()


@flow(name="ui")
def ui_flow():
    start_ui()


@flow(name="install")
def install_flow():
    sync_repo()
    install_dependencies()


def run_code_checks():
    install_dependencies()
    format_code()
    quality_code()
    security_code()
    unit_tests()


@flow(name="code")
def code_flow():
    run_code_checks()


def train_and_evaluate(n_estimators):
    training_data = prepare_training_task()
    data, scaler, _ = training_data
    model, tracking_ids = train_model_task(training_data, n_estimators)
    evaluate_model_task(model, data, tracking_ids)
    save_model_task(model, scaler)
    return model, data


@flow(name="train")
def train_flow(n_estimators: int = 100):
    train_and_evaluate(n_estimators)


@flow(name="evaluate")
def evaluate_flow():
    data = prepare_data_task()
    model = load_model_task()
    return evaluate_model_task(model, data)


@flow(name="predict")
def predict_flow():
    data = prepare_data_task()
    model = load_model_task()
    return predict_task(model, data)


@flow(name="clean")
def clean_flow():
    clean_task()


@flow(name="all")
def all_flow(n_estimators: int = 100):
    sync_repo()
    run_code_checks()
    model, data = train_and_evaluate(n_estimators)
    predict_task(model, data)


FLOWS = {
    "all": all_flow,
    "train": train_flow,
    "entrainement": train_flow,
    "evaluate": evaluate_flow,
    "predict": predict_flow,
    "code": code_flow,
    "install": install_flow,
    "clean": clean_flow,
    "api": api_flow,
    "ui": ui_flow,
    "mlflow": mlflow_flow,
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--flow", required=True, choices=FLOWS.keys())
    parser.add_argument("--n-estimators", type=int, help="Number of trees")
    args = parser.parse_args()
    if args.n_estimators is not None:
        if args.flow not in {"all", "train", "entrainement"}:
            parser.error("--n-estimators requires a training flow")
        if args.n_estimators < 1:
            parser.error("--n-estimators must be positive")
        FLOWS[args.flow](n_estimators=args.n_estimators)
    else:
        FLOWS[args.flow]()
