import argparse
import os
import subprocess  # nosec B404
import sys

from prefect import flow, get_run_logger, task

# The 3 files the quality steps should look at (as the lab asks)
CODE_FILES = ["model_pipeline.py", "main.py", "pipeline_prefect.py"]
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
def prepare_data_task(*, save_scaler=False):
    from main import prepare_data
    from model_pipeline import SCALER_PATH

    return prepare_data(scaler_path=SCALER_PATH if save_scaler else None)


@task(name="Train model")
def train_model_task(data):
    from main import train_model

    X_train, _, y_train, _ = data
    return train_model(X_train, y_train)


@task(name="Save model")
def save_model_task(model):
    from main import save_model

    save_model(model, MODEL_PATH)


@task(name="Load model")
def load_model_task():
    from main import load_model

    return load_model(MODEL_PATH)


@task(name="Evaluate model", log_prints=True)
def evaluate_model_task(model, data):
    from main import evaluate_model

    _, X_test, _, y_test = data
    return evaluate_model(model, X_test, y_test)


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


# ---------- Flows ----------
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


@flow(name="train")
def train_flow():
    data = prepare_data_task(save_scaler=True)
    model = train_model_task(data)
    save_model_task(model)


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
def all_flow():
    sync_repo()
    run_code_checks()
    data = prepare_data_task(save_scaler=True)
    model = train_model_task(data)
    save_model_task(model)
    evaluate_model_task(model, data)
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
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--flow", required=True, choices=FLOWS.keys())
    args = parser.parse_args()
    FLOWS[args.flow]()
