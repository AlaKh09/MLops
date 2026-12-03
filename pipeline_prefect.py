import argparse
import os
import subprocess  # nosec B404
import sys

from prefect import flow, task

# The 3 files the quality steps should look at (as the lab asks)
CODE_FILES = ["model_pipeline.py", "main.py", "pipeline_prefect.py"]
REPO_URL = "https://github.com/AlaKh09/MLops"
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(PROJECT_DIR, "model.joblib")


def run_cmd(cmd):
    """Run a shell command and stop the task if it fails."""
    print(f"$ {' '.join(cmd)}")
    # Commands are fixed in this file, no user input is used.
    result = subprocess.run(  # nosec B603
        cmd, cwd=PROJECT_DIR, capture_output=True, text=True
    )
    print(result.stdout)
    if result.returncode != 0:
        print(result.stderr)
        raise RuntimeError(f"Command failed: {' '.join(cmd)}")


# ---------- Tasks ----------
@task(name="Sync Git repo")
def sync_repo():
    """Clone the repo if missing, otherwise pull the latest code."""
    if os.path.isdir(os.path.join(PROJECT_DIR, ".git")):
        run_cmd(["git", "pull"])
    else:
        # Fixed git command with a fixed URL, no user input.
        subprocess.run(  # nosec B603 B607
            ["git", "clone", REPO_URL, PROJECT_DIR], check=True
        )


@task(name="Install dependencies")
def install_dependencies():
    run_cmd([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])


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
    from model_pipeline import prepare_data

    return prepare_data()


@task(name="Train model")
def train_model_task(data):
    from model_pipeline import train_model

    X_train, X_test, y_train, y_test = data
    return train_model(X_train, y_train)


@task(name="Save model")
def save_model_task(model):
    from model_pipeline import save_model

    save_model(model, MODEL_PATH)


@task(name="Load model")
def load_model_task():
    from model_pipeline import load_model

    return load_model(MODEL_PATH)


@task(name="Evaluate model")
def evaluate_model_task(model, data):
    from model_pipeline import evaluate_model

    X_train, X_test, y_train, y_test = data
    return evaluate_model(model, X_test, y_test)


@task(name="Predict")
def predict_task(data):
    from model_pipeline import predict

    X_train, X_test, y_train, y_test = data
    return predict(X_test)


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


@flow(name="code")
def code_flow():
    install_dependencies()
    format_code()
    quality_code()
    security_code()
    unit_tests()


@flow(name="train")
def train_flow():
    data = prepare_data_task()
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
    return predict_task(data)


@flow(name="clean")
def clean_flow():
    clean_task()


@flow(name="all")
def all_flow():
    sync_repo()
    install_dependencies()
    format_code()
    quality_code()
    security_code()
    unit_tests()
    data = prepare_data_task()
    model = train_model_task(data)
    save_model_task(model)
    evaluate_model_task(model, data)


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
