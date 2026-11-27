"""
Prefect orchestration - Atelier 3
Tasks + Flows
"""

import argparse
import subprocess
import os
import sys
from pathlib import Path

from prefect import flow, task, get_run_logger

from model_pipeline import (
    prepare_data as _prepare_data,
    train_model as _train_model,
    evaluate_model as _evaluate_model,
    save_model as _save_model,
    load_model as _load_model,
    predict as _predict,
)

# Seulement ces 3 fichiers sont scannes (sinon trop long)
PROJECT_FILES = ["model_pipeline.py", "main.py", "pipeline_prefect.py"]
REPO_URL = os.getenv(
    "GIT_REPO_URL",
    "https://github.com/AlaKh09/Alakhelil4DAS14.git",  
)
PROJECT_DIR = Path(__file__).parent.resolve()


def _run_cmd(cmd, cwd=None):
    logger = get_run_logger()
    logger.info("Running: %s", " ".join(cmd))
    result = subprocess.run(
        cmd, cwd=cwd or str(PROJECT_DIR), capture_output=True, text=True
    )
    if result.returncode != 0:
        logger.error("STDERR: %s", result.stderr)
        raise RuntimeError(f"Command failed: {' '.join(cmd)}\n{result.stderr}")
    return result.stdout


# ===================== TASKS =====================

@task(name="git-sync", retries=2, retry_delay_seconds=10)
def git_sync_task():
    logger = get_run_logger()
    git_dir = PROJECT_DIR / ".git"
    if git_dir.exists():
        logger.info("Pulling latest changes")
        _run_cmd(["git", "pull", "origin", "main"])
    else:
        logger.info("Cloning from %s", REPO_URL)
        parent = PROJECT_DIR.parent
        tmp = parent / "tmp_clone"
        if tmp.exists():
            _run_cmd(["rm", "-rf", str(tmp)])
        _run_cmd(["git", "clone", REPO_URL, str(tmp)], cwd=str(parent))
        for item in tmp.iterdir():
            if item.name == ".git":
                continue
            dest = PROJECT_DIR / item.name
            if not dest.exists():
                _run_cmd(["cp", "-r", str(item), str(dest)])
        _run_cmd(["rm", "-rf", str(tmp)])
    logger.info("Git sync done")


@task(name="install-dependencies")
def install_dependencies_task():
    logger = get_run_logger()
    req = PROJECT_DIR / "requirements.txt"
    if not req.exists():
        raise FileNotFoundError("requirements.txt not found")
    _run_cmd([sys.executable, "-m", "pip", "install", "-r", str(req)])
    logger.info("Dependencies installed")


@task(name="format-code")
def format_code_task():
    logger = get_run_logger()
    files = [str(PROJECT_DIR / f) for f in PROJECT_FILES if (PROJECT_DIR / f).exists()]
    if not files:
        return
    try:
        _run_cmd([sys.executable, "-m", "black", "--check", "--quiet"] + files)
        logger.info("Code already formatted")
    except RuntimeError:
        logger.warning("Reformatting with black")
        _run_cmd([sys.executable, "-m", "black"] + files)


@task(name="quality-code")
def quality_code_task():
    logger = get_run_logger()
    files = [str(PROJECT_DIR / f) for f in PROJECT_FILES if (PROJECT_DIR / f).exists()]
    if not files:
        return
    result = subprocess.run(
        [sys.executable, "-m", "flake8", "--max-line-length=120"] + files,
        capture_output=True, text=True, cwd=str(PROJECT_DIR)
    )
    if result.returncode != 0:
        logger.warning("flake8 issues:\n%s", result.stdout or result.stderr)
    else:
        logger.info("flake8 OK")


@task(name="security-code")
def security_code_task():
    logger = get_run_logger()
    files = [str(PROJECT_DIR / f) for f in PROJECT_FILES if (PROJECT_DIR / f).exists()]
    if not files:
        return
    result = subprocess.run(
        [sys.executable, "-m", "bandit", "-q", "-r"] + files,
        capture_output=True, text=True, cwd=str(PROJECT_DIR)
    )
    if result.returncode != 0:
        logger.warning("bandit issues:\n%s", result.stdout or result.stderr)
    else:
        logger.info("bandit OK")


@task(name="unit-tests")
def unit_tests_task():
    logger = get_run_logger()
    test_file = PROJECT_DIR / "test_model_pipeline.py"
    if not test_file.exists():
        logger.warning("No test file found")
        return
    _run_cmd([sys.executable, "-m", "pytest", str(test_file), "-v", "--tb=short"])
    logger.info("Tests passed")


@task(name="prepare-data")
def prepare_data_task():
    logger = get_run_logger()
    x_train, x_test, y_train, y_test = _prepare_data()
    logger.info("Data prepared – train: %s, test: %s", x_train.shape, x_test.shape)
    return x_train, x_test, y_train, y_test


@task(name="train-model")
def train_model_task(x_train, y_train):
    logger = get_run_logger()
    model = _train_model(x_train, y_train)
    logger.info("Model trained")
    return model


@task(name="save-model")
def save_model_task(model, model_path="model.joblib"):
    _save_model(model, model_path)
    return model_path


@task(name="load-model")
def load_model_task(model_path="model.joblib"):
    return _load_model(model_path)


@task(name="evaluate-model")
def evaluate_model_task(model, x_test, y_test):
    return _evaluate_model(model, x_test, y_test)


@task(name="predict")
def predict_task(x_test):
    logger = get_run_logger()
    preds = _predict(x_test)
    logger.info("Predictions shape: %s", preds.shape)
    return preds


@task(name="clean")
def clean_task():
    logger = get_run_logger()
    patterns = ["model.joblib", "scaler.joblib", "__pycache__", "*.pyc", ".pytest_cache"]
    for pat in patterns:
        for path in PROJECT_DIR.glob(pat):
            if path.is_file():
                path.unlink()
                logger.info("Removed %s", path)
            elif path.is_dir():
                import shutil
                shutil.rmtree(path)
                logger.info("Removed dir %s", path)


# ===================== FLOWS =====================

@flow(name="install", log_prints=True)
def install_flow():
    install_dependencies_task()


@flow(name="clean", log_prints=True)
def clean_flow():
    clean_task()


@flow(name="code", log_prints=True)
def code_flow():
    format_code_task()
    quality_code_task()
    security_code_task()
    unit_tests_task()


@flow(name="train", log_prints=True)
def train_flow():
    x_train, x_test, y_train, y_test = prepare_data_task()
    model = train_model_task(x_train, y_train)
    save_model_task(model)


@flow(name="evaluate", log_prints=True)
def evaluate_flow():
    x_train, x_test, y_train, y_test = prepare_data_task()
    model = load_model_task()
    evaluate_model_task(model, x_test, y_test)


@flow(name="predict", log_prints=True)
def predict_flow():
    x_train, x_test, y_train, y_test = prepare_data_task()
    model_path = PROJECT_DIR / "model.joblib"
    if not model_path.exists():
        model = train_model_task(x_train, y_train)
        save_model_task(model)
    return predict_task(x_test)


@flow(name="all", log_prints=True)
def all_flow():
    git_sync_task()
    install_dependencies_task()
    format_code_task()
    quality_code_task()
    security_code_task()
    unit_tests_task()
    x_train, x_test, y_train, y_test = prepare_data_task()
    model = train_model_task(x_train, y_train)
    save_model_task(model)
    evaluate_model_task(model, x_test, y_test)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--flow",
        required=True,
        choices=["all", "train", "evaluate", "predict", "code", "install", "clean"],
    )
    args = parser.parse_args()
    {
        "all": all_flow,
        "train": train_flow,
        "evaluate": evaluate_flow,
        "predict": predict_flow,
        "code": code_flow,
        "install": install_flow,
        "clean": clean_flow,
    }[args.flow]()


if __name__ == "__main__":
    main()
