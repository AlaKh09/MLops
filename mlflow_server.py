"""Manage the local MLflow server for the WSL project."""

import fcntl
import os
import signal
import subprocess  # nosec B404
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent
URL = "http://127.0.0.1:5000"
PID_PATH = ROOT / "mlflow.pid"
LOG_PATH = ROOT / "mlflow.log"


def process_token(pid):
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        if fields[0] != "Z" and os.getpgid(pid) == pid:
            return fields[19]
    except (FileNotFoundError, ProcessLookupError):
        pass
    return None


def healthy():
    try:
        response = httpx.get(f"{URL}/health", timeout=1)
        return response.status_code == 200 and response.text.strip() == "OK"
    except httpx.HTTPError:
        return False


def stop(pid, token):
    if pid and token and process_token(pid) == token:
        os.killpg(pid, signal.SIGTERM)
        for _ in range(40):
            if process_token(pid) != token:
                break
            time.sleep(0.25)
        else:
            raise SystemExit(f"MLflow did not stop. See {LOG_PATH}.")


def main(action):
    with PID_PATH.open("a+") as state:
        fcntl.flock(state, fcntl.LOCK_EX)
        state.seek(0)
        status = state.read().split()
        pid, token = (int(status[0]), status[1]) if status else (None, None)

        if action == "stop":
            stop(pid, token)
            state.seek(0)
            state.truncate()
            print("Managed MLflow server stopped.")
            return
        if healthy():
            print(f"MLflow is already available at {URL}.")
            return
        if pid and token and process_token(pid) == token:
            raise SystemExit(f"MLflow is running but unhealthy. See {LOG_PATH}.")

        executable = str(Path(sys.executable).with_name("mlflow"))
        with LOG_PATH.open("ab") as log:
            process = subprocess.Popen(  # nosec B603
                [
                    executable,
                    "server",
                    "--host",
                    "127.0.0.1",
                    "--port",
                    "5000",
                    "--workers",
                    "1",
                    "--backend-store-uri",
                    "sqlite:///mlflow.db",
                    "--serve-artifacts",
                    "--artifacts-destination",
                    "./mlartifacts",
                ],
                cwd=ROOT,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        token = process_token(process.pid)
        if not token:
            raise SystemExit(f"MLflow failed to launch. See {LOG_PATH}.")
        state.seek(0)
        state.truncate()
        state.write(f"{process.pid} {token}\n")
        state.flush()
        for _ in range(45):
            if process.poll() is not None:
                break
            if healthy():
                print(f"MLflow ready at {URL}. Logs: {LOG_PATH}")
                return
            time.sleep(1)
        stop(process.pid, token)
        raise SystemExit(f"MLflow failed to start. See {LOG_PATH}.")


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in {"start", "stop"}:
        raise SystemExit("Usage: python mlflow_server.py {start|stop}")
    main(sys.argv[1])
