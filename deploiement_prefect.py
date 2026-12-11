import sys
import time

import httpx
from prefect import serve
from prefect.schedules import Cron
from prefect.settings import PREFECT_API_URL

from pipeline_prefect import (
    all_flow,
    clean_flow,
    code_flow,
    evaluate_flow,
    install_flow,
    mlflow_flow,
    predict_flow,
    train_flow,
)

TZ = "Africa/Tunis"  # without this, Prefect uses UTC (1 hour later)


def serve_deployments():
    serve(
        # every night at 02:00
        all_flow.to_deployment(
            name="ml-pipeline-all",
            schedule=Cron("0 2 * * *", timezone=TZ),
            tags=["full-pipeline", "mlops"],
        ),
        # every Monday at 03:00
        train_flow.to_deployment(
            name="ml-pipeline-train",
            schedule=Cron("0 3 * * 1", timezone=TZ),
            tags=["training", "mlops"],
        ),
        # every hour
        predict_flow.to_deployment(
            name="ml-pipeline-predict",
            schedule=Cron("0 * * * *", timezone=TZ),
            tags=["prediction", "mlops"],
        ),
        # manual only (no schedule)
        mlflow_flow.to_deployment(name="mlflow-tracking", tags=["mlflow", "mlops"]),
        evaluate_flow.to_deployment(
            name="ml-pipeline-evaluate", tags=["evaluation", "mlops"]
        ),
        install_flow.to_deployment(name="ml-pipeline-install", tags=["setup", "mlops"]),
        clean_flow.to_deployment(
            name="ml-pipeline-clean", tags=["maintenance", "mlops"]
        ),
        code_flow.to_deployment(name="ml-pipeline-code", tags=["code", "mlops"]),
    )


def wait_for_server(api_url, *, timeout=30, interval=2):
    """Wait for the configured Prefect API to become reachable."""
    deadline = time.monotonic() + timeout
    health_url = f"{api_url.rstrip('/')}/health"
    with httpx.Client(timeout=2) as client:
        while True:
            try:
                client.get(health_url).raise_for_status()
                return
            except httpx.HTTPError as exc:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise SystemExit(
                        f"Prefect API unavailable at {api_url}. "
                        "Run 'prefect server start' and check PREFECT_API_URL."
                    ) from exc
                time.sleep(min(interval, remaining))


def main():
    api_url = PREFECT_API_URL.value()
    if not api_url:
        raise SystemExit(
            "Set PREFECT_API_URL with 'prefect config set "
            "PREFECT_API_URL=http://127.0.0.1:4200/api'."
        )

    while True:
        wait_for_server(api_url)
        try:
            serve_deployments()
            return
        except httpx.TransportError as exc:
            print(f"Lost connection to Prefect at {api_url}: {exc}", file=sys.stderr)
            print(
                "Waiting for the Prefect API to restart the runner.",
                file=sys.stderr,
            )
            time.sleep(2)


if __name__ == "__main__":
    main()
