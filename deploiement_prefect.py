from prefect import serve
from prefect.schedules import Cron

from pipeline_prefect import (
    all_flow, clean_flow, code_flow, evaluate_flow,
    install_flow, predict_flow, train_flow,
)

TZ = "Africa/Tunis"   # without this, Prefect uses UTC (1 hour later)

if __name__ == "__main__":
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
        evaluate_flow.to_deployment(name="ml-pipeline-evaluate", tags=["evaluation", "mlops"]),
        install_flow.to_deployment(name="ml-pipeline-install", tags=["setup", "mlops"]),
        clean_flow.to_deployment(name="ml-pipeline-clean", tags=["maintenance", "mlops"]),
        code_flow.to_deployment(name="ml-pipeline-code", tags=["code", "mlops"]),
    )
