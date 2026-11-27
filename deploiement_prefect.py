"""
Deployments Prefect avec planifications Africa/Tunis
"""

from prefect.deployments import Deployment
from prefect.server.schemas.schedules import CronSchedule

from pipeline_prefect import (
    all_flow,
    train_flow,
    evaluate_flow,
    predict_flow,
    code_flow,
    install_flow,
    clean_flow,
)

TZ = "Africa/Tunis"

# --- Planifies ---
deployment_all = Deployment.build_from_flow(
    flow=all_flow,
    name="ml-pipeline-all",
    version="1.0",
    tags=["mlops", "full-pipeline"],
    schedule=CronSchedule(cron="0 2 * * *", timezone=TZ),  # tous les jours 02h
    work_queue_name="default",
)

deployment_train = Deployment.build_from_flow(
    flow=train_flow,
    name="ml-pipeline-train",
    version="1.0",
    tags=["mlops", "training"],
    schedule=CronSchedule(cron="0 3 * * 1", timezone=TZ),  # lundi 03h
    work_queue_name="default",
)

deployment_predict = Deployment.build_from_flow(
    flow=predict_flow,
    name="ml-pipeline-predict",
    version="1.0",
    tags=["mlops", "prediction"],
    schedule=CronSchedule(cron="0 * * * *", timezone=TZ),  # toutes les heures
    work_queue_name="default",
)

# --- Manuels (pas de schedule) ---
deployment_evaluate = Deployment.build_from_flow(
    flow=evaluate_flow,
    name="ml-pipeline-evaluate",
    version="1.0",
    tags=["mlops", "evaluation"],
    work_queue_name="default",
)

deployment_install = Deployment.build_from_flow(
    flow=install_flow,
    name="ml-pipeline-install",
    version="1.0",
    tags=["mlops", "setup"],
    work_queue_name="default",
)

deployment_clean = Deployment.build_from_flow(
    flow=clean_flow,
    name="ml-pipeline-clean",
    version="1.0",
    tags=["mlops", "maintenance"],
    work_queue_name="default",
)

deployment_code = Deployment.build_from_flow(
    flow=code_flow,
    name="ml-pipeline-code",
    version="1.0",
    tags=["mlops", "quality"],
    work_queue_name="default",
)


def apply_all():
    for dep in [
        deployment_all,
        deployment_train,
        deployment_predict,
        deployment_evaluate,
        deployment_install,
        deployment_clean,
        deployment_code,
    ]:
        dep_id = dep.apply()
        print(f"Registered: {dep.name} → {dep_id}")


if __name__ == "__main__":
    apply_all()
