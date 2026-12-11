from prefect import serve
from prefect.schedules import Cron

from clean_flow import clean_flow
from pipeline_prefect import (api_flow, ui_flow, all_flow, code_flow, evaluate_flow,
                              install_flow, predict_flow, train_flow)

TZ = "Africa/Tunis"

if __name__ == "__main__":
    serve(
        all_flow.to_deployment(
            name="ml-pipeline-all",
            schedule=Cron("0 2 * * *", timezone=TZ),
        ),
        train_flow.to_deployment(
            name="ml-pipeline-train",
            schedule=Cron("0 3 * * 1", timezone=TZ),
        ),
        predict_flow.to_deployment(
            name="ml-pipeline-predict",
            schedule=Cron("0 * * * *", timezone=TZ),
        ),
        evaluate_flow.to_deployment(name="ml-pipeline-evaluate"),
        install_flow.to_deployment(name="ml-pipeline-install"),
        code_flow.to_deployment(name="ml-pipeline-code"),
        clean_flow.to_deployment(name="ml-pipeline-clean"),
        api_flow.to_deployment(name="ml-pipeline-api"),
        ui_flow.to_deployment(name="ml-pipeline-ui"),
    )
