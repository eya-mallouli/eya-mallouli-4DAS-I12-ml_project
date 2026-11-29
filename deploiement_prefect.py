from prefect import serve
from prefect.schedules import Cron

from pipeline_prefect import (
    all_flow,
    train_flow,
    predict_flow,
    evaluate_flow,
    install_flow,
    clean_flow,
    code_flow,
)

# Sans fuseau, Prefect utilise l'UTC (une heure de décalage avec Tunis)
FUSEAU = "Africa/Tunis"

if __name__ == "__main__":
    # all : chaque nuit à 2 h
    all_deploy = all_flow.to_deployment(
        name="ml-pipeline-all",
        schedule=Cron("0 2 * * *", timezone=FUSEAU),
        tags=["full-pipeline", "mlops"],
    )
    # train : chaque lundi à 3 h
    train_deploy = train_flow.to_deployment(
        name="ml-pipeline-train",
        schedule=Cron("0 3 * * 1", timezone=FUSEAU),
        tags=["training", "mlops"],
    )
    # predict : toutes les heures
    predict_deploy = predict_flow.to_deployment(
        name="ml-pipeline-predict",
        schedule=Cron("0 * * * *", timezone=FUSEAU),
        tags=["prediction", "mlops"],
    )
    # Sans planification : lancés à la main (bouton Run ou prefect deployment run)
    evaluate_deploy = evaluate_flow.to_deployment(
        name="ml-pipeline-evaluate", tags=["evaluation", "mlops"]
    )
    install_deploy = install_flow.to_deployment(
        name="ml-pipeline-install", tags=["setup", "mlops"]
    )
    clean_deploy = clean_flow.to_deployment(
        name="ml-pipeline-clean", tags=["maintenance", "mlops"]
    )
    code_deploy = code_flow.to_deployment(
        name="ml-pipeline-code", tags=["quality", "mlops"]
    )

    # Ce processus reste actif : c'est le worker qui exécute les runs
    serve(
        all_deploy,
        train_deploy,
        predict_deploy,
        evaluate_deploy,
        install_deploy,
        clean_deploy,
        code_deploy,
    )
