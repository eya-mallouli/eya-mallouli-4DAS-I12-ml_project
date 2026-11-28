from prefect import serve

from pipeline_prefect import all_flow, train_flow, evaluate_flow, code_flow

if __name__ == "__main__":
    # all : tous les jours à 02:00
    all_deploy = all_flow.to_deployment(
        name="ml-pipeline-all",
        cron="0 2 * * *",
        tags=["full-pipeline", "mlops"],
    )
    train_deploy = train_flow.to_deployment(
        name="ml-pipeline-train",
        tags=["training", "mlops"],
    )
    evaluate_deploy = evaluate_flow.to_deployment(
        name="ml-pipeline-evaluate",
        tags=["evaluation", "mlops"],
    )
    code_deploy = code_flow.to_deployment(
        name="ml-pipeline-code",
        tags=["quality", "mlops"],
    )

    # Ce processus reste actif et exécute les flows quand on le demande
    serve(all_deploy, train_deploy, evaluate_deploy, code_deploy)
