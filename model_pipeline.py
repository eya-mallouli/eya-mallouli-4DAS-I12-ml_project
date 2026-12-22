import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
import joblib
import os
import subprocess
import tempfile
from pathlib import Path

import mlflow
import mlflow.sklearn
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def prepare_data(data_path="Churn_Modelling.csv"):
    """Charge le CSV, prétraite les données et retourne train/test normalisés."""
    encoder = LabelEncoder()
    data = pd.read_csv(data_path)
    data = data.drop(["Surname", "Geography"], axis=1)
    data["Gender"] = encoder.fit_transform(data["Gender"])
    data = data.dropna()
    X = data.drop(["Exited", "RowNumber", "CustomerId"], axis=1)
    y = data["Exited"]
    x_train, x_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=1
    )
    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)
    joblib.dump(scaler, "scaler.joblib")
    return x_train_scaled, x_test_scaled, y_train, y_test


def train_model(x_train, y_train, n_estimators=100, max_depth=None):
    """Entraîne un RandomForest et retourne le modèle."""
    model = RandomForestClassifier(
        n_estimators=n_estimators, max_depth=max_depth, random_state=1
    )
    model.fit(x_train, y_train)
    return model


def evaluate_model(model, x_test, y_test):
    """Évalue le modèle sur le jeu de test et retourne l'accuracy."""
    y_pred = model.predict(x_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {accuracy}")
    return accuracy


def predict(features, model_path="model.joblib"):
    """Charge le modèle sauvegardé et prédit sur de nouvelles données."""
    model = joblib.load(model_path)
    return model.predict(features)


def save_model(model, model_path="model.joblib"):
    """Sauvegarde le modèle entraîné avec joblib."""
    joblib.dump(model, model_path)
    print(f"Model saved to {model_path}")


def load_model(model_path="model.joblib"):
    """Charge un modèle sauvegardé avec joblib."""
    model = joblib.load(model_path)
    print(f"Model loaded from {model_path}")
    return model


def predict_one(model, features):
    """Prédit à partir d'un modèle déjà chargé (utilisé par l'API)."""
    return model.predict(features)


# ---------- Suivi MLflow ----------
MLFLOW_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
MLFLOW_EXPERIMENT = "eya-mallouli-4DAS-I12-churn"
MODEL_NAME = "eya-mallouli-4DAS-I12-churn"
FEATURES = [
    "CreditScore",
    "Gender",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "HasCrCard",
    "IsActiveMember",
    "EstimatedSalary",
]
TEST_SIZE = 0.2
RANDOM_STATE = 1


def init_mlflow():
    """Définit le serveur et l'experiment, avant tout autre appel MLflow."""
    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT)


def git_commit():
    """Retourne le hash court du commit Git (relie le run au code)."""
    try:
        sortie = subprocess.run(  # nosec B603 B607
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            cwd=Path(__file__).resolve().parent,
        )
        return sortie.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "inconnu"


def train_model_mlflow(
    x_train, y_train, n_estimators=100, max_depth=None, run_name=None
):
    """Entraîne le modèle et enregistre le run dans MLflow.

    Retourne (modèle, run_id) : le run_id sert à l'évaluation.
    """
    init_mlflow()
    nom = run_name or f"rf-{n_estimators}-arbres"
    with mlflow.start_run(run_name=nom) as run:
        mlflow.log_params(
            {
                "n_estimators": n_estimators,
                "max_depth": str(max_depth),
                "test_size": TEST_SIZE,
                "random_state": RANDOM_STATE,
                "n_train": len(x_train),
                "n_features": len(FEATURES),
            }
        )
        mlflow.set_tags(
            {
                "author": "eya-mallouli",
                "model": "RandomForestClassifier",
                "git_commit": git_commit(),
            }
        )
        model = train_model(x_train, y_train, n_estimators, max_depth)
        mlflow.log_metric("train_accuracy", float(accuracy_score(y_train, model.predict(x_train))))
        exemple = pd.DataFrame(x_train[:5], columns=FEATURES)
        mlflow.sklearn.log_model(
            model,
            name="model",
            input_example=exemple,
            serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
        )
    return model, run.info.run_id


def log_courbe_apprentissage(model, x_test, y_test):
    """Loggue l'accuracy cumulée tous les 10 arbres (paramètre step)."""
    somme = 0
    total = len(model.estimators_)
    for i, arbre in enumerate(model.estimators_, start=1):
        somme = somme + arbre.predict_proba(x_test)
        if i % 10 == 0 or i == total:
            predites = somme.argmax(axis=1)
            mlflow.log_metric(
                "accuracy_cumulee", float(accuracy_score(y_test, predites)), step=i
            )


def evaluate_model_mlflow(model, x_test, y_test, run_id):
    """Évalue le modèle et ajoute métriques et graphique au run existant."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    init_mlflow()
    y_pred = model.predict(x_test)
    y_proba = model.predict_proba(x_test)[:, 1]
    metriques = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "test_accuracy": float(accuracy_score(y_test, y_pred)),
        "f1": float(f1_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred)),
        "recall": float(recall_score(y_test, y_pred)),
        "roc_auc": float(roc_auc_score(y_test, y_proba)),
    }
    with mlflow.start_run(run_id=run_id):
        mlflow.log_metrics(metriques)
        log_courbe_apprentissage(model, x_test, y_test)
        with tempfile.TemporaryDirectory() as dossier:
            chemin = os.path.join(dossier, "confusion_matrix.png")
            fig, ax = plt.subplots()
            ConfusionMatrixDisplay.from_predictions(y_test, y_pred, ax=ax)
            fig.savefig(chemin)
            plt.close(fig)
            mlflow.log_artifact(chemin)
    print(f"Métriques : {metriques}")
    return metriques


def promouvoir_si_meilleur(run_id, metrique="f1"):
    """Compare le nouveau run au champion et déplace l'alias si meilleur."""
    init_mlflow()
    client = mlflow.MlflowClient()
    version = mlflow.register_model(f"runs:/{run_id}/model", MODEL_NAME)
    nouvelle = int(version.version)
    score = client.get_run(run_id).data.metrics[metrique]
    try:
        champion = client.get_model_version_by_alias(MODEL_NAME, "champion")
    except mlflow.exceptions.MlflowException:
        client.set_registered_model_alias(MODEL_NAME, "champion", nouvelle)
        print(f"Aucun champion : la version {nouvelle} devient champion")
        return "champion"
    if not champion.run_id:
        raise RuntimeError("La version champion n'a pas de run associé")
    ancienne = int(champion.version)
    ancien_score = client.get_run(champion.run_id).data.metrics[metrique]
    if score > ancien_score:
        client.set_registered_model_alias(MODEL_NAME, "challenger", ancienne)
        client.set_registered_model_alias(MODEL_NAME, "champion", nouvelle)
        decision = "nouveau champion"
    else:
        client.set_registered_model_alias(MODEL_NAME, "challenger", nouvelle)
        decision = "challenger"
    print(
        f"{metrique} : nouveau {score:.4f} contre champion {ancien_score:.4f}"
        f" -> version {nouvelle} : {decision}"
    )
    return decision


ES_URL = os.getenv("ES_URL", "http://localhost:9200")
ES_INDEX = os.getenv("ES_INDEX", "mlflow-metrics")


def push_run_to_es(run_id):
    """Envoie un run MLflow termine dans l'index Elasticsearch."""
    from datetime import datetime, timezone

    from elasticsearch import Elasticsearch

    init_mlflow()
    client = mlflow.MlflowClient()
    run = client.get_run(run_id)
    info = run.info
    experience = client.get_experiment(info.experiment_id)
    duree = None
    if info.start_time and info.end_time:
        duree = (info.end_time - info.start_time) / 1000
    metriques = {nom: float(val) for nom, val in run.data.metrics.items()}
    params = dict(run.data.params)
    document = {
        "@timestamp": datetime.now(timezone.utc).isoformat(),
        "run_id": info.run_id,
        "run_name": info.run_name or "",
        "experiment_id": info.experiment_id,
        "experiment_name": experience.name,
        "status": info.status,
        "duration_seconds": duree,
        "params": params,
        "metrics": metriques,
    }
    for nom, valeur in metriques.items():
        document[f"metric_{nom}"] = valeur
    for nom, valeur in params.items():
        document[f"param_{nom}"] = valeur
    Elasticsearch(ES_URL, request_timeout=60).index(index=ES_INDEX, id=document["run_id"], document=document)
    return document
