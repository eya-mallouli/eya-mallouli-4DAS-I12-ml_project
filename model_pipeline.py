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
        exemple = pd.DataFrame(x_train[:5], columns=FEATURES)
        mlflow.sklearn.log_model(
            model,
            name="model",
            input_example=exemple,
            serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
        )
    return model, run.info.run_id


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
        "f1": float(f1_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred)),
        "recall": float(recall_score(y_test, y_pred)),
        "roc_auc": float(roc_auc_score(y_test, y_proba)),
    }
    with mlflow.start_run(run_id=run_id):
        mlflow.log_metrics(metriques)
        with tempfile.TemporaryDirectory() as dossier:
            chemin = os.path.join(dossier, "confusion_matrix.png")
            fig, ax = plt.subplots()
            ConfusionMatrixDisplay.from_predictions(y_test, y_pred, ax=ax)
            fig.savefig(chemin)
            plt.close(fig)
            mlflow.log_artifact(chemin)
    print(f"Métriques : {metriques}")
    return metriques
