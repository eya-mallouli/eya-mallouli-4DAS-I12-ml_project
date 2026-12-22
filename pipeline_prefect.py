import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import requests
from model_pipeline import ES_URL, push_run_to_es
from prefect import flow, task, get_run_logger

from model_pipeline import (
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model,
    predict,
    train_model_mlflow,
    evaluate_model_mlflow,
    promouvoir_si_meilleur,
)

# Seuls ces fichiers sont analysés (qualité et sécurité)
FILES = [
    "model_pipeline.py",
    "main.py",
    "pipeline_prefect.py",
    "app.py",
    "streamlit_app.py",
]
# Dépôt Git distant du projet
REPO_URL = "https://github.com/eya-mallouli/eya-mallouli-4DAS-I12-ml_project.git"
# Dossier du projet (celui qui contient ce fichier)
PROJECT_DIR = Path(__file__).resolve().parent


def run_cmd(cmd, blocking=True):
    """Exécute une commande dans le dossier du projet et journalise sa sortie."""
    logger = get_run_logger()
    result = subprocess.run(cmd, capture_output=True, text=True, cwd=PROJECT_DIR)
    logger.info(result.stdout + result.stderr)
    if result.returncode != 0:
        if blocking:
            raise RuntimeError(f"Commande en échec : {' '.join(cmd)}")
        logger.warning("Problèmes détectés (non bloquant)")


# ---------- Tasks : récupération du projet ----------
@task(name="Récupération du projet (git)")
def fetch_project():
    """Première étape : met à jour le dépôt s'il existe, sinon le clone."""
    if (PROJECT_DIR / ".git").exists():
        run_cmd(["git", "pull", "--ff-only", "origin", "main"], blocking=False)
    else:
        run_cmd(["git", "clone", REPO_URL, str(PROJECT_DIR)])


# ---------- Tasks : code ----------
@task(name="Installer les dépendances")
def install_dependencies():
    run_cmd([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])


@task(name="Formatage du code")
def format_code():
    run_cmd([sys.executable, "-m", "black", *FILES])


@task(name="Qualité du code")
def check_quality():
    run_cmd(
        [sys.executable, "-m", "flake8", "--max-line-length=88", *FILES],
        blocking=False,
    )


@task(name="Sécurité du code")
def check_security():
    run_cmd([sys.executable, "-m", "bandit", "-q", "-ll", *FILES], blocking=False)


@task(name="Tests unitaires")
def run_tests():
    run_cmd([sys.executable, "-m", "pytest", "-q", "test_model_pipeline.py"])


# ---------- Tasks : données et modèle ----------
@task(name="Préparation des données")
def prepare_task():
    return prepare_data()


@task(name="Entraînement du modèle")
def train_task(x_train, y_train):
    return train_model(x_train, y_train)


@task(name="Sauvegarde du modèle")
def save_task(model):
    save_model(model)


@task(name="Entraînement MLflow")
def train_mlflow_task(x_train, y_train, n_estimators, max_depth):
    nom = f"rf-{n_estimators}-arbres"
    if max_depth:
        nom += f"-prof{max_depth}"
    return train_model_mlflow(x_train, y_train, n_estimators, max_depth, nom)


@task(name="Évaluation MLflow")
def evaluate_mlflow_task(model, x_test, y_test, run_id):
    return evaluate_model_mlflow(model, x_test, y_test, run_id)


@task(name="Chargement du modèle")
def load_task():
    return load_model()


@task(name="Évaluation du modèle")
def evaluate_task(model, x_test, y_test):
    return evaluate_model(model, x_test, y_test)


@task(name="Prédiction")
def predict_task(x_test):
    predictions = predict(x_test)
    get_run_logger().info(f"10 premières prédictions : {predictions[:10]}")
    return predictions


@task(name="Nettoyage")
def clean_task():
    """Supprime les fichiers générés (caches, modèle, scaler)."""
    for nom in ["__pycache__", ".pytest_cache"]:
        shutil.rmtree(PROJECT_DIR / nom, ignore_errors=True)
    for nom in ["model.joblib", "scaler.joblib"]:
        (PROJECT_DIR / nom).unlink(missing_ok=True)
    get_run_logger().info("Fichiers générés supprimés")


# ---------- Flows ----------
@task(name="Verification Elasticsearch")
def verifier_es_task():
    logger = get_run_logger()
    try:
        requests.get(ES_URL, timeout=20).raise_for_status()
    except requests.RequestException as erreur:
        raise RuntimeError(f"Elasticsearch ne repond pas sur {ES_URL}") from erreur
    logger.info("Elasticsearch operationnel : %s", ES_URL)


@task(name="Envoi monitoring Elasticsearch")
def envoyer_monitoring_task(run_id):
    logger = get_run_logger()
    for essai in range(1, 4):
        try:
            push_run_to_es(run_id)
            logger.info("Run %s envoye dans Elasticsearch", run_id)
            return True
        except Exception as erreur:
            logger.warning("Envoi impossible (essai %s/3) : %s", essai, erreur)
            time.sleep(3)
    logger.warning("Run %s non envoye, le modele reste enregistre", run_id)
    return False


@flow(name="install")
def install_flow():
    install_dependencies()


@flow(name="code")
def code_flow():
    fetch_project()
    format_code()
    check_quality()
    check_security()
    run_tests()


@flow(name="train")
def train_flow(n_estimators=100, max_depth=None):
    verifier_es_task()
    fetch_project()
    x_train, x_test, y_train, y_test = prepare_task()
    model, run_id = train_mlflow_task(x_train, y_train, n_estimators, max_depth)
    save_task(model)
    evaluate_mlflow_task(model, x_test, y_test, run_id)
    envoyer_monitoring_task(run_id)
    return run_id


@flow(name="evaluate")
def evaluate_flow():
    model = load_task()
    x_train, x_test, y_train, y_test = prepare_task()
    evaluate_task(model, x_test, y_test)


@flow(name="predict")
def predict_flow():
    x_train, x_test, y_train, y_test = prepare_task()
    predict_task(x_test)


@flow(name="clean")
def clean_flow():
    clean_task()


@flow(name="all")
def all_flow():
    fetch_project()  # toujours en premier
    install_dependencies()
    format_code()
    check_quality()
    check_security()
    run_tests()
    x_train, x_test, y_train, y_test = prepare_task()
    model = train_task(x_train, y_train)
    save_task(model)
    evaluate_task(model, x_test, y_test)


# ---------- API FastAPI ----------
API_HOST = "127.0.0.1"
API_PORT = "8001"


@task(name="Lancer l'API FastAPI")
def start_api():
    """Lance Uvicorn : la tâche dure tant que le serveur tourne."""
    commande = [
        sys.executable,
        "-m",
        "uvicorn",
        "app:app",
        "--host",
        API_HOST,
        "--port",
        API_PORT,
    ]
    get_run_logger().info(f"API : http://{API_HOST}:{API_PORT}/docs")
    subprocess.run(commande, cwd=PROJECT_DIR)


@flow(name="api")
def api_flow():
    start_api()


# ---------- Interface Streamlit ----------
@task(name="Lancer l'interface Streamlit")
def start_ui():
    """Lance Streamlit : la tâche dure tant que l'interface tourne."""
    commande = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        "streamlit_app.py",
        "--server.port",
        "8501",
        "--server.headless",
        "true",
    ]
    try:
        subprocess.run(commande, cwd=PROJECT_DIR)
    except KeyboardInterrupt:
        get_run_logger().info("Interface arrêtée")


@flow(name="ui")
def ui_flow():
    start_ui()


# ---------- Serveur MLflow ----------
MLFLOW_HEALTH = "http://127.0.0.1:5000/health"


def mlflow_repond():
    try:
        return requests.get(MLFLOW_HEALTH, timeout=2).status_code == 200
    except requests.exceptions.RequestException:
        return False


@task(name="Démarrer MLflow")
def start_mlflow():
    """Démarre le serveur MLflow en arrière-plan s'il ne répond pas déjà."""
    logger = get_run_logger()
    if mlflow_repond():
        logger.info("MLflow est déjà démarré")
        return
    commande = [
        sys.executable,
        "-m",
        "mlflow",
        "server",
        "--backend-store-uri",
        "sqlite:///mlflow.db",
        "--host",
        # Écoute sur toutes les interfaces : accès depuis Windows (WSL)
        "0.0.0.0",  # nosec B104
        "--port",
        "5000",
    ]
    with open(PROJECT_DIR / "mlflow.log", "w", encoding="utf-8") as journal:
        subprocess.Popen(
            commande,
            cwd=PROJECT_DIR,
            stdout=journal,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    for _ in range(90):
        time.sleep(2)
        if mlflow_repond():
            logger.info("MLflow : http://127.0.0.1:5000")
            return
    raise RuntimeError("MLflow n'a pas démarré (voir mlflow.log)")


@flow(name="mlflow")
def mlflow_flow():
    start_mlflow()


# ---------- Promotion du meilleur modèle ----------
@task(name="Promotion du modèle")
def promote_task(run_id):
    """Compare le nouveau run au champion et déplace l'alias si meilleur."""
    return promouvoir_si_meilleur(run_id)


@flow(name="promote")
def promote_flow(n_estimators=100, max_depth=None):
    run_id = train_flow(n_estimators, max_depth)
    promote_task(run_id)


# ---------------------------------------------------------------
# Atelier 6 : livraison continue avec Docker
# ---------------------------------------------------------------
DOCKER_ID = os.getenv("DOCKER_ID", "eyamallouli4")
IMAGE_NAME = os.getenv("IMAGE_NAME", "eya_mallouli_4das_i12_mlops")
IMAGE_TAG = os.getenv("IMAGE_TAG", "1.0")
IMAGE_HUB = f"{DOCKER_ID}/{IMAGE_NAME}:{IMAGE_TAG}"
CONTENEUR = os.getenv("CONTENEUR", "api_mlops")
PORT_HOTE = os.getenv("PORT_HOTE", "8001")


def docker(args, check=True):
    """Lance une commande docker (liste d'arguments, sans shell)."""
    return subprocess.run(["docker", *args], cwd=PROJECT_DIR, check=check)


@task
def construire_image():
    logger = get_run_logger()
    docker(["build", "-t", IMAGE_NAME, "."])
    docker(["tag", IMAGE_NAME, IMAGE_HUB])
    logger.info("Image construite : %s -> %s", IMAGE_NAME, IMAGE_HUB)


@task
def pousser_image():
    logger = get_run_logger()
    docker(["push", IMAGE_HUB])
    logger.info("Image poussee sur Docker Hub : %s", IMAGE_HUB)


@task
def lancer_conteneur():
    logger = get_run_logger()
    docker(["rm", "-f", CONTENEUR], check=False)
    docker(["run", "-d", "-p", f"{PORT_HOTE}:8000", "--name", CONTENEUR, IMAGE_HUB])
    logger.info("Conteneur %s lance sur le port %s", CONTENEUR, PORT_HOTE)


@task
def verifier_api():
    logger = get_run_logger()
    url = f"http://127.0.0.1:{PORT_HOTE}/health"
    for _ in range(20):
        try:
            rep = requests.get(url, timeout=3)
            if rep.status_code == 200:
                logger.info("API operationnelle : %s", rep.json())
                return rep.json()
        except requests.RequestException:
            pass
        time.sleep(2)
    raise RuntimeError(f"L'API ne repond pas sur {url}")


@flow(name="cd")
def cd_flow():
    construire_image()
    pousser_image()
    lancer_conteneur()
    verifier_api()


FLOWS = {
    "cd": cd_flow,
    "all": all_flow,
    "train": train_flow,
    "entrainement": train_flow,
    "evaluate": evaluate_flow,
    "predict": predict_flow,
    "code": code_flow,
    "install": install_flow,
    "clean": clean_flow,
    "api": api_flow,
    "ui": ui_flow,
    "mlflow": mlflow_flow,
    "promote": promote_flow,
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--flow", default="all", choices=list(FLOWS))
    parser.add_argument("--n-estimators", type=int, default=100)
    parser.add_argument("--max-depth", type=int, default=0)
    args = parser.parse_args()
    if args.flow in ("train", "entrainement", "promote"):
        FLOWS[args.flow](args.n_estimators, args.max_depth or None)
    else:
        FLOWS[args.flow]()
