import argparse
import subprocess
import sys

from prefect import flow, task, get_run_logger

from model_pipeline import (
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model,
)

# Seuls ces fichiers sont analysés (qualité et sécurité)
FILES = ["model_pipeline.py", "main.py", "pipeline_prefect.py"]


def run_cmd(cmd, blocking=True):
    """Exécute une commande, affiche sa sortie et gère l'échec."""
    logger = get_run_logger()
    result = subprocess.run(cmd, capture_output=True, text=True)
    logger.info(result.stdout + result.stderr)
    if result.returncode != 0:
        if blocking:
            raise RuntimeError(f"Commande en échec : {' '.join(cmd)}")
        logger.warning("Problèmes détectés (non bloquant)")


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


@task(name="Chargement du modèle")
def load_task():
    return load_model()


@task(name="Évaluation du modèle")
def evaluate_task(model, x_test, y_test):
    return evaluate_model(model, x_test, y_test)


# ---------- Flows ----------
@flow(name="install")
def install_flow():
    install_dependencies()


@flow(name="code")
def code_flow():
    format_code()
    check_quality()
    check_security()
    run_tests()


@flow(name="train")
def train_flow():
    x_train, x_test, y_train, y_test = prepare_task()
    model = train_task(x_train, y_train)
    save_task(model)


@flow(name="evaluate")
def evaluate_flow():
    model = load_task()
    x_train, x_test, y_train, y_test = prepare_task()
    evaluate_task(model, x_test, y_test)


@flow(name="all")
def all_flow():
    install_dependencies()
    format_code()
    check_quality()
    check_security()
    run_tests()
    x_train, x_test, y_train, y_test = prepare_task()
    model = train_task(x_train, y_train)
    save_task(model)
    evaluate_task(model, x_test, y_test)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--flow",
        default="all",
        choices=["all", "train", "entrainement", "evaluate", "code", "install"],
    )
    args = parser.parse_args()

    flows = {
        "all": all_flow,
        "train": train_flow,
        "entrainement": train_flow,
        "evaluate": evaluate_flow,
        "code": code_flow,
        "install": install_flow,
    }
    flows[args.flow]()
