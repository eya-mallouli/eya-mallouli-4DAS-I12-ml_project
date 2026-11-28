# Projet MLOps : prédiction du churn client

**Étudiante :** Eya Mallouli
**Classe :** 4DAS-I12

## Description

Ce projet regroupe les trois premiers ateliers du module MLOps : mise en place de l'environnement, modularisation du code d'un notebook Jupyter, puis automatisation du pipeline avec Prefect. Le modèle est un RandomForest qui prédit si un client quitte la banque, à partir du jeu de données `Churn_Modelling.csv`.

## Contenu du dépôt

| Fichier | Rôle |
|---|---|
| `requirements.txt` | Liste des dépendances Python |
| `test_environment.py` | Test de l'environnement (Atelier 1) |
| `model_pipeline.py` | Fonctions modulaires : préparation, entraînement, évaluation, sauvegarde, chargement, prédiction (Atelier 2) |
| `main.py` | Exécution des étapes en ligne de commande (Atelier 2) |
| `test_model_pipeline.py` | Test unitaire avec pytest (Atelier 3) |
| `pipeline_prefect.py` | Tâches et flows Prefect : install, code, train, evaluate, all (Atelier 3) |
| `deploiement_prefect.py` | Déploiements planifiés Prefect, exécution quotidienne à 02h00 (Atelier 3) |
| `Churn_Modelling.csv` | Jeu de données fourni par l'enseignante |

## Installation

    python3 -m venv venv
    source venv/bin/activate
    pip install -r requirements.txt

## Utilisation

Atelier 2, en ligne de commande :

    python3 main.py --prepare
    python3 main.py --train
    python3 main.py --evaluate

Atelier 3, avec Prefect :

    python pipeline_prefect.py --flow code
    python pipeline_prefect.py --flow train
    python pipeline_prefect.py --flow evaluate
    python pipeline_prefect.py --flow all

Déploiement planifié (3 terminaux) :

    prefect server start
    python deploiement_prefect.py
    prefect deployment run 'all/ml-pipeline-all'

## Résultat

Précision (accuracy) du modèle sur le jeu de test : **0.8555**.

## Remarque

Les fichiers `model.joblib` et `scaler.joblib` ne sont pas versionnés. Ils sont générés par la commande `python3 main.py --train`.
