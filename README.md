# Projet MLOps : prédiction du churn client

**Étudiante :** Eya Mallouli
**Classe :** 4DAS-I12

Modèle RandomForest qui prédit si un client quitte la banque, à partir de `Churn_Modelling.csv`. Le projet couvre les ateliers 1 à 7 du module MLOps.

## Contenu du dépôt

| Fichier | Rôle | Atelier |
|---|---|---|
| `requirements.txt` | Dépendances Python | 1 |
| `test_environment.py` | Test de l'environnement | 1 |
| `model_pipeline.py` | Fonctions : préparation, entraînement, évaluation, prédiction, sauvegarde, chargement | 2 |
| `main.py` | Exécution des étapes en ligne de commande | 2 |
| `test_model_pipeline.py` | Tests pytest : un cas normal et un cas limite par fonction | 3 |
| `pipeline_prefect.py` | Tasks et flows Prefect | 3 |
| `deploiement_prefect.py` | Déploiements planifiés (fuseau Africa/Tunis) | 3 |
| `webhook_receiver.py` | Récepteur du webhook GitHub (FastAPI, port 8000) | 3 |
| `Churn_Modelling.csv` | Jeu de données fourni par l'enseignante | 2 |

## Atelier 1 : environnement

WSL 2, Ubuntu, Python 3, virtualenv et installation des dépendances.

    python3 -m venv venv
    source venv/bin/activate
    pip install -r requirements.txt
    python test_environment.py

## Atelier 2 : modularisation

    python3 main.py --prepare
    python3 main.py --train
    python3 main.py --evaluate

Précision (accuracy) obtenue : **0.8555**.

## Atelier 3 : pipeline Prefect

Flows : `install`, `code`, `train`, `evaluate`, `predict`, `clean`, `all`.

    python pipeline_prefect.py --flow code
    python pipeline_prefect.py --flow train
    python pipeline_prefect.py --flow evaluate
    python pipeline_prefect.py --flow all

Le flow `code` enchaîne : récupération Git, formatage (black), qualité (flake8), sécurité (bandit) et tests (pytest).

### Planification (fuseau Africa/Tunis)

| Flow | Horaire |
|---|---|
| `all` | chaque nuit à 2 h |
| `train` | chaque lundi à 3 h |
| `predict` | toutes les heures |
| `evaluate`, `install`, `clean`, `code` | manuel |

### Lancement avec 4 terminaux

    prefect server start
    python deploiement_prefect.py
    uvicorn webhook_receiver:app --host 127.0.0.1 --port 8000
    ngrok http 127.0.0.1:8000

### Webhook GitHub

Chaque push sur `main` envoie une requête à ngrok, puis au récepteur (qui vérifie la signature HMAC avec le secret), puis à l'API Prefect, et le worker exécute le flow `code`. Le secret est lu dans la variable d'environnement `GITHUB_WEBHOOK_SECRET` et n'est jamais versionné.

## Fichiers non versionnés

`venv/`, `*.joblib` (générés par `python3 main.py --train`), caches Python et fichiers sensibles (voir `.gitignore`).

## Atelier 4 bis : interface Streamlit

Installation et entraînement du modèle :

    pip install -r requirements.txt
    python main.py --train

API (terminal 1, port 8001 car le 8000 est pris par le webhook) :

    uvicorn app:app --host 127.0.0.1 --port 8001

Interface (terminal 2), sur http://localhost:8501 :

    streamlit run streamlit_app.py --server.port 8501

Fonctions : prédiction, import CSV, réentraînement (/retrain).
Flow Prefect : python pipeline_prefect.py --flow ui (serveur Prefect démarré).

## Atelier 4 : API FastAPI

- `app.py` expose la fonction de prédiction : `POST /predict` et `GET /health`
- Les données sont validées par un schéma Pydantic (une donnée invalide renvoie 422)
- Le modèle et le scaler sont chargés une seule fois, au démarrage
- Documentation interactive : `http://127.0.0.1:8001/docs`
- Lancement par Prefect : `python pipeline_prefect.py --flow api`

Le port 8001 évite le conflit avec le récepteur du webhook (port 8000).

## Atelier 5 : suivi des modèles avec MLflow

Serveurs (le démarrage de MLflow peut prendre 1 à 2 minutes) :

    make mlflow                    # MLflow sur http://127.0.0.1:5000
    make mlflow-stop               # arrêter MLflow
    prefect server start           # Prefect sur http://127.0.0.1:4200

Flows Prefect (`python pipeline_prefect.py --flow <nom>`) :

- `train --n-estimators 200` : entraîne le modèle et enregistre un run MLflow
  (paramètres, métriques, tags, matrice de confusion, modèle, courbe d'apprentissage)
- `promote --n-estimators 250` : entraîne, compare le f1 au champion et déplace
  l'alias `champion` si le nouveau modèle est meilleur
- `mlflow` : démarre le serveur MLflow

Model Registry : le modèle `eya-mallouli-4DAS-I12-churn` a deux alias,
`champion` (meilleur f1) et `challenger`.

L'API charge `models:/eya-mallouli-4DAS-I12-churn@champion` et utilise
`model.joblib` si MLflow est arrêté. Le champ `model_source` de `/health`
indique la source utilisée.

Les runs et le registre (`mlflow.db`, `mlartifacts/`) ne sont pas versionnés.

## Atelier 6 : Docker

Images publiées sur Docker Hub (compte `eyamallouli4`) :

| Image | Rôle |
|---|---|
| `eyamallouli4/eya_mallouli_4das_i12_mlops:1.0` | API FastAPI (modèle embarqué) |
| `eyamallouli4/eya_mallouli_4das_i12_ui:1.0` | Interface Streamlit |

Fichiers : `Dockerfile`, `.dockerignore`, `requirements-docker.txt` (API), `Dockerfile.ui` et `requirements-ui.txt` (interface), `Dockerfile.mlflow` (serveur MLflow), `docker-compose.yml`.

### Image de l'API

```bash
docker build -t eya_mallouli_4das_i12_mlops .
docker run -d -p 8001:8000 --name api_mlops eya_mallouli_4das_i12_mlops
curl localhost:8001/health
```

L'image pèse environ 879 Mo (192 Mo de contenu), sous l'objectif de 1 Go. Le port 8001 de la machine est relié au port 8000 du conteneur.

### Publication sur Docker Hub

```bash
docker login
docker tag eya_mallouli_4das_i12_mlops eyamallouli4/eya_mallouli_4das_i12_mlops:1.0
docker push eyamallouli4/eya_mallouli_4das_i12_mlops:1.0
```

Le mot de passe ou le jeton Docker Hub n'est jamais écrit dans le dépôt : `docker login` se fait une fois à la main.

### Livraison continue avec Prefect (flow `cd`)

```bash
python pipeline_prefect.py --flow cd
```

Le flow enchaîne `construire_image`, `pousser_image`, `lancer_conteneur` (avec `docker rm -f` avant `docker run -d -p`) et `verifier_api` (appel de `/health`). Les commandes Docker sont des listes d'arguments, sans `shell=True`. L'identifiant Docker Hub, le nom de l'image et le tag se règlent par les variables d'environnement `DOCKER_ID`, `IMAGE_NAME` et `IMAGE_TAG`.

### Interface et MLflow dans des conteneurs

L'adresse de l'API de l'interface se règle par la variable `API_URL`. MLflow garde sa base et ses artefacts dans un volume nommé :

```bash
docker run -d -p 5000:5000 -v mlflow_data:/mlflow/data --name mlflow_srv eya_mallouli_4das_i12_mlflow
```

### Docker Compose

```bash
docker compose up -d
docker compose ps
docker compose down
```

Trois services : `api` (port 8001), `ui` (port 8501, appelle `http://api:8000`) et `mlflow` (port 5000, volume `mlflow_data`). `docker compose down` arrête les conteneurs sans supprimer le volume.

## Atelier 7 : monitoring avec MLflow, Elasticsearch et Kibana
Chaque run MLflow est envoyé par le pipeline Prefect dans l'index `mlflow-metrics`, puis visualisé dans Kibana (version 8.15.3).

    sudo sysctl -w vm.max_map_count=262144
    docker compose up -d elasticsearch kibana
    make mlflow
    python pipeline_prefect.py --flow train

- Code : `push_run_to_es` (model_pipeline.py) et `envoyer_monitoring_task` (pipeline_prefect.py)
- Métriques suivies : précision train et test, durée d'entraînement, nombre de runs
- Tableau de bord « Monitoring du modèle » : courbe train/test, meilleurs runs, activité et coût
- Seuil utilisé dans Discover : `metric_test_accuracy < 0.857`

![Courbe et meilleurs runs](captures/dashboard_1.png)
![Nombre de runs et durée moyenne](captures/dashboard_2.png)
