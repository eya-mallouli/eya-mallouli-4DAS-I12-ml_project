import os
from pathlib import Path
from typing import Literal

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from model_pipeline import (
    MLFLOW_URI,
    MODEL_NAME,
    evaluate_model,
    load_model,
    predict_one,
    prepare_data,
    save_model,
    train_model,
)

# Chemins du modèle et du scaler (dans le dossier du projet)
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.joblib"
SCALER_PATH = BASE_DIR / "scaler.joblib"

# Ordre des colonnes utilisé à l'entraînement
COLONNES = [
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
# LabelEncoder trie par ordre alphabétique : Female = 0, Male = 1
GENRE = {"Female": 0, "Male": 1}

app = FastAPI(title="API de prédiction du churn")

# Le modèle et le scaler sont chargés une seule fois, au démarrage
REGISTRY_URI = f"models:/{MODEL_NAME}@champion"


def charger_modele():
    """Charge le modèle @champion du Registry, sinon le fichier local."""
    os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "0")
    os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "10")
    try:
        mlflow.set_tracking_uri(MLFLOW_URI)
        return mlflow.sklearn.load_model(REGISTRY_URI), "registry"
    except Exception as exc:
        print(f"Registry indisponible ({exc}) : modèle local utilisé")
        return load_model(str(MODEL_PATH)), "fichier local"


model, model_source = charger_modele()
scaler = joblib.load(SCALER_PATH)


class Features(BaseModel):
    """Caractéristiques d'un client (schéma validé par Pydantic)."""

    CreditScore: int = Field(ge=300, le=900, description="Score de crédit")
    Gender: Literal["Male", "Female"]
    Age: int = Field(ge=18, le=100)
    Tenure: int = Field(ge=0, le=10, description="Années dans la banque")
    Balance: float = Field(ge=0)
    NumOfProducts: int = Field(ge=1, le=4)
    HasCrCard: int = Field(ge=0, le=1)
    IsActiveMember: int = Field(ge=0, le=1)
    EstimatedSalary: float = Field(ge=0)

    model_config = {
        "json_schema_extra": {
            "example": {
                "CreditScore": 600,
                "Gender": "Female",
                "Age": 40,
                "Tenure": 3,
                "Balance": 60000,
                "NumOfProducts": 2,
                "HasCrCard": 1,
                "IsActiveMember": 1,
                "EstimatedSalary": 50000,
            }
        }
    }


@app.get("/health")
def health():
    """Indique que le service est démarré et le modèle chargé."""
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "model_source": model_source,
    }


@app.post("/predict")
def predict_route(data: Features):
    """Renvoie 1 si le client risque de partir, 0 sinon."""
    try:
        ligne = data.model_dump()
        ligne["Gender"] = GENRE[ligne["Gender"]]
        x = scaler.transform(pd.DataFrame([ligne], columns=COLONNES))
        prediction = predict_one(model, x)
        return {"prediction": int(prediction[0])}
    except Exception as exc:
        raise HTTPException(
            status_code=500, detail=f"Erreur de prédiction : {exc}"
        ) from exc


class RetrainParams(BaseModel):
    """Hyperparamètres du réentraînement."""

    n_estimators: int = Field(100, ge=10, le=500)
    max_depth: int | None = Field(None, ge=1, le=50)


@app.post("/retrain")
def retrain_route(params: RetrainParams):
    """Réentraîne le modèle, le sauvegarde et le recharge."""
    global model, scaler, model_source
    try:
        x_train, x_test, y_train, y_test = prepare_data(
            str(BASE_DIR / "Churn_Modelling.csv")
        )
        nouveau = train_model(x_train, y_train, params.n_estimators, params.max_depth)
        accuracy = evaluate_model(nouveau, x_test, y_test)
        save_model(nouveau, str(MODEL_PATH))
        model, scaler = nouveau, joblib.load(SCALER_PATH)
        model_source = "réentraînement"
        return {"accuracy": float(accuracy)}
    except Exception as exc:
        raise HTTPException(
            status_code=500, detail=f"Erreur d'entraînement : {exc}"
        ) from exc
