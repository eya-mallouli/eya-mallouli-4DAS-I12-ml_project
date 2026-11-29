import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier

from model_pipeline import (
    prepare_data,
    train_model,
    evaluate_model,
    predict,
    save_model,
    load_model,
)


@pytest.fixture
def csv_path(tmp_path):
    """Crée un petit CSV factice au même format que Churn_Modelling.csv."""
    rng = np.random.default_rng(1)
    n = 100
    df = pd.DataFrame(
        {
            "RowNumber": range(1, n + 1),
            "CustomerId": range(1000, 1000 + n),
            "Surname": ["Test"] * n,
            "CreditScore": rng.integers(350, 850, n),
            "Geography": rng.choice(["France", "Spain", "Germany"], n),
            "Gender": rng.choice(["Male", "Female"], n),
            "Age": rng.integers(18, 90, n),
            "Tenure": rng.integers(0, 10, n),
            "Balance": rng.uniform(0, 200000, n),
            "NumOfProducts": rng.integers(1, 4, n),
            "HasCrCard": rng.integers(0, 2, n),
            "IsActiveMember": rng.integers(0, 2, n),
            "EstimatedSalary": rng.uniform(10000, 200000, n),
            "Exited": rng.integers(0, 2, n),
        }
    )
    path = tmp_path / "churn.csv"
    df.to_csv(path, index=False)
    return str(path)


@pytest.fixture
def small_data():
    """Jeu de données de classification synthétique."""
    return make_classification(n_samples=100, n_features=8, random_state=1)


class FixedModel:
    """Faux modèle qui renvoie toujours les prédictions données."""

    def __init__(self, preds):
        self.preds = np.asarray(preds)

    def predict(self, x):
        return self.preds


# ---------- prepare_data ----------
def test_prepare_data_cas_normal(csv_path, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # le scaler est écrit dans le dossier courant
    x_train, x_test, y_train, y_test = prepare_data(csv_path)
    assert x_train.shape == (80, 9)  # 80 % pour l'entraînement, 9 variables
    assert x_test.shape == (20, 9)  # 20 % pour le test
    assert len(y_train) == 80 and len(y_test) == 20
    assert np.allclose(x_train.mean(axis=0), 0, atol=1e-7)  # données normalisées
    assert (tmp_path / "scaler.joblib").exists()  # scaler sauvegardé


def test_prepare_data_fichier_absent(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(FileNotFoundError):
        prepare_data("inexistant.csv")


def test_prepare_data_colonnes_manquantes(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    mauvais = tmp_path / "mauvais.csv"
    mauvais.write_text("a,b\n1,2\n")
    with pytest.raises(KeyError):
        prepare_data(str(mauvais))


# ---------- train_model ----------
def test_train_model_cas_normal(small_data):
    x, y = small_data
    model = train_model(x, y)
    assert isinstance(model, RandomForestClassifier)
    assert model.n_estimators == 100
    assert len(model.predict(x)) == len(y)


def test_train_model_cas_limite(small_data):
    x, y = small_data
    with pytest.raises(ValueError):
        train_model(x[:10], y[:5])  # tailles incohérentes
    with pytest.raises(ValueError):
        train_model(np.empty((0, 8)), np.empty(0))  # aucune donnée


# ---------- evaluate_model ----------
def test_evaluate_model_cas_normal(small_data):
    _, y = small_data
    assert evaluate_model(FixedModel(y), np.zeros((len(y), 1)), y) == 1.0
    assert evaluate_model(FixedModel(1 - y), np.zeros((len(y), 1)), y) == 0.0


def test_evaluate_model_cas_limite():
    # 5 prédictions pour 3 étiquettes : incohérent
    with pytest.raises(ValueError):
        evaluate_model(FixedModel([0, 1, 0, 1, 0]), np.zeros((3, 1)), np.array([0, 1, 0]))


# ---------- save_model / load_model ----------
def test_save_et_load_model_cas_normal(small_data, tmp_path):
    x, y = small_data
    model = train_model(x, y)
    chemin = str(tmp_path / "m.joblib")
    save_model(model, chemin)
    recharge = load_model(chemin)
    assert np.array_equal(model.predict(x), recharge.predict(x))


def test_load_model_fichier_absent(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_model(str(tmp_path / "absent.joblib"))


def test_save_model_dossier_absent(small_data, tmp_path):
    x, y = small_data
    model = train_model(x, y)
    with pytest.raises(FileNotFoundError):
        save_model(model, str(tmp_path / "dossier_absent" / "m.joblib"))


# ---------- predict ----------
def test_predict_cas_normal(small_data, tmp_path):
    x, y = small_data
    chemin = str(tmp_path / "m.joblib")
    joblib.dump(train_model(x, y), chemin)
    predictions = predict(x[:5], model_path=chemin)
    assert predictions.shape == (5,)
    assert set(predictions) <= {0, 1}


def test_predict_cas_limites(small_data, tmp_path):
    x, y = small_data
    with pytest.raises(FileNotFoundError):
        predict(x[:5], model_path=str(tmp_path / "absent.joblib"))
    chemin = str(tmp_path / "m.joblib")
    joblib.dump(train_model(x, y), chemin)
    with pytest.raises(ValueError):
        predict(np.zeros((3, 2)), model_path=chemin)  # mauvais nombre de variables
