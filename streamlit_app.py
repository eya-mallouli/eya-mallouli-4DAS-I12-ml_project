import os

import pandas as pd
import requests
import streamlit as st

# Adresse de l'API FastAPI (le port 8000 est pris par le webhook)
API_URL = os.getenv("API_URL", "http://127.0.0.1:8001")
TIMEOUT = 5

st.set_page_config(page_title="Prédiction du churn", page_icon="🏦")


def api_disponible():
    """Vérifie que l'API répond (timeout court pour ne pas bloquer la page)."""
    try:
        reponse = requests.get(f"{API_URL}/health", timeout=2)
        return reponse.status_code == 200
    except requests.exceptions.RequestException:
        return False


# Barre latérale : état de l'API
with st.sidebar:
    st.header("État de l'API")
    if api_disponible():
        st.success("API en ligne")
    else:
        st.error("API injoignable")
    st.caption(f"Adresse : {API_URL}")

st.title("🏦 Prédiction du départ d'un client")
st.write(
    "Renseignez les informations du client. Le modèle estime s'il risque de "
    "quitter la banque."
)

# Formulaire : l'appel à l'API n'est fait qu'au clic sur le bouton
onglet_prediction, onglet_entrainement = st.tabs(["Prédiction", "Réentraînement"])

with onglet_prediction:
    with st.form("formulaire"):
        col1, col2 = st.columns(2)
        with col1:
            credit_score = st.number_input("Score de crédit", 300, 900, 600)
            gender = st.selectbox("Genre", ["Female", "Male"])
            age = st.number_input("Âge", 18, 100, 40)
            tenure = st.number_input("Ancienneté (années)", 0, 10, 3)
            balance = st.number_input("Solde du compte", 0.0, 1_000_000.0, 60000.0)
        with col2:
            num_products = st.number_input("Nombre de produits", 1, 4, 2)
            has_card = st.selectbox(
                "Carte de crédit", [1, 0], format_func=lambda v: "Oui" if v else "Non"
            )
            is_active = st.selectbox(
                "Membre actif", [1, 0], format_func=lambda v: "Oui" if v else "Non"
            )
            salary = st.number_input("Salaire estimé", 0.0, 1_000_000.0, 50000.0)
        envoye = st.form_submit_button("Prédire")

    if envoye:
        # Mêmes clés que le schéma Pydantic de app.py
        donnees = {
            "CreditScore": credit_score,
            "Gender": gender,
            "Age": age,
            "Tenure": tenure,
            "Balance": balance,
            "NumOfProducts": num_products,
            "HasCrCard": has_card,
            "IsActiveMember": is_active,
            "EstimatedSalary": salary,
        }
        try:
            with st.spinner("Prédiction en cours..."):
                reponse = requests.post(
                    f"{API_URL}/predict", json=donnees, timeout=TIMEOUT
                )
        except requests.exceptions.RequestException:
            st.error("Impossible de joindre l'API. Vérifiez qu'elle est démarrée.")
        else:
            if reponse.status_code == 200:
                prediction = reponse.json()["prediction"]
                if prediction == 1:
                    st.warning("Le client risque de quitter la banque.")
                    st.metric("Résultat", "Départ probable")
                else:
                    st.success("Le client devrait rester.")
                    st.metric("Résultat", "Client fidèle")
            elif reponse.status_code == 422:
                st.error("Données refusées par l'API : vérifiez les champs saisis.")
            else:
                st.error(f"Erreur interne de l'API (code {reponse.status_code}).")

    # ---------- Prédiction à partir d'un fichier CSV ----------
    COLONNES_CSV = [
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

    def predire_fichier(tableau):
        """Envoie chaque ligne à l'API et renvoie la liste des résultats."""
        resultats = []
        for ligne in tableau[COLONNES_CSV].to_dict(orient="records"):
            reponse = requests.post(f"{API_URL}/predict", json=ligne, timeout=TIMEOUT)
            if reponse.status_code == 200:
                depart = reponse.json()["prediction"] == 1
                resultats.append("Départ probable" if depart else "Client fidèle")
            else:
                resultats.append(f"Erreur {reponse.status_code}")
        return resultats

    st.subheader("Prédiction à partir d'un fichier CSV")
    fichier = st.file_uploader("Fichier CSV (100 premières lignes)", type="csv")

    if fichier is not None:
        try:
            tableau = pd.read_csv(fichier, nrows=100)
        except ValueError:
            st.error("Fichier illisible : vérifiez que c'est un CSV valide.")
        else:
            manquantes = [c for c in COLONNES_CSV if c not in tableau.columns]
            if manquantes:
                st.error(f"Colonnes manquantes : {', '.join(manquantes)}")
            elif tableau[COLONNES_CSV].isnull().any().any():
                st.error("Le fichier contient des valeurs vides.")
            else:
                try:
                    tableau["Résultat"] = predire_fichier(tableau)
                except requests.exceptions.RequestException:
                    st.error("Impossible de joindre l'API.")
                else:
                    st.dataframe(tableau)

with onglet_entrainement:
    n_estimators = st.slider("Nombre d'arbres", 10, 500, 100, step=10)
    max_depth = st.slider("Profondeur maximale (0 = illimitée)", 0, 50, 0)
    if st.button("Réentraîner le modèle"):
        parametres = {"n_estimators": n_estimators, "max_depth": max_depth or None}
        try:
            with st.spinner("Entraînement en cours..."):
                reponse = requests.post(
                    f"{API_URL}/retrain", json=parametres, timeout=120
                )
        except requests.exceptions.RequestException:
            st.error("Impossible de joindre l'API.")
        else:
            if reponse.status_code == 200:
                st.success("Modèle réentraîné.")
                st.metric("Accuracy", f"{reponse.json()['accuracy']:.2%}")
            else:
                st.error(f"Échec du réentraînement (code {reponse.status_code}).")
