import os

import requests
import streamlit as st

API_URL = os.environ.get("CHURN_API_URL", "http://127.0.0.1:8000").rstrip("/")

st.set_page_config(page_title="Prédiction de départ client", layout="wide")
st.title("Prédiction de départ client")
st.write("Renseignez le profil du client pour obtenir la prédiction du modèle.")

with st.sidebar:
    st.subheader("État de l’API")
    try:
        health = requests.get(f"{API_URL}/health", timeout=2)
        health.raise_for_status()
    except requests.RequestException:
        st.error("API indisponible")
    else:
        st.success("API disponible")

with st.form("customer"):
    profile, account = st.columns(2)
    with profile:
        st.subheader("Profil client")
        credit = st.number_input("Score de crédit", 300, 850, 650)
        gender = st.selectbox("Genre", ("Femme", "Homme"))
        age = st.number_input("Âge", 18, 100, 40)
        salary = st.number_input("Salaire estimé", 0.0, 1_000_000.0, 60_000.0, 1000.0)
    with account:
        st.subheader("Compte bancaire")
        tenure = st.number_input("Ancienneté (années)", 0, 10, 5)
        balance = st.number_input("Solde", 0.0, 1_000_000.0, 10_000.0, 1000.0)
        products = st.number_input("Nombre de produits", 1, 4, 2)
        card = st.selectbox("Carte bancaire", ("Oui", "Non"))
        active = st.selectbox("Membre actif", ("Oui", "Non"))
    submitted = st.form_submit_button("Prédire", type="primary")

if submitted:
    customer = {
        "CreditScore": credit,
        "Gender": int(gender == "Homme"),
        "Age": age,
        "Tenure": tenure,
        "Balance": balance,
        "NumOfProducts": products,
        "HasCrCard": int(card == "Oui"),
        "IsActiveMember": int(active == "Oui"),
        "EstimatedSalary": salary,
    }
    try:
        with st.spinner("Calcul de la prédiction…"):
            response = requests.post(f"{API_URL}/predict", json=customer, timeout=5)
            response.raise_for_status()
            prediction = response.json()["prediction"]
    except requests.ConnectionError:
        st.error("API injoignable. Démarrez FastAPI et réessayez.")
    except requests.Timeout:
        st.error("L’API met trop de temps à répondre. Réessayez.")
    except requests.HTTPError as exc:
        if exc.response.status_code == 422:
            st.error("Données refusées par l’API. Vérifiez les champs du formulaire.")
        else:
            st.error(f"Erreur de l’API (HTTP {exc.response.status_code}).")
    except (requests.RequestException, ValueError, KeyError, TypeError):
        st.error("Réponse inattendue de l’API.")
    else:
        if prediction == 0:
            st.success("Le modèle prédit que le client restera.")
        elif prediction == 1:
            st.warning("Le modèle prédit que le client quittera la banque.")
        else:
            st.error("Réponse inattendue de l’API.")
