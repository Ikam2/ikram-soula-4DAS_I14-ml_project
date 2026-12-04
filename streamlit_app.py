"""Interface web qui appelle l'API FastAPI."""

import json

import requests
import streamlit as st

API_URL = "http://127.0.0.1:8000"
MEDS = ["No", "Steady", "Up", "Down"]
DIAGS = [
    "Circulatoire",
    "Respiratoire",
    "Digestif",
    "Diabète",
    "Traumatisme",
    "Musculo-squelettique",
    "Génito-urinaire",
    "Tumeur",
    "Autre",
    "Aucun",
]
CHOICES = {
    "race": ["Caucasian", "AfricanAmerican", "Hispanic", "Asian", "Other", "Inconnu"],
    "gender": ["Female", "Male"],
    "medical_specialty": [
        "InternalMedicine",
        "Family/GeneralPractice",
        "Emergency/Trauma",
        "Cardiology",
        "Surgery",
        "Other",
        "Inconnu",
    ],
    "max_glu_serum": ["Non testé", "Norm", ">200", ">300"],
    "A1Cresult": ["Non testé", "Norm", ">7", ">8"],
    "change": ["No", "Ch"],
    "admission_type": ["Emergency", "Urgent", "Elective", "Inconnu"],
    "discharge_disposition": [
        "Home",
        "Home with care",
        "SNF",
        "Rehab",
        "AMA",
        "Other",
        "Inconnu",
    ],
    "admission_source": ["Emergency room", "Referral", "Transfer", "Inconnu"],
    "diag_1_group": DIAGS,
    "diag_2_group": DIAGS,
    "diag_3_group": DIAGS,
}
LIMITS = {"age": (0, 9), "time_in_hospital": (1, 14), "number_diagnoses": (1, 16)}

st.set_page_config(page_title="Réadmission", layout="wide")
st.title("Risque de réadmission à moins de 30 jours")
st.write("Remplissez les informations du patient (âge : 0 = 0-10 ans, 9 = 90-100 ans).")

try:
    online = requests.get(f"{API_URL}/health", timeout=3).status_code == 200
except requests.RequestException:
    online = False
if online:
    st.sidebar.success("🟢 API en ligne")
else:
    st.sidebar.error("🔴 API injoignable")

with open("example.json", encoding="utf-8") as file:
    defaults = json.load(file)

with st.form("patient"):
    columns = st.columns(3)
    data = {}
    for i, (name, value) in enumerate(defaults.items()):
        with columns[i % 3]:
            if isinstance(value, int):
                low, high = LIMITS.get(name, (0, 150))
                data[name] = st.number_input(name, low, high, value)
            else:
                options = CHOICES.get(name, MEDS)
                data[name] = st.selectbox(name, options, options.index(value))
    submitted = st.form_submit_button("Prédire")

if submitted:
    try:
        with st.spinner("Prédiction en cours..."):
            response = requests.post(f"{API_URL}/predict", json=data, timeout=10)
        if response.status_code == 200:
            result = response.json()
            st.metric("Score de risque", f"{result['risk_score']:.2f}")
            if result["prediction"] == 1:
                st.warning("Risque élevé de réadmission")
            else:
                st.success("Risque faible de réadmission")
        elif response.status_code == 422:
            st.error("Données refusées par l'API (422).")
        else:
            st.error(f"Erreur de l'API ({response.status_code}).")
    except requests.RequestException:
        st.error("API injoignable. Vérifiez qu'elle est démarrée.")
