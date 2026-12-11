"""Pipeline modulaire du projet Diabetes 130-US Hospitals (prédiction de la réadmission < 30 jours)."""

import math
import os
import subprocess
import tempfile

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

RS = 42  # graine aléatoire, identique à celle du notebook

MLFLOW_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
EXPERIMENT = "readmission-diabetes"
mlflow.set_tracking_uri(MLFLOW_URI)

COLS_MEDS_23 = [
    "metformin",
    "repaglinide",
    "nateglinide",
    "chlorpropamide",
    "glimepiride",
    "acetohexamide",
    "glipizide",
    "glyburide",
    "tolbutamide",
    "pioglitazone",
    "rosiglitazone",
    "acarbose",
    "miglitol",
    "troglitazone",
    "tolazamide",
    "examide",
    "citoglipton",
    "insulin",
    "glyburide-metformin",
    "glipizide-metformin",
    "glimepiride-pioglitazone",
    "metformin-rosiglitazone",
    "metformin-pioglitazone",
]
MEDS_RARES = [
    "acetohexamide",
    "glimepiride-pioglitazone",
    "metformin-pioglitazone",
    "metformin-rosiglitazone",
    "troglitazone",
    "glipizide-metformin",
    "tolbutamide",
    "miglitol",
    "tolazamide",
    "chlorpropamide",
    "citoglipton",
    "examide",
]


def map_admission(x):
    """Regroupe le type d'admission."""
    return {1: "Emergency", 2: "Urgent", 3: "Elective"}.get(x, "Inconnu")


def map_discharge(x):
    """Regroupe le mode de sortie."""
    if x == 1:
        return "Home"
    if x in (6, 8):
        return "Home with care"
    if x == 3:
        return "SNF"
    if x == 22:
        return "Rehab"
    if x == 7:
        return "AMA"
    if x in (18, 25, 26):
        return "Inconnu"
    return "Other"


def map_source(x):
    """Regroupe la provenance de l'admission."""
    if x in (1, 2, 3):
        return "Referral"
    if x == 7:
        return "Emergency room"
    if x in (4, 5, 6, 10, 18, 22, 25, 26):
        return "Transfer"
    return "Inconnu"


def group_specialty(x):
    """Regroupe la spécialité médicale."""
    if x == "Inconnu":
        return "Inconnu"
    if x in ("InternalMedicine", "Family/GeneralPractice"):
        return x
    if "Emergency/Trauma" in x:
        return "Emergency/Trauma"
    if "Cardiology" in x:
        return "Cardiology"
    if "Surgery" in x or "Surgical" in x:
        return "Surgery"
    return "Other"


def group_icd9(code):
    """Regroupe un code diagnostic ICD-9 en grande famille."""
    if pd.isna(code):
        return "Aucun"
    code = str(code).strip()
    if code.startswith(("V", "E")):
        return "Autre"
    x = float(code)
    if 390 <= x < 460 or math.floor(x) == 785:
        return "Circulatoire"
    if 460 <= x < 520 or math.floor(x) == 786:
        return "Respiratoire"
    if 520 <= x < 580 or math.floor(x) == 787:
        return "Digestif"
    if 250 <= x < 251:
        return "Diabète"
    if 800 <= x < 1000:
        return "Traumatisme"
    if 710 <= x < 740:
        return "Musculo-squelettique"
    if 580 <= x < 630 or math.floor(x) == 788:
        return "Génito-urinaire"
    if 140 <= x < 240:
        return "Tumeur"
    return "Autre"


def prepare_data(data_path="data/diabetic_data.csv"):
    """Charge le CSV brut, construit la cohorte propre et la sépare en train/test.

    Retourne X_train, X_test, y_train, y_test (variables non transformées :
    l'encodage et la standardisation sont faits dans train_model, sans fuite de données).
    """
    # Lecture : seul « ? » est une valeur manquante
    df = pd.read_csv(
        data_path, keep_default_na=False, na_values=["?"], low_memory=False
    )
    assert df.shape == (101766, 50), f"Fichier inattendu : {df.shape}"

    # Variables dérivées
    df["total_visits"] = (
        df["number_outpatient"] + df["number_emergency"] + df["number_inpatient"]
    )
    df["nb_meds_used"] = (df[COLS_MEDS_23] != "No").sum(axis=1)
    df["nb_med_changes"] = df[COLS_MEDS_23].isin(["Up", "Down"]).sum(axis=1)

    # Exclusions et déduplication : décès / soins palliatifs, premier séjour par patient
    df = df[~df["discharge_disposition_id"].isin([11, 13, 14, 19, 20, 21])].copy()
    df = (
        df.sort_values(["patient_nbr", "encounter_id"])
        .drop_duplicates(subset="patient_nbr", keep="first")
        .copy()
    )
    df = df[df["gender"] != "Unknown/Invalid"].copy()
    df = df[df["diag_1"].notna()].copy()
    assert len(df) == 69977, f"Cohorte inattendue : {len(df)}"

    # Valeurs manquantes
    df = df.drop(columns=["weight", "payer_code"])
    df["race"] = df["race"].fillna("Inconnu")
    df["medical_specialty"] = df["medical_specialty"].fillna("Inconnu")
    df["A1Cresult"] = df["A1Cresult"].replace("None", "Non testé")
    df["max_glu_serum"] = df["max_glu_serum"].replace("None", "Non testé")

    # Regroupements
    df["admission_type"] = df["admission_type_id"].apply(map_admission)
    df["discharge_disposition"] = df["discharge_disposition_id"].apply(map_discharge)
    df["admission_source"] = df["admission_source_id"].apply(map_source)
    df["medical_specialty"] = df["medical_specialty"].apply(group_specialty)
    df["age"] = df["age"].map({f"[{10 * i}-{10 * (i + 1)})": i for i in range(10)})
    for i in (1, 2, 3):
        df[f"diag_{i}_group"] = df[f"diag_{i}"].apply(group_icd9)
    df = df.drop(columns=["diag_1", "diag_2", "diag_3"])

    # Médicaments rares, cible et variables finales
    df = df.drop(columns=MEDS_RARES + ["diabetesMed"])
    df["target_readmission"] = (df["readmitted"] == "<30").astype(int)
    df = df.drop(
        columns=[
            "readmitted",
            "encounter_id",
            "patient_nbr",
            "admission_type_id",
            "discharge_disposition_id",
            "admission_source_id",
        ]
    ).reset_index(drop=True)
    assert df.isna().sum().sum() == 0
    assert round(df["target_readmission"].mean(), 4) == 0.0898

    # Découpage 80 % / 20 %, stratifié sur la cible
    y = df["target_readmission"].values
    X = df.drop(columns=["target_readmission"])
    x_train, x_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RS
    )
    return x_train, x_test, y_train, y_test


def make_prep(X):
    """Construit le préprocesseur : one-hot pour les variables catégorielles, standardisation pour les numériques."""
    cats = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    nums = [c for c in X.columns if c not in cats]
    return ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cats),
            ("num", StandardScaler(), nums),
        ]
    )


def train_model(x_train, y_train, n_estimators=600, learning_rate=0.02, max_depth=3):
    """Entraîne le XGBoost réglé (600 arbres) dans un Pipeline préprocesseur + modèle."""
    # Rapport négatifs / positifs, pour compenser le déséquilibre des classes
    spw = float((y_train == 0).sum() / (y_train == 1).sum())
    model = Pipeline(
        [
            ("prep", make_prep(x_train)),
            (
                "clf",
                XGBClassifier(
                    n_estimators=n_estimators,
                    learning_rate=learning_rate,
                    max_depth=max_depth,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    scale_pos_weight=spw,
                    random_state=RS,
                    n_jobs=-1,
                    eval_metric="logloss",
                ),
            ),
        ]
    )
    model.fit(x_train, y_train)
    return model


def top10(y_true, scores, frac=0.10):
    """Taux de réadmission réel parmi les 10 % de patients ayant les scores les plus élevés."""
    n = int(math.ceil(frac * len(scores)))
    ordre = np.argsort(-np.asarray(scores), kind="stable")[:n]
    return float(np.asarray(y_true)[ordre].mean())


def evaluate_model(model, x_test, y_test):
    """Évalue le modèle sur le jeu de test : ROC-AUC, PR-AUC, précision du top 10 % et accuracy (seuil 0,5)."""
    scores = model.predict_proba(x_test)[:, 1]
    resultats = {
        "roc_auc": roc_auc_score(y_test, scores),
        "pr_auc": average_precision_score(y_test, scores),
        "top10": top10(y_test, scores),
        "accuracy": accuracy_score(y_test, (scores >= 0.5).astype(int)),
    }
    print(f"ROC-AUC : {resultats['roc_auc']:.3f}")
    print(f"PR-AUC : {resultats['pr_auc']:.3f}")
    print(f"Précision top 10 % : {resultats['top10'] * 100:.1f} %")
    print(f"Accuracy (seuil 0,5) : {resultats['accuracy']:.3f}")
    return resultats


def save_model(model, model_path="model.joblib"):
    """Sauvegarde le modèle entraîné (préprocesseur inclus) avec joblib."""
    joblib.dump(model, model_path)
    print(f"Model saved to {model_path}")


def load_model(model_path="model.joblib"):
    """Charge un modèle sauvegardé avec joblib."""
    model = joblib.load(model_path)
    print(f"Model loaded from {model_path}")
    return model


def predict(features, model_path="model.joblib"):
    """Charge le modèle sauvegardé et retourne le score de risque de réadmission (entre 0 et 1) de chaque patient."""
    model = load_model(model_path)
    return model.predict_proba(features)[:, 1]


def predict_one(model, features):
    """Retourne le score de risque (entre 0 et 1) d'un seul patient."""
    data = pd.DataFrame([features])[list(model.feature_names_in_)]
    return float(model.predict_proba(data)[0, 1])


def git_commit():
    """Retourne le hash court du commit Git courant."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        return out.stdout.strip()
    except Exception:
        return "inconnu"


def log_training(model, x_train, y_train, params, run_name=None):
    """Ouvre un run MLflow, enregistre paramètres, tags et modèle, retourne le run_id."""
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params(
            {
                **params,
                "test_size": 0.2,
                "random_state": RS,
                "n_train": len(x_train),
                "n_features": x_train.shape[1],
            }
        )
        mlflow.set_tags(
            {
                "author": "Ikram Soula",
                "model": "XGBoost",
                "git_commit": git_commit(),
            }
        )
        mlflow.sklearn.log_model(
            model,
            name="model",
            input_example=x_train.head(3),
            skops_trusted_types=[
                "xgboost.core.Booster",
                "xgboost.sklearn.XGBClassifier",
            ],
        )
        return run.info.run_id


def log_evaluation(model, x_test, y_test, run_id):
    """Rouvre le run d'entraînement, enregistre les métriques et la courbe ROC."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve

    resultats = evaluate_model(model, x_test, y_test)
    scores = model.predict_proba(x_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, scores)
    with mlflow.start_run(run_id=run_id):
        mlflow.log_metrics({k: float(v) for k, v in resultats.items()})
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "roc_curve.png")
            plt.figure()
            plt.plot(fpr, tpr, label="modèle")
            plt.plot([0, 1], [0, 1], "--", label="hasard")
            plt.xlabel("Taux de faux positifs")
            plt.ylabel("Taux de vrais positifs")
            plt.legend()
            plt.savefig(path)
            plt.close()
            mlflow.log_artifact(path)
    return resultats
