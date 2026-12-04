"""API REST de prédiction de la réadmission."""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from model_pipeline import load_model, predict_one

MODEL_PATH = "model.joblib"
app = FastAPI(title="API Readmission")
model = load_model(MODEL_PATH)


class Patient(BaseModel):
    race: str
    gender: str
    age: int = Field(ge=0, le=9, description="Tranche d'age de 0 a 9")
    time_in_hospital: int = Field(ge=1, le=14)
    medical_specialty: str
    num_lab_procedures: int = Field(ge=0)
    num_procedures: int = Field(ge=0)
    num_medications: int = Field(ge=0)
    number_outpatient: int = Field(ge=0)
    number_emergency: int = Field(ge=0)
    number_inpatient: int = Field(ge=0)
    number_diagnoses: int = Field(ge=1)
    max_glu_serum: str
    A1Cresult: str
    metformin: str
    repaglinide: str
    nateglinide: str
    glimepiride: str
    glipizide: str
    glyburide: str
    pioglitazone: str
    rosiglitazone: str
    acarbose: str
    insulin: str
    glyburide_metformin: str = Field(alias="glyburide-metformin")
    change: str
    total_visits: int = Field(ge=0)
    nb_meds_used: int = Field(ge=0)
    nb_med_changes: int = Field(ge=0)
    admission_type: str
    discharge_disposition: str
    admission_source: str
    diag_1_group: str
    diag_2_group: str
    diag_3_group: str


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}


@app.post("/predict")
def predict_route(patient: Patient):
    try:
        score = predict_one(model, patient.model_dump(by_alias=True))
    except Exception as error:
        raise HTTPException(status_code=500, detail=str(error))
    return {"prediction": int(score >= 0.5), "risk_score": round(score, 4)}
