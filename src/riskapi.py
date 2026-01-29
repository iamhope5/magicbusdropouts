from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd
import os

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = r"C:\Users\ASingh\Documents\hack4hope_tnm\data_set\generated_data"
MOB_FILE = os.path.join(BASE_DIR, "mobilisation_risk_scores.csv")
TRN_FILE = os.path.join(BASE_DIR, "training_week1_2_risk_scores.csv")
PRE_FILE = os.path.join(BASE_DIR, "preplacement_risk_scores.csv")

def load_csv(path):
    if os.path.exists(path):
        return pd.read_csv(path)
    return pd.DataFrame()

mob_scores = load_csv(MOB_FILE)
trn_scores = load_csv(TRN_FILE)
pre_scores = load_csv(PRE_FILE)

def summary_df(df):
    return {
        "total": int(len(df)),
        "by_band": df["risk_band"].value_counts().to_dict() if not df.empty else {}
    }

def students_df(df, score_col, risk_band=None, limit=500):
    if df.empty:
        return []
    res = df
    if risk_band:
        res = res[res["risk_band"] == risk_band]
    res = res.sort_values(score_col, ascending=False).head(limit)
    return res.to_dict(orient="records")

def student_row(df, student_id):
    if df.empty:
        return None
    row = df[df["student_id"] == student_id]
    if row.empty:
        return None
    return row.iloc[0].to_dict()

# -----------------------------
# Backward compatible Stage-1 endpoints
# -----------------------------
@app.get("/risk/summary")
def risk_summary():
    if mob_scores.empty:
        return {"error": f"missing file: {MOB_FILE}"}
    return summary_df(mob_scores)

@app.get("/risk/students")
def risk_students(risk_band: str | None = None, limit: int = 500):
    if mob_scores.empty:
        return {"error": f"missing file: {MOB_FILE}"}
    return students_df(mob_scores, "mob_dropout_risk_14d", risk_band=risk_band, limit=limit)

# -----------------------------
# NEW: Stage specific endpoints
# -----------------------------
@app.get("/risk/mobilisation/summary")
def mob_summary():
    if mob_scores.empty:
        return {"error": f"missing file: {MOB_FILE}"}
    return summary_df(mob_scores)

@app.get("/risk/mobilisation/students")
def mob_students(risk_band: str | None = None, limit: int = 500):
    if mob_scores.empty:
        return {"error": f"missing file: {MOB_FILE}"}
    return students_df(mob_scores, "mob_dropout_risk_14d", risk_band=risk_band, limit=limit)

@app.get("/risk/mobilisation/student/{student_id}")
def mob_student(student_id: int):
    if mob_scores.empty:
        return {"error": f"missing file: {MOB_FILE}"}
    row = student_row(mob_scores, student_id)
    return row if row else {"error": "not_found"}

@app.get("/risk/training/summary")
def trn_summary():
    if trn_scores.empty:
        return {"error": f"missing file: {TRN_FILE}"}
    return summary_df(trn_scores)

@app.get("/risk/training/students")
def trn_students(risk_band: str | None = None, limit: int = 500):
    if trn_scores.empty:
        return {"error": f"missing file: {TRN_FILE}"}
    return students_df(trn_scores, "train_wk1_2_dropout_risk", risk_band=risk_band, limit=limit)

@app.get("/risk/training/student/{student_id}")
def trn_student(student_id: int):
    if trn_scores.empty:
        return {"error": f"missing file: {TRN_FILE}"}
    row = student_row(trn_scores, student_id)
    return row if row else {"error": "not_found"}

# ---- Stage 3: Pre-placement Risk
# ----
@app.get("/risk/preplacement/summary")
def pre_summary():
    if pre_scores.empty:
        return {"error": f"missing file: {PRE_FILE}"}
    return summary_df(pre_scores)

@app.get("/risk/preplacement/students")
def pre_students(risk_band: str | None = None, limit: int = 500):
    if pre_scores.empty:
        return {"error": f"missing file: {PRE_FILE}"}
    return students_df(pre_scores, "preplacement_dropout_risk", risk_band=risk_band, limit=limit)

@app.get("/risk/preplacement/student/{student_id}")
def pre_student(student_id: int):
    if pre_scores.empty:
        return {"error": f"missing file: {PRE_FILE}"}
    row = student_row(pre_scores, student_id)
    return row if row else {"error": "not_found"}

# -----------------------------
# NEW: merged student view (for StudentDetail)
# -----------------------------
@app.get("/risk/student/{student_id}")
def merged_student(student_id: int):
    mob = student_row(mob_scores, student_id) if not mob_scores.empty else None
    trn = student_row(trn_scores, student_id) if not trn_scores.empty else None
    pre = student_row(pre_scores, student_id) if not pre_scores.empty else None

    if not mob and not trn and not pre:
        return {"error": "not_found"}

    return {
        "student_id": student_id,
        "mobilisation": mob,
        "training": trn,
        "preplacement": pre
    }