import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score

# -----------------------------
# 1) Load CSVs
# -----------------------------
students = pd.read_csv("students.csv")
sessions = pd.read_csv("user_sessions.csv")
progress  = pd.read_csv("student_progress.csv")
ach       = pd.read_csv("student_achievements.csv")

# -----------------------------
# 2) Parse timestamps
# -----------------------------
def to_dt(s): 
    return pd.to_datetime(s, errors="coerce", utc=True)

# students
students["created_at"] = to_dt(students["created_at"])
students["enrollment_date"] = to_dt(students["enrollment_date"])

# sessions
sessions["login_time"] = to_dt(sessions["login_time"])
sessions["created_at"] = to_dt(sessions["created_at"])

# progress
for c in ["created_at", "started_at", "completed_at", "updated_at"]:
    progress[c] = to_dt(progress[c])

# achievements
ach["earned_at"] = to_dt(ach["earned_at"])
ach["created_at"] = to_dt(ach["created_at"])

# -----------------------------
# 3) Mobilisation start date
# -----------------------------
students["mob_start"] = students["enrollment_date"].fillna(students["created_at"])

# Optional: ensure we can observe at least 14 days after mob_start
max_obs = max(
    sessions["login_time"].max(),
    progress[["created_at","started_at","updated_at"]].max().max(),
    ach["earned_at"].max()
)

eligible = students[
    students["mob_start"].notna() &
    (students["mob_start"] <= max_obs - pd.Timedelta(days=14))
].copy()

# -----------------------------
# 4) Build label: dropout_mob_14d
# Engagement = (session OR started_progress OR achievement) within 14 days
# -----------------------------
WINDOW_LABEL = pd.Timedelta(days=14)

# Sessions within 14d
sess14 = sessions.merge(eligible[["student_id","mob_start"]], on="student_id", how="inner")
sess14["t"] = sess14["login_time"].fillna(sess14["created_at"])
sess14 = sess14[(sess14["t"] >= sess14["mob_start"]) & (sess14["t"] < sess14["mob_start"] + WINDOW_LABEL)]
sess_cnt_14 = sess14.groupby("student_id").size().rename("sess_cnt_14").reset_index()

# Progress started within 14d
prog14 = progress.merge(eligible[["student_id","mob_start"]], on="student_id", how="inner")
prog14["t"] = prog14["started_at"].fillna(prog14["created_at"])
prog14 = prog14[(prog14["t"] >= prog14["mob_start"]) & (prog14["t"] < prog14["mob_start"] + WINDOW_LABEL)]
prog14["started_flag"] = prog14["started_at"].notna() | prog14["status"].isin(["in_progress","completed","skipped"])
started_prog_14 = prog14.groupby("student_id")["started_flag"].max().rename("started_prog_14").reset_index()

# Achievements within 14d
ach14 = ach.merge(eligible[["student_id","mob_start"]], on="student_id", how="inner")
ach14 = ach14[(ach14["earned_at"] >= ach14["mob_start"]) & (ach14["earned_at"] < ach14["mob_start"] + WINDOW_LABEL)]
ach_cnt_14 = ach14.groupby("student_id").size().rename("ach_cnt_14").reset_index()

labels = eligible[["student_id"]].merge(sess_cnt_14, on="student_id", how="left") \
                               .merge(started_prog_14, on="student_id", how="left") \
                               .merge(ach_cnt_14, on="student_id", how="left")

labels["sess_cnt_14"] = labels["sess_cnt_14"].fillna(0)
labels["ach_cnt_14"]  = labels["ach_cnt_14"].fillna(0)
labels["started_prog_14"] = labels["started_prog_14"].fillna(False)

labels["engaged_14"] = (labels["sess_cnt_14"] > 0) | (labels["ach_cnt_14"] > 0) | (labels["started_prog_14"])
labels["dropout_mob_14d"] = (~labels["engaged_14"]).astype(int)

# -----------------------------
# 5) Build early-warning features (first 2 days after mob_start)
# -----------------------------
WINDOW_FEAT = pd.Timedelta(days=2)

# Sessions 0-2d aggregates
sess2 = sessions.merge(eligible[["student_id","mob_start"]], on="student_id", how="inner")
sess2["t"] = sess2["login_time"].fillna(sess2["created_at"])
sess2 = sess2[(sess2["t"] >= sess2["mob_start"]) & (sess2["t"] < sess2["mob_start"] + WINDOW_FEAT)]

agg_sess2 = sess2.groupby("student_id").agg(
    sess_cnt_2d=("session_id","count"),
    dur_sum_2d=("duration_minutes","sum"),
    pages_sum_2d=("pages_viewed","sum"),
    lessons_sum_2d=("lessons_accessed","sum"),
    quizzes_sum_2d=("quizzes_attempted","sum"),
    device_type_mode=("device_type", lambda x: x.mode().iloc[0] if len(x.mode()) else "unknown"),
    device_os_mode=("device_os", lambda x: x.mode().iloc[0] if len(x.mode()) else "unknown"),
    browser_mode=("browser", lambda x: x.mode().iloc[0] if len(x.mode()) else "unknown"),
    region_mode=("region_code", lambda x: x.mode().iloc[0] if len(x.mode()) else "unknown")
).reset_index()

# Progress 0-2d aggregates
prog2 = progress.merge(eligible[["student_id","mob_start"]], on="student_id", how="inner")
prog2 = prog2[(prog2["created_at"] >= prog2["mob_start"]) & (prog2["created_at"] < prog2["mob_start"] + WINDOW_FEAT)]

agg_prog2 = prog2.groupby("student_id").agg(
    prog_rows_2d=("progress_id","count"),
    completion_mean_2d=("completion_percentage","mean"),
    time_spent_sum_2d=("time_spent_minutes","sum"),
    skipped_cnt_2d=("status", lambda x: (x=="skipped").sum()),
    in_progress_cnt_2d=("status", lambda x: (x=="in_progress").sum()),
    completed_cnt_2d=("status", lambda x: (x=="completed").sum()),
    not_started_cnt_2d=("status", lambda x: (x=="not_started").sum())
).reset_index()

# Achievements 0-2d aggregates
ach2 = ach.merge(eligible[["student_id","mob_start"]], on="student_id", how="inner")
ach2 = ach2[(ach2["earned_at"] >= ach2["mob_start"]) & (ach2["earned_at"] < ach2["mob_start"] + WINDOW_FEAT)]

agg_ach2 = ach2.groupby("student_id").agg(
    ach_cnt_2d=("record_id","count"),
    ach_points_2d=("points_awarded","sum"),
    trigger_mode=("trigger_source", lambda x: x.mode().iloc[0] if len(x.mode()) else "unknown"),
    shared_sum_2d=("shared_count","sum")
).reset_index()

# Base student features
base = eligible[[
    "student_id","age","grade","current_level","device_access",
    "preferred_language","school_id","section","login_streak","onboarding_completed","total_points"
]].copy()

# Merge features + label
feat = base.merge(agg_sess2, on="student_id", how="left") \
          .merge(agg_prog2, on="student_id", how="left") \
          .merge(agg_ach2, on="student_id", how="left") \
          .merge(labels[["student_id","dropout_mob_14d"]], on="student_id", how="left")

# Fill missing numeric with 0, categorical with 'unknown'
num_cols = feat.select_dtypes(include=[np.number]).columns.tolist()
for c in num_cols:
    feat[c] = feat[c].fillna(0)

cat_cols = [c for c in feat.columns if feat[c].dtype == "object"]
for c in cat_cols:
    feat[c] = feat[c].fillna("unknown")

# -----------------------------
# 6) Train model (Logistic Regression baseline)
# -----------------------------
X = feat.drop(columns=["dropout_mob_14d", "student_id"])  # remove ID to avoid leakage
y = feat["dropout_mob_14d"]

cat_cols = [c for c in X.columns if X[c].dtype == "object"]
num_cols = [c for c in X.columns if c not in cat_cols]

preprocess = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ("num", "passthrough", num_cols),
    ]
)

model = Pipeline(
    steps=[
        ("preprocess", preprocess),
        ("clf", LogisticRegression(max_iter=2000, class_weight="balanced"))
    ]
)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

model.fit(X_train, y_train)
proba = model.predict_proba(X_test)[:, 1]

roc = roc_auc_score(y_test, proba)
pr  = average_precision_score(y_test, proba)

print("ROC-AUC:", roc)
print("PR-AUC:", pr)

# -----------------------------
# 7) Score all students + export
# -----------------------------
all_scores = model.predict_proba(X)[:, 1]

risk_band = pd.cut(
    all_scores, bins=[-0.01, 0.4, 0.7, 1.0],
    labels=["low","medium","high"]
)

out = pd.DataFrame({
    "student_id": feat["student_id"],
    "mob_dropout_risk_14d": all_scores,
    "risk_band": risk_band.astype(str),
    "label_dropout_mob_14d": y
})

out.to_csv("mobilisation_risk_scores.csv", index=False)
print("Saved mobilisation_risk_scores.csv")