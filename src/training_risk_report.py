import pandas as pd
import numpy as np
import os

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score

# ----------------------------
# Load core tables (already uploaded)
# ----------------------------
students = pd.read_csv("students.csv")
sessions = pd.read_csv("user_sessions.csv")
progress = pd.read_csv("student_progress.csv")
ach      = pd.read_csv("student_achievements.csv")

def to_dt(x):
    return pd.to_datetime(x, errors="coerce", utc=True)

# Parse timestamps
students["created_at"] = to_dt(students["created_at"])
students["enrollment_date"] = to_dt(students["enrollment_date"])

sessions["login_time"] = to_dt(sessions["login_time"])
sessions["created_at"] = to_dt(sessions["created_at"])

for c in ["created_at","started_at","completed_at","updated_at"]:
    progress[c] = to_dt(progress[c])

ach["earned_at"] = to_dt(ach["earned_at"])
ach["created_at"] = to_dt(ach["created_at"])

# ----------------------------
# 1) Infer training_start per student
# training_start = earliest started_at else earliest created_at in student_progress
# ----------------------------
progress["train_t"] = progress["started_at"].fillna(progress["created_at"])
train_start = progress.groupby("student_id")["train_t"].min().rename("training_start").reset_index()

# Only students with a training_start (they started training)
st2 = students.merge(train_start, on="student_id", how="inner")

# Determine max observable time in logs (to ensure label window exists)
max_obs = max(
    sessions["login_time"].max(),
    progress[["created_at","started_at","updated_at"]].max().max(),
    ach["earned_at"].max()
)

# Need at least 21 days after training_start to label dropout-after-week2
st2 = st2[st2["training_start"].notna() & (st2["training_start"] <= max_obs - pd.Timedelta(days=21))].copy()

# ----------------------------
# 2) Build engagement helper: any activity in a window
# Engagement sources: sessions OR progress OR achievements
# ----------------------------
def window_filter(df, tcol, start_col, day_start, day_end):
    # window: [start+day_start, start+day_end)
    start = df[start_col] + pd.Timedelta(days=day_start)
    end   = df[start_col] + pd.Timedelta(days=day_end)
    return df[(df[tcol] >= start) & (df[tcol] < end)]

# ----------------------------
# 3) Label: dropout_after_week2
# Feature window: days 0-14
# Label window:  days 15-21 (next 7 days)
# dropout=1 if NO engagement in days 15-21
# ----------------------------
label_start = 15
label_end   = 21

# Sessions in label window
sess_lab = sessions.merge(st2[["student_id","training_start"]], on="student_id", how="inner")
sess_lab["t"] = sess_lab["login_time"].fillna(sess_lab["created_at"])
sess_lab = window_filter(sess_lab, "t", "training_start", label_start, label_end)
sess_any = sess_lab.groupby("student_id").size().rename("sess_any_label").reset_index()

# Progress in label window
prog_lab = progress.merge(st2[["student_id","training_start"]], on="student_id", how="inner")
prog_lab = window_filter(prog_lab, "train_t", "training_start", label_start, label_end)
prog_any = prog_lab.groupby("student_id").size().rename("prog_any_label").reset_index()

# Achievements in label window
ach_lab = ach.merge(st2[["student_id","training_start"]], on="student_id", how="inner")
ach_lab = window_filter(ach_lab, "earned_at", "training_start", label_start, label_end)
ach_any = ach_lab.groupby("student_id").size().rename("ach_any_label").reset_index()

lab = st2[["student_id"]].merge(sess_any, on="student_id", how="left") \
                        .merge(prog_any, on="student_id", how="left") \
                        .merge(ach_any, on="student_id", how="left")

lab[["sess_any_label","prog_any_label","ach_any_label"]] = lab[["sess_any_label","prog_any_label","ach_any_label"]].fillna(0)
lab["engaged_label_window"] = (lab["sess_any_label"]>0) | (lab["prog_any_label"]>0) | (lab["ach_any_label"]>0)
lab["dropout_train_wk1_2"] = (~lab["engaged_label_window"]).astype(int)

# ----------------------------
# 4) Feature engineering window: days 0-14 (Week 1-2)
# ----------------------------
feat_start = 0
feat_end   = 14

def mode_or_unknown(s):
    m = s.mode()
    return m.iloc[0] if len(m) else "unknown"

# ---- 4A) Progress velocity features (student_progress)
prog_feat = progress.merge(st2[["student_id","training_start"]], on="student_id", how="inner")
prog_feat = window_filter(prog_feat, "train_t", "training_start", feat_start, feat_end)

# Completed modules per day proxy: count distinct completed module_id / 14
prog_completed = prog_feat[prog_feat["status"]=="completed"].copy()
prog_agg = prog_feat.groupby("student_id").agg(
    progress_rows_14d=("progress_id","count"),
    modules_touched_14d=("module_id", "nunique"),
    lessons_touched_14d=("lesson_id", "nunique"),
    completion_mean_14d=("completion_percentage","mean"),
    completion_max_14d=("completion_percentage","max"),
    time_spent_sum_14d=("time_spent_minutes","sum"),
    attempts_sum_14d=("attempts_count","sum"),
    completed_cnt_14d=("status", lambda x: (x=="completed").sum()),
    skipped_cnt_14d=("status", lambda x: (x=="skipped").sum()),
    in_progress_cnt_14d=("status", lambda x: (x=="in_progress").sum()),
).reset_index()

mods_completed = prog_completed.groupby("student_id")["module_id"].nunique().rename("modules_completed_14d").reset_index()
prog_agg = prog_agg.merge(mods_completed, on="student_id", how="left")
prog_agg["modules_completed_14d"] = prog_agg["modules_completed_14d"].fillna(0)
prog_agg["modules_per_day"] = prog_agg["modules_completed_14d"] / 14.0

# ---- 4B) Session quality features (user_sessions)
sess_feat = sessions.merge(st2[["student_id","training_start"]], on="student_id", how="inner")
sess_feat["t"] = sess_feat["login_time"].fillna(sess_feat["created_at"])
sess_feat = window_filter(sess_feat, "t", "training_start", feat_start, feat_end)

# compute gaps between sessions
sess_feat = sess_feat.sort_values(["student_id","t"])
sess_feat["prev_t"] = sess_feat.groupby("student_id")["t"].shift(1)
sess_feat["gap_hours"] = (sess_feat["t"] - sess_feat["prev_t"]).dt.total_seconds() / 3600.0

# late night: 22:00–05:59
sess_feat["hour"] = sess_feat["t"].dt.hour
sess_feat["late_night"] = ((sess_feat["hour"] >= 22) | (sess_feat["hour"] <= 5)).astype(int)

# short sessions: <5 mins
sess_feat["short_session"] = (sess_feat["duration_minutes"] < 5).astype(int)

sess_agg = sess_feat.groupby("student_id").agg(
    sessions_14d=("session_id","count"),
    avg_session_mins=("duration_minutes","mean"),
    sum_session_mins=("duration_minutes","sum"),
    avg_gap_hours=("gap_hours","mean"),
    max_gap_hours=("gap_hours","max"),
    late_night_ratio=("late_night","mean"),
    short_session_ratio=("short_session","mean"),
    pages_sum_14d=("pages_viewed","sum"),
    lessons_sum_14d=("lessons_accessed","sum"),
    quizzes_sum_14d=("quizzes_attempted","sum"),
    device_type_mode=("device_type", mode_or_unknown),
    device_os_mode=("device_os", mode_or_unknown),
).reset_index()

# ---- 4C) Motivation signals (student_achievements)
ach_feat = ach.merge(st2[["student_id","training_start"]], on="student_id", how="inner")
ach_feat = window_filter(ach_feat, "earned_at", "training_start", feat_start, feat_end)

ach_agg = ach_feat.groupby("student_id").agg(
    achievements_14d=("record_id","count"),
    points_awarded_14d=("points_awarded","sum"),
    streak_milestones_14d=("trigger_source", lambda x: (x=="streak_milestone").sum()),
    module_completes_14d=("trigger_source", lambda x: (x=="module_complete").sum()),
    lesson_completes_14d=("trigger_source", lambda x: (x=="lesson_complete").sum()),
    quiz_pass_14d=("trigger_source", lambda x: (x=="quiz_pass").sum()),
).reset_index()

# ---- 4D) OPTIONAL: Quiz struggle if quiz_attempts.csv exists
quiz_agg = None
if os.path.exists("quiz_attempts.csv"):
    quiz = pd.read_csv("quiz_attempts.csv")
    # expected columns (adapt if yours differ)
    # student_id, attempted_at, score, passed (0/1)
    quiz["attempted_at"] = to_dt(quiz["attempted_at"])
    quiz = quiz.merge(st2[["student_id","training_start"]], on="student_id", how="inner")
    quiz = window_filter(quiz, "attempted_at", "training_start", feat_start, feat_end)

    quiz_agg = quiz.groupby("student_id").agg(
        quiz_attempts_14d=("score","count"),
        avg_quiz_score_14d=("score","mean"),
        low_score_attempts_14d=("score", lambda s: (s < 40).sum()),  # threshold adjustable
        fail_attempts_14d=("passed", lambda s: (s==0).sum() if "passed" in quiz.columns else 0),
        repeat_quiz_attempts_14d=("quiz_id", lambda s: s.value_counts().gt(1).sum() if "quiz_id" in quiz.columns else 0),
    ).reset_index()

# ----------------------------
# 5) Assemble training dataset
# ----------------------------
base_cols = [
    "student_id","age","grade","current_level","device_access",
    "preferred_language","school_id","section","login_streak",
    "onboarding_completed","total_points"
]

dataset = st2[base_cols].merge(prog_agg, on="student_id", how="left") \
                       .merge(sess_agg, on="student_id", how="left") \
                       .merge(ach_agg,  on="student_id", how="left") \
                       .merge(lab[["student_id","dropout_train_wk1_2"]], on="student_id", how="left")

if quiz_agg is not None:
    dataset = dataset.merge(quiz_agg, on="student_id", how="left")

# fill missing
dataset["onboarding_completed"] = dataset["onboarding_completed"].fillna(False).astype(int)

num_cols = dataset.select_dtypes(include=[np.number]).columns.tolist()
for c in num_cols:
    dataset[c] = dataset[c].fillna(0)

cat_cols = [c for c in dataset.columns if dataset[c].dtype=="object"]
for c in cat_cols:
    dataset[c] = dataset[c].fillna("unknown")

# ----------------------------
# 6) Train baseline model + score
# ----------------------------
X = dataset.drop(columns=["student_id","dropout_train_wk1_2"])
y = dataset["dropout_train_wk1_2"]

cat_cols = [c for c in X.columns if X[c].dtype=="object"]
num_cols = [c for c in X.columns if c not in cat_cols]

preprocess = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ("num", "passthrough", num_cols),
])

model = Pipeline([
    ("preprocess", preprocess),
    ("clf", LogisticRegression(max_iter=2000, class_weight="balanced"))
])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
model.fit(X_train, y_train)

proba = model.predict_proba(X_test)[:,1]
print("Stage2 ROC-AUC:", roc_auc_score(y_test, proba))
print("Stage2 PR-AUC:", average_precision_score(y_test, proba))

# score all
scores_all = model.predict_proba(X)[:,1]
out = pd.DataFrame({
    "student_id": dataset["student_id"],
    "train_wk1_2_dropout_risk": scores_all,
    "risk_band": pd.cut(scores_all, bins=[-0.01,0.4,0.7,1.0], labels=["low","medium","high"]).astype(str),
    "label_dropout_train_wk1_2": y
})

out.to_csv("training_week1_2_risk_scores.csv", index=False)
print("Saved training_week1_2_risk_scores.csv")