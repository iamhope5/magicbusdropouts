"""
Stage 2: Training Week 1–2 Dropout Risk Assessment
Goal: Detect early training friction (most common dropout point)

Features:
1. Progress velocity: modules completed per day (student_progress)
2. Assessment struggle: quiz attempts with low scores or repeated failures
3. Session quality: average session gap, late-night usage, short sessions
4. Motivation signals: achievements/challenges completion
"""

import os
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, confusion_matrix

# =========================
# CONFIG
# =========================
DATA_DIR = r"C:\Users\ASingh\Documents\hack4hope_tnm\data_set\tables"
OUT_DIR = os.path.join(DATA_DIR, "generated_data")
os.makedirs(OUT_DIR, exist_ok=True)

STUDENTS_CSV = os.path.join(DATA_DIR, "students.csv")
SESSIONS_CSV = os.path.join(DATA_DIR, "user_sessions.csv")
PROGRESS_CSV = os.path.join(DATA_DIR, "student_progress.csv")
ACH_CSV = os.path.join(DATA_DIR, "student_achievements.csv")
QUIZ_ATT_CSV = os.path.join(DATA_DIR, "quiz_attempts.csv")
QUIZZES_CSV = os.path.join(DATA_DIR, "quizzes.csv")
CHALLENGES_CSV = os.path.join(DATA_DIR, "daily_challenges.csv")
SCENARIO_RESP_CSV = os.path.join(DATA_DIR, "scenario_responses.csv")

FEATURE_DAYS = 14  # Week 1-2
LABEL_START = 15   # Week 3 start
LABEL_END = 21     # Week 3 end (exclusive)
RISK_BINS = [-0.01, 0.40, 0.70, 1.0]
RISK_LABELS = ["low", "medium", "high"]

# =========================
# HELPERS
# =========================
def to_dt(s):
    """Parse datetime safely with UTC awareness"""
    return pd.to_datetime(s, errors="coerce", utc=True)

def mode_or_unknown(series):
    """Return mode or 'unknown' if empty"""
    m = series.mode()
    return m.iloc[0] if len(m) > 0 else "unknown"

def window_mask(ts, start, day_start, day_end):
    """Create mask for time window relative to start date"""
    return (ts >= start + pd.Timedelta(days=day_start)) & \
           (ts < start + pd.Timedelta(days=day_end))

# =========================
# LOAD DATA
# =========================
print("[Loading data...]")
students = pd.read_csv(STUDENTS_CSV, low_memory=False)
sessions = pd.read_csv(SESSIONS_CSV, low_memory=False) if os.path.exists(SESSIONS_CSV) else pd.DataFrame()
progress = pd.read_csv(PROGRESS_CSV, low_memory=False)
ach = pd.read_csv(ACH_CSV, low_memory=False)
quiz_att = pd.read_csv(QUIZ_ATT_CSV, low_memory=False)
quizzes = pd.read_csv(QUIZZES_CSV, low_memory=False) if os.path.exists(QUIZZES_CSV) else None
challenges = pd.read_csv(CHALLENGES_CSV, low_memory=False) if os.path.exists(CHALLENGES_CSV) else pd.DataFrame()
scenario_resp = pd.read_csv(SCENARIO_RESP_CSV, low_memory=False) if os.path.exists(SCENARIO_RESP_CSV) else pd.DataFrame()

# =========================
# PARSE TIMESTAMPS
# =========================
print("[Parsing timestamps...]")
students["created_at"] = to_dt(students.get("created_at"))
students["enrollment_date"] = to_dt(students.get("enrollment_date"))

if not sessions.empty:
    sessions["login_time"] = to_dt(sessions.get("login_time"))
    sessions["created_at"] = to_dt(sessions.get("created_at"))
    sessions["t"] = sessions["login_time"].fillna(sessions["created_at"])

for c in ["created_at", "started_at", "completed_at", "updated_at"]:
    if c in progress.columns:
        progress[c] = to_dt(progress[c])
progress["train_t"] = progress["started_at"].fillna(progress["created_at"])

ach["earned_at"] = to_dt(ach.get("earned_at"))
ach["created_at"] = to_dt(ach.get("created_at"))

quiz_att["created_at"] = to_dt(quiz_att.get("created_at"))
quiz_att["started_at"] = to_dt(quiz_att.get("started_at"))
quiz_att["completed_at"] = to_dt(quiz_att.get("completed_at"))
quiz_att["attempt_t"] = quiz_att["started_at"].fillna(quiz_att["created_at"]).fillna(quiz_att["completed_at"])

if not scenario_resp.empty:
    if "created_at" in scenario_resp.columns:
        scenario_resp["created_at"] = to_dt(scenario_resp["created_at"])
    scenario_resp["resp_t"] = scenario_resp.get("created_at", pd.Series(pd.NaT))

# =========================
# INFER TRAINING START
# =========================
print("[Inferring training start date...]")
train_start = progress.groupby("student_id")["train_t"].min().rename("training_start").reset_index()
st2 = students.merge(train_start, on="student_id", how="inner")

# Max observable time for labeling
max_obs = progress["train_t"].max()
if not sessions.empty:
    max_obs = max(max_obs, sessions["t"].max())
if not ach.empty:
    max_obs = max(max_obs, ach["earned_at"].max())
max_obs = max(max_obs, quiz_att["attempt_t"].max())

# Only keep students with enough observation window
st2 = st2[
    st2["training_start"].notna() &
    (st2["training_start"] <= max_obs - pd.Timedelta(days=LABEL_END))
].copy()

print(f"  Students with training data: {len(st2)}")

# =========================
# LABEL: Dropout after Week 2 (no activity in Week 3: Days 15-21)
# =========================
print("[Creating labels...]")

# Activity in Week 3 (Day 15-21)
engagement_sources = []

# Sessions
if not sessions.empty:
    sess_lab = sessions.merge(st2[["student_id", "training_start"]], on="student_id", how="inner")
    sess_lab = sess_lab[window_mask(sess_lab["t"], sess_lab["training_start"], LABEL_START, LABEL_END)]
    if len(sess_lab) > 0:
        engagement_sources.append(sess_lab[["student_id"]].drop_duplicates().assign(source="session"))

# Progress
prog_lab = progress.merge(st2[["student_id", "training_start"]], on="student_id", how="inner")
prog_lab = prog_lab[window_mask(prog_lab["train_t"], prog_lab["training_start"], LABEL_START, LABEL_END)]
if len(prog_lab) > 0:
    engagement_sources.append(prog_lab[["student_id"]].drop_duplicates().assign(source="progress"))

# Achievements
ach_lab = ach.merge(st2[["student_id", "training_start"]], on="student_id", how="inner")
ach_lab = ach_lab[window_mask(ach_lab["earned_at"], ach_lab["training_start"], LABEL_START, LABEL_END)]
if len(ach_lab) > 0:
    engagement_sources.append(ach_lab[["student_id"]].drop_duplicates().assign(source="achievement"))

# Quiz attempts
quiz_lab = quiz_att.merge(st2[["student_id", "training_start"]], on="student_id", how="inner")
quiz_lab = quiz_lab[window_mask(quiz_lab["attempt_t"], quiz_lab["training_start"], LABEL_START, LABEL_END)]
if len(quiz_lab) > 0:
    engagement_sources.append(quiz_lab[["student_id"]].drop_duplicates().assign(source="quiz"))

# Scenario responses
if not scenario_resp.empty and len(scenario_resp) > 0:
    scen_lab = scenario_resp.merge(st2[["student_id", "training_start"]], on="student_id", how="inner")
    scen_lab = scen_lab[window_mask(scen_lab["resp_t"], scen_lab["training_start"], LABEL_START, LABEL_END)]
    if len(scen_lab) > 0:
        engagement_sources.append(scen_lab[["student_id"]].drop_duplicates().assign(source="scenario"))

# Combine all engagement
if engagement_sources:
    engagement_wk3 = pd.concat(engagement_sources, ignore_index=True)[["student_id"]].drop_duplicates()
    engaged_ids = set(engagement_wk3["student_id"])
else:
    engaged_ids = set()

labels = st2[["student_id"]].copy()
labels["engaged_wk3"] = labels["student_id"].isin(engaged_ids)
labels["dropout_train_wk1_2"] = (~labels["engaged_wk3"]).astype(int)

print(f"  Dropouts: {labels['dropout_train_wk1_2'].sum()}/{len(labels)}")

# =========================
# FEATURES: Week 1-2 (Days 0-14)
# =========================
print("[Engineering features...]")

# ---- 1. PROGRESS VELOCITY ----
prog_feat = progress.merge(st2[["student_id", "training_start"]], on="student_id", how="inner")
prog_feat = prog_feat[window_mask(prog_feat["train_t"], prog_feat["training_start"], 0, FEATURE_DAYS)].copy()

prog_agg = prog_feat.groupby("student_id").agg(
    progress_rows_14d=("progress_id", "count"),
    modules_touched_14d=("module_id", "nunique"),
    lessons_touched_14d=("lesson_id", "nunique"),
    completion_mean_14d=("completion_percentage", "mean"),
    completion_max_14d=("completion_percentage", "max"),
    time_spent_sum_14d=("time_spent_minutes", "sum"),
    attempts_sum_14d=("attempts_count", "sum"),
).reset_index()

# Completed modules count
prog_completed = prog_feat[prog_feat.get("status") == "completed"].copy()
mods_completed = prog_completed.groupby("student_id")["module_id"].nunique().rename("modules_completed_14d").reset_index()
prog_agg = prog_agg.merge(mods_completed, on="student_id", how="left").fillna({"modules_completed_14d": 0})

prog_agg["modules_per_day"] = prog_agg["modules_completed_14d"] / max(FEATURE_DAYS, 1)
prog_agg["time_per_session"] = prog_agg["time_spent_sum_14d"] / prog_agg["progress_rows_14d"].replace(0, 1)
prog_agg["lesson_completion_rate"] = prog_agg["completion_mean_14d"] / 100.0  # as ratio

# Status breakdown
for status in ["completed", "in_progress", "skipped"]:
    count = prog_feat[prog_feat.get("status") == status].groupby("student_id").size().rename(f"{status}_cnt_14d")
    prog_agg = prog_agg.merge(count.reset_index(), on="student_id", how="left").fillna({f"{status}_cnt_14d": 0})

# ---- 2. SESSION QUALITY ----
sess_agg = pd.DataFrame({"student_id": st2["student_id"]})

if not sessions.empty and len(sessions) > 0:
    sess_feat = sessions.merge(st2[["student_id", "training_start"]], on="student_id", how="inner")
    sess_feat = sess_feat[window_mask(sess_feat["t"], sess_feat["training_start"], 0, FEATURE_DAYS)].copy()

    if len(sess_feat) > 0:
        sess_feat = sess_feat.sort_values(["student_id", "t"])
        sess_feat["prev_t"] = sess_feat.groupby("student_id")["t"].shift(1)
        sess_feat["gap_hours"] = (sess_feat["t"] - sess_feat["prev_t"]).dt.total_seconds() / 3600.0

        sess_feat["hour"] = sess_feat["t"].dt.hour
        sess_feat["late_night"] = ((sess_feat["hour"] >= 22) | (sess_feat["hour"] <= 5)).astype(int)
        sess_feat["short_session"] = (sess_feat.get("duration_minutes", 0).fillna(0) < 5).astype(int)

        sess_agg = sess_feat.groupby("student_id").agg(
            sessions_14d=("session_id", "count"),
            avg_session_mins=(sess_feat.columns[sess_feat.columns.str.contains("duration", case=False, na=False)].tolist()[0] if any(sess_feat.columns.str.contains("duration", case=False, na=False)) else "session_id", "mean"),
            avg_gap_hours=("gap_hours", "mean"),
            max_gap_hours=("gap_hours", "max"),
            late_night_ratio=("late_night", "mean"),
            short_session_ratio=("short_session", "mean"),
        ).reset_index()
    else:
        for col in ["sessions_14d", "avg_session_mins", "avg_gap_hours", "max_gap_hours", "late_night_ratio", "short_session_ratio"]:
            sess_agg[col] = 0

    sess_agg = sess_agg.merge(st2[["student_id"]], on="student_id", how="right").fillna(0)
else:
    for col in ["sessions_14d", "avg_session_mins", "avg_gap_hours", "max_gap_hours", "late_night_ratio", "short_session_ratio"]:
        sess_agg[col] = 0

# ---- 3. QUIZ ASSESSMENT STRUGGLE ----
qa = quiz_att.merge(st2[["student_id", "training_start"]], on="student_id", how="inner")
qa = qa[window_mask(qa["attempt_t"], qa["training_start"], 0, FEATURE_DAYS)].copy()

if len(qa) > 0:
    # Passing logic
    if quizzes is not None and "quiz_id" in qa.columns and "passing_score" in quizzes.columns:
        qa = qa.merge(quizzes[["quiz_id", "passing_score"]], on="quiz_id", how="left")
        qa["is_below_passing"] = (qa["score"].fillna(0) < qa["passing_score"].fillna(60)).astype(int)
    else:
        qa["is_below_passing"] = (qa["score"].fillna(0) < 60).astype(int)

    qa["failed"] = (qa.get("passed", False).fillna(False) == False).astype(int)
    qa["abandoned"] = qa.get("status", "").fillna("").isin(["abandoned", "timed_out", "timeout"]).astype(int)

    # Repeats (same quiz attempted multiple times)
    repeat_counts = qa.groupby(["student_id", "quiz_id"]).size().reset_index(name="cnt")
    repeat_counts["is_repeat"] = (repeat_counts["cnt"] > 1).astype(int)
    repeat_quiz = repeat_counts.groupby("student_id")["is_repeat"].sum().rename("repeat_quizzes_14d").reset_index()

    quiz_agg = qa.groupby("student_id").agg(
        quiz_attempts_14d=("attempt_id", "count"),
        avg_quiz_score_14d=("score", "mean"),
        max_quiz_score_14d=("score", "max"),
        low_score_attempts_14d=("is_below_passing", "sum"),
        failed_attempts_14d=("failed", "sum"),
        abandoned_attempts_14d=("abandoned", "sum"),
        correct_sum_14d=("questions_correct", "sum"),
        time_taken_avg_14d=("time_taken_seconds", "mean"),
    ).reset_index()

    quiz_agg["success_rate"] = (quiz_agg["quiz_attempts_14d"] - quiz_agg["failed_attempts_14d"]) / quiz_agg["quiz_attempts_14d"].replace(0, 1)
    quiz_agg = quiz_agg.merge(repeat_quiz, on="student_id", how="left").fillna({"repeat_quizzes_14d": 0})

    # Merge back to include all students
    quiz_agg = st2[["student_id"]].merge(quiz_agg, on="student_id", how="left").fillna(0)
else:
    quiz_agg = st2[["student_id"]].copy()
    for col in ["quiz_attempts_14d", "avg_quiz_score_14d", "max_quiz_score_14d", "low_score_attempts_14d",
                "failed_attempts_14d", "abandoned_attempts_14d", "correct_sum_14d", "time_taken_avg_14d",
                "success_rate", "repeat_quizzes_14d"]:
        quiz_agg[col] = 0

# ---- 4. MOTIVATION SIGNALS ----
ach_feat = ach.merge(st2[["student_id", "training_start"]], on="student_id", how="inner")
ach_feat = ach_feat[window_mask(ach_feat["earned_at"], ach_feat["training_start"], 0, FEATURE_DAYS)]

ach_agg = st2[["student_id"]].copy()
if len(ach_feat) > 0:
    ach_temp = ach_feat.groupby("student_id").agg(
        achievements_14d=("record_id", "count"),
        points_awarded_14d=("points_awarded", "sum"),
    ).reset_index()

    # Achievement triggers
    for trigger in ["streak_milestone", "module_complete", "lesson_complete", "quiz_pass", "challenge_complete"]:
        count = ach_feat[ach_feat.get("trigger_source", "") == trigger].groupby("student_id").size().rename(f"{trigger}_cnt_14d")
        ach_temp = ach_temp.merge(count.reset_index(), on="student_id", how="left").fillna({f"{trigger}_cnt_14d": 0})

    ach_agg = ach_agg.merge(ach_temp, on="student_id", how="left")

for col in ach_agg.columns:
    if col != "student_id":
        ach_agg[col] = ach_agg[col].fillna(0)

# ---- 5. CHALLENGES COMPLETION ----
challenges_agg = st2[["student_id"]].copy()
if not challenges.empty and len(challenges) > 0:
    # Count active challenges
    challenges_agg["active_challenges_14d"] = len(challenges[challenges.get("is_active", True) == True]) if "is_active" in challenges.columns else len(challenges)
else:
    challenges_agg["active_challenges_14d"] = 0

# ---- 6. SCENARIO RESPONSES ----
scenario_agg = st2[["student_id"]].copy()
if not scenario_resp.empty and len(scenario_resp) > 0:
    scen_feat = scenario_resp.merge(st2[["student_id", "training_start"]], on="student_id", how="inner")
    scen_feat = scen_feat[window_mask(scen_feat["resp_t"], scen_feat["training_start"], 0, FEATURE_DAYS)]

    if len(scen_feat) > 0:
        scenario_agg = scen_feat.groupby("student_id").agg(
            scenario_responses_14d=("response_id", "count") if "response_id" in scen_feat.columns else ("scenario_id", "count"),
        ).reset_index()
        scenario_agg = st2[["student_id"]].merge(scenario_agg, on="student_id", how="left").fillna({"scenario_responses_14d": 0})
    else:
        scenario_agg["scenario_responses_14d"] = 0
else:
    scenario_agg["scenario_responses_14d"] = 0

# =========================
# BASE FEATURES
# =========================
base_cols = ["student_id", "age", "grade", "device_access", "preferred_language", "school_id", "login_streak", "onboarding_completed"]
base = st2[[c for c in base_cols if c in st2.columns]].copy()

for col in base.columns:
    if col != "student_id" and base[col].dtype == "object":
        base[col] = base[col].fillna("unknown").astype(str)
    elif col != "student_id":
        base[col] = base[col].fillna(0)

# =========================
# ASSEMBLE DATASET
# =========================
print("[Assembling features...]")
dataset = st2[["student_id"]].copy()

for agg in [base, prog_agg, sess_agg, ach_agg, challenges_agg, scenario_agg, quiz_agg]:
    if not agg.empty and len(agg) > 0:
        dataset = dataset.merge(agg, on="student_id", how="left")

dataset = dataset.merge(labels[["student_id", "dropout_train_wk1_2"]], on="student_id", how="left")

# Fill missing values
num_cols = dataset.select_dtypes(include=[np.number]).columns.tolist()
for c in num_cols:
    dataset[c] = dataset[c].fillna(0)

cat_cols = [c for c in dataset.columns if dataset[c].dtype == "object"]
for c in cat_cols:
    dataset[c] = dataset[c].fillna("unknown").astype(str)

# Clean up: ensure no non-numeric data in numeric columns
# This handles edge cases where string values sneak into numeric columns
for col in num_cols:
    try:
        # Try to convert to float; if it fails, move to categorical
        dataset[col] = pd.to_numeric(dataset[col], errors="coerce")
        if dataset[col].isna().any():
            # If coercion introduced NaNs, try converting to categorical instead
            dataset[col] = dataset[col].fillna(0)
    except Exception:
        pass

print(f"  Dataset shape: {dataset.shape}")
print(f"  Features: {len(dataset.columns) - 2} (excluding student_id and label)")

# =========================
# TRAIN MODEL
# =========================
print("[Training model...]")
X = dataset.drop(columns=["student_id", "dropout_train_wk1_2"])
y = dataset["dropout_train_wk1_2"]

# Identify categorical columns
cat_cols = [c for c in X.columns if X[c].dtype == "object"]
num_cols = [c for c in X.columns if X[c].dtype != "object"]

# Ensure numeric columns are actually numeric
for col in num_cols:
    X[col] = pd.to_numeric(X[col], errors="coerce").fillna(0)

print(f"  Categorical features: {len(cat_cols)}")
print(f"  Numeric features: {len(num_cols)}")

# Build preprocessor
transformers = []
if len(cat_cols) > 0:
    transformers.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols))
if len(num_cols) > 0:
    transformers.append(("num", StandardScaler(), num_cols))

preprocess = ColumnTransformer(transformers=transformers)

model = Pipeline([
    ("preprocess", preprocess),
    ("clf", LogisticRegression(max_iter=5000, class_weight="balanced", random_state=42))
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

model.fit(X_train, y_train)

# Evaluate
proba_test = model.predict_proba(X_test)[:, 1]
roc = roc_auc_score(y_test, proba_test)
pr = average_precision_score(y_test, proba_test)
tn, fp, fn, tp = confusion_matrix(y_test, (proba_test > 0.5).astype(int)).ravel()

print(f"\n=== Stage 2 Training Week 1-2 Metrics ===")
print(f"ROC-AUC:     {roc:.4f}")
print(f"PR-AUC:      {pr:.4f}")
print(f"Sensitivity: {tp / (tp + fn):.4f}")
print(f"Specificity: {tn / (tn + fp):.4f}")

# =========================
# SCORE ALL + EXPORT
# =========================
print("[Scoring all students...]")
all_scores = model.predict_proba(X)[:, 1]
out = pd.DataFrame({
    "student_id": dataset["student_id"],
    "train_wk1_2_dropout_risk": all_scores,
    "risk_band": pd.cut(all_scores, bins=RISK_BINS, labels=RISK_LABELS).astype(str),
    "label_dropout_train_wk1_2": y,
})

OUT_FILE = os.path.join(OUT_DIR, "training_week1_2_risk_scores.csv")
out.to_csv(OUT_FILE, index=False)
print(f"✓ Saved: {OUT_FILE}")

# Summary statistics
risk_dist = out["risk_band"].value_counts().to_dict()
print(f"\nRisk Distribution:")
for band in ["high", "medium", "low"]:
    print(f"  {band.upper()}: {risk_dist.get(band, 0)} students")

# Export feature importance (if available)
try:
    feature_names = cat_cols + num_cols  # Simplified - actual names depend on OneHotEncoder
    coef = model.named_steps["clf"].coef_[0]
    if len(coef) == len(feature_names):
        top_features = sorted(zip(feature_names, np.abs(coef)), key=lambda x: x[1], reverse=True)[:10]
        metrics = {
            "roc_auc": roc,
            "pr_auc": pr,
            "sensitivity": tp / (tp + fn),
            "specificity": tn / (tn + fp),
            "top_features": [{"name": f, "importance": float(v)} for f, v in top_features],
        }
        metrics_file = os.path.join(OUT_DIR, "training_week1_2_metrics.json")
        with open(metrics_file, "w") as f:
            json.dump(metrics, f, indent=2)
        print(f"✓ Metrics saved: {metrics_file}")
except Exception as e:
    print(f"  (Could not export feature importance: {e})")

print("\n✅ Stage 2 Training Week 1-2 complete!")
