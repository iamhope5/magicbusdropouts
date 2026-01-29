"""
Stage 3: Pre-placement Risk Scoring
Goal: Detect students likely to drop right before interviews/placement
Features:
  1. Low confidence proxy: low quiz scores in interview/communication modules
  2. Engagement decline: sessions dropping post-training completion
"""

import os
import numpy as np
import pandas as pd
from datetime import timedelta

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score

# =========================
# CONFIG
# =========================
DATA_DIR = r"C:\Users\ASingh\Documents\hack4hope_tnm\data_set\tables"
OUT_DIR = os.path.join(DATA_DIR, "generated_data")
os.makedirs(OUT_DIR, exist_ok=True)

STUDENTS_CSV = os.path.join(DATA_DIR, "students.csv")
SESSIONS_CSV = os.path.join(DATA_DIR, "user_sessions.csv")
PROGRESS_CSV = os.path.join(DATA_DIR, "student_progress.csv")
QUIZ_ATT_CSV = os.path.join(DATA_DIR, "quiz_attempts.csv")
QUIZZES_CSV = os.path.join(DATA_DIR, "quizzes.csv")
LESSONS_CSV = os.path.join(DATA_DIR, "lessons.csv")
LEARNING_MODULES_CSV = os.path.join(DATA_DIR, "learning_modules.csv")

# Risk bins for categorization
RISK_BINS = [-0.01, 0.40, 0.70, 1.0]
RISK_LABELS = ["low", "medium", "high"]

# Interview/communication module keywords
INTERVIEW_KEYWORDS = ["interview", "communication", "presentation", "soft skills", "confidence"]

# =========================
# HELPERS
# =========================
def to_dt(s):
    return pd.to_datetime(s, errors="coerce", utc=True)

def mode_or_unknown(series):
    m = series.mode()
    return m.iloc[0] if len(m) > 0 else "unknown"

def is_interview_module(module_name):
    """Check if module name contains interview/communication keywords"""
    if not isinstance(module_name, str):
        return False
    module_lower = module_name.lower()
    return any(keyword in module_lower for keyword in INTERVIEW_KEYWORDS)

# =========================
# LOAD DATA
# =========================
print("[Stage3] Loading data...")
students = pd.read_csv(STUDENTS_CSV, low_memory=False)
sessions = pd.read_csv(SESSIONS_CSV, low_memory=False)
progress = pd.read_csv(PROGRESS_CSV, low_memory=False)
quiz_att = pd.read_csv(QUIZ_ATT_CSV, low_memory=False)
quizzes = pd.read_csv(QUIZZES_CSV, low_memory=False)
lessons = pd.read_csv(LESSONS_CSV, low_memory=False)
learning_modules = pd.read_csv(LEARNING_MODULES_CSV, low_memory=False)

# =========================
# PARSE TIMES
# =========================
students["created_at"] = to_dt(students.get("created_at"))
students["enrollment_date"] = to_dt(students.get("enrollment_date"))

sessions["login_time"] = to_dt(sessions.get("login_time"))
sessions["created_at"] = to_dt(sessions.get("created_at"))
sessions["t"] = sessions["login_time"].fillna(sessions["created_at"])

for c in ["created_at", "started_at", "completed_at", "updated_at"]:
    if c in progress.columns:
        progress[c] = to_dt(progress[c])

progress["train_t"] = progress["started_at"].fillna(progress["created_at"])

quiz_att["created_at"] = to_dt(quiz_att.get("created_at"))
quiz_att["started_at"] = to_dt(quiz_att.get("started_at"))
quiz_att["completed_at"] = to_dt(quiz_att.get("completed_at"))
quiz_att["attempt_t"] = (
    quiz_att["started_at"]
    .fillna(quiz_att["created_at"])
    .fillna(quiz_att["completed_at"])
)

# =========================
# INFER TRAINING COMPLETION
# =========================
print("[Stage3] Inferring training completion...")
# Training completion = student completed training modules (not just started)
# Use highest completion date from progress records with status="completed"
prog_completed = progress[progress.get("status") == "completed"].copy()

completion_time = (
    prog_completed.groupby("student_id")["completed_at"]
    .max()
    .rename("training_completion")
    .reset_index()
)

st2 = students.merge(completion_time, on="student_id", how="inner")

# Filter: only students with completion date and sufficient observation window
max_obs = max(
    sessions["t"].max(),
    progress["train_t"].max(),
    quiz_att["attempt_t"].max()
)

st2 = st2[
    st2["training_completion"].notna() &
    (st2["training_completion"] <= max_obs - pd.Timedelta(days=7))
].copy()

print(f"[Stage3] Found {len(st2)} students with training completion")

# =========================
# LABEL: pre-placement dropout
# =========================
print("[Stage3] Creating label (post-completion engagement drop)...")
# Label window: 7-30 days after training completion
# dropout = no activity in this window (unlikely to succeed in placement)

def check_activity_in_window(student_id, completion_date, days_after_start, days_after_end):
    """Check if student has any activity between days_after_start and days_after_end"""
    window_start = completion_date + pd.Timedelta(days=days_after_start)
    window_end = completion_date + pd.Timedelta(days=days_after_end)

    has_sess = sessions[
        (sessions["student_id"] == student_id) &
        (sessions["t"] >= window_start) &
        (sessions["t"] < window_end)
    ].shape[0] > 0

    has_prog = progress[
        (progress["student_id"] == student_id) &
        (progress["train_t"] >= window_start) &
        (progress["train_t"] < window_end)
    ].shape[0] > 0

    has_quiz = quiz_att[
        (quiz_att["student_id"] == student_id) &
        (quiz_att["attempt_t"] >= window_start) &
        (quiz_att["attempt_t"] < window_end)
    ].shape[0] > 0

    return has_sess or has_prog or has_quiz

labels = []
for idx, row in st2.iterrows():
    student_id = row["student_id"]
    completion_date = row["training_completion"]
    
    # Check activity 7-30 days post-completion
    engaged_post = check_activity_in_window(student_id, completion_date, 7, 30)
    
    labels.append({
        "student_id": student_id,
        "engaged_post_completion": engaged_post,
        "preplacement_dropout": 0 if engaged_post else 1
    })

labels_df = pd.DataFrame(labels)

# =========================
# FEATURES
# =========================
print("[Stage3] Extracting features...")

# ---- 1. Interview/Communication Module Quiz Performance
print("[Stage3] Feature 1: Interview module quiz scores...")
# Build interview module mapping
interview_modules = learning_modules[
    learning_modules["module_name"].apply(is_interview_module)
]
interview_module_ids = set(interview_modules["module_id"].unique())

# Join quizzes -> lessons -> modules
quiz_module = (
    quizzes
    .merge(lessons[["lesson_id", "module_id"]], on="lesson_id", how="left")
)

interview_quizzes = quiz_module[
    quiz_module["module_id"].isin(interview_module_ids)
]
interview_quiz_ids = set(interview_quizzes["quiz_id"].unique())

# Quiz attempts in interview modules
qa_interview = quiz_att[
    (quiz_att["quiz_id"].isin(interview_quiz_ids))
].copy()

# For students in st2
qa_interview = qa_interview.merge(
    st2[["student_id", "training_completion"]], 
    on="student_id", 
    how="inner"
)

# Only after training completion
qa_interview = qa_interview[
    qa_interview["attempt_t"] >= qa_interview["training_completion"]
]

if len(qa_interview) > 0:
    interview_quiz_agg = qa_interview.groupby("student_id").agg(
        interview_quiz_attempts=("attempt_id", "count"),
        avg_interview_quiz_score=("score", "mean"),
        low_interview_scores=("score", lambda x: (x < 60).sum()),
        interview_quiz_pass_rate=("passed", lambda x: (x == True).sum() / max(len(x), 1)),
    ).reset_index()
else:
    interview_quiz_agg = pd.DataFrame({
        "student_id": st2["student_id"],
        "interview_quiz_attempts": 0,
        "avg_interview_quiz_score": 0,
        "low_interview_scores": 0,
        "interview_quiz_pass_rate": 0
    })

# ---- 2. Engagement Decline Post-Completion
print("[Stage3] Feature 2: Session engagement decline...")
# Compare sessions in Week 1-2 of training vs. post-completion period

# First, get training start from progress
train_start = (
    progress.groupby("student_id")["train_t"]
    .min()
    .rename("training_start")
    .reset_index()
)

st2 = st2.merge(train_start, on="student_id", how="left")

# Sessions during first 14 days of training
sess_early = sessions.merge(
    st2[["student_id", "training_start"]], 
    on="student_id", 
    how="inner"
)
sess_early["days_from_start"] = (
    (sess_early["t"] - sess_early["training_start"]).dt.total_seconds() / 86400
)
sess_early = sess_early[
    (sess_early["days_from_start"] >= 0) & 
    (sess_early["days_from_start"] < 14)
]
early_sessions = (
    sess_early.groupby("student_id")
    .size()
    .rename("sessions_early_14d")
    .reset_index()
)

# Sessions 7-30 days post-completion
sess_post = sessions.merge(
    st2[["student_id", "training_completion"]], 
    on="student_id", 
    how="inner"
)
sess_post["days_from_completion"] = (
    (sess_post["t"] - sess_post["training_completion"]).dt.total_seconds() / 86400
)
sess_post = sess_post[
    (sess_post["days_from_completion"] >= 7) & 
    (sess_post["days_from_completion"] < 30)
]
post_sessions = (
    sess_post.groupby("student_id")
    .size()
    .rename("sessions_post_7_30d")
    .reset_index()
)

# Engagement decline ratio
engagement = (
    pd.DataFrame({"student_id": st2["student_id"]})
    .merge(early_sessions, on="student_id", how="left")
    .merge(post_sessions, on="student_id", how="left")
    .fillna(0)
)
engagement["sessions_early_14d"] = engagement["sessions_early_14d"].astype(int)
engagement["sessions_post_7_30d"] = engagement["sessions_post_7_30d"].astype(int)
engagement["session_decline_ratio"] = (
    1 - (
        engagement["sessions_post_7_30d"] / 
        (engagement["sessions_early_14d"] + 1)  # +1 to avoid division by zero
    )
)

# ---- 3. Overall Quiz Performance (beyond interview modules)
print("[Stage3] Feature 3: Overall quiz performance...")
qa_all = quiz_att.merge(
    st2[["student_id", "training_completion"]], 
    on="student_id", 
    how="inner"
)

overall_quiz_agg = qa_all.groupby("student_id").agg(
    total_quiz_attempts=("attempt_id", "count"),
    avg_overall_quiz_score=("score", "mean"),
    overall_quiz_pass_rate=("passed", lambda x: (x == True).sum() / max(len(x), 1)),
    total_quiz_hints_used=("hints_used", "sum"),
).reset_index()

# ---- 4. Module Completion Rate
print("[Stage3] Feature 4: Module completion rate...")
prog_post = progress.merge(
    st2[["student_id", "training_start", "training_completion"]], 
    on="student_id", 
    how="inner"
)
prog_post = prog_post[
    (prog_post["train_t"] >= prog_post["training_start"]) &
    (prog_post["train_t"] <= prog_post["training_completion"])
]

# Count completed modules and total modules
prog_post["is_completed"] = (prog_post.get("status") == "completed").astype(int)

module_completion_list = []
for student_id in st2["student_id"].unique():
    student_prog = prog_post[prog_post["student_id"] == student_id]
    if len(student_prog) > 0:
        modules_completed = student_prog[student_prog["is_completed"] == 1]["module_id"].nunique()
        total_modules = student_prog["module_id"].nunique()
        module_completion_list.append({
            "student_id": student_id,
            "modules_completed": modules_completed,
            "total_modules_attempted": total_modules,
            "module_completion_rate": modules_completed / max(total_modules, 1)
        })
    else:
        module_completion_list.append({
            "student_id": student_id,
            "modules_completed": 0,
            "total_modules_attempted": 0,
            "module_completion_rate": 0
        })

module_completion = pd.DataFrame(module_completion_list)

# =========================
# BASE FEATURES
# =========================
base_cols = [
    "student_id", "age", "grade", "device_access",
    "preferred_language", "school_id", "login_streak"
]
base = st2[base_cols].copy()

# Convert to string for categorical encoding
base["device_access"] = base["device_access"].astype(str)
base["preferred_language"] = base["preferred_language"].astype(str)
base["grade"] = base["grade"].astype(str)

# =========================
# ASSEMBLE DATASET
# =========================
print("[Stage3] Assembling dataset...")
dataset = (
    base
    .merge(interview_quiz_agg, on="student_id", how="left")
    .merge(engagement, on="student_id", how="left")
    .merge(overall_quiz_agg, on="student_id", how="left")
    .merge(module_completion, on="student_id", how="left")
    .merge(labels_df[["student_id", "preplacement_dropout"]], on="student_id", how="left")
)

# Fill missing numeric values
num_cols = dataset.select_dtypes(include=[np.number]).columns.tolist()
for c in num_cols:
    dataset[c] = dataset[c].fillna(0)

# Fill missing categorical values
cat_cols = [c for c in dataset.columns if dataset[c].dtype == "object"]
for c in cat_cols:
    dataset[c] = dataset[c].fillna("unknown")
    dataset[c] = dataset[c].astype(str)

print(f"[Stage3] Dataset shape: {dataset.shape}")
print(f"[Stage3] Dropout cases: {dataset['preplacement_dropout'].sum()}")

# =========================
# TRAIN MODEL
# =========================
print("[Stage3] Training model...")
X = dataset.drop(columns=["student_id", "preplacement_dropout"])
y = dataset["preplacement_dropout"]

# Identify categorical and numeric columns
cat_cols = [c for c in X.columns if X[c].dtype in ["object", "str"]]
for col in X.columns:
    if col not in cat_cols and isinstance(X[col].iloc[0], str):
        cat_cols.append(col)

num_cols = [c for c in X.columns if c not in cat_cols]

# Build transformers
transformers = []
if len(cat_cols) > 0:
    transformers.append(("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols))
if len(num_cols) > 0:
    transformers.append(("num", StandardScaler(), num_cols))

preprocess = ColumnTransformer(transformers=transformers)

model = Pipeline(steps=[
    ("preprocess", preprocess),
    ("clf", LogisticRegression(max_iter=3000, class_weight="balanced"))
])

if len(y) > 10:  # Only train if we have enough samples
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    model.fit(X_train, y_train)

    proba = model.predict_proba(X_test)[:, 1]
    roc = roc_auc_score(y_test, proba)
    pr = average_precision_score(y_test, proba)

    print(f"[Stage3] ROC-AUC: {roc:.4f}")
    print(f"[Stage3] PR-AUC : {pr:.4f}")
else:
    print(f"[Stage3] Warning: Only {len(y)} samples, not training model")
    model = None

# =========================
# SCORE ALL + EXPORT
# =========================
print("[Stage3] Scoring all students...")
if model:
    all_scores = model.predict_proba(X)[:, 1]
else:
    # Fallback: simple rule-based scoring
    X_num = X[num_cols].fillna(0) if num_cols else X
    if "avg_interview_quiz_score" in X.columns:
        all_scores = 1 - (X["avg_interview_quiz_score"].fillna(50) / 100) * 0.5
        all_scores += (X["session_decline_ratio"].fillna(0.5) * 0.3)
        all_scores += (1 - X["interview_quiz_pass_rate"].fillna(0).clip(0, 1)) * 0.2
        all_scores = all_scores.clip(0, 1).values
    else:
        all_scores = np.random.random(len(X))

out = pd.DataFrame({
    "student_id": dataset["student_id"],
    "preplacement_dropout_risk": all_scores,
    "risk_band": pd.cut(all_scores, bins=RISK_BINS, labels=RISK_LABELS).astype(str),
    "label_preplacement_dropout": y
})

OUT_FILE = os.path.join(OUT_DIR, "preplacement_risk_scores.csv")
out.to_csv(OUT_FILE, index=False)
print(f"[Stage3] Saved: {OUT_FILE}")

# Summary statistics
print("\n[Stage3] Summary Statistics:")
print(f"Total students scored: {len(out)}")
print(f"Risk distribution:\n{out['risk_band'].value_counts().sort_index()}")
print(f"Average risk score: {all_scores.mean():.4f}")
