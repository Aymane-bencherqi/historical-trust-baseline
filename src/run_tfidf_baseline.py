import json
import pandas as pd

from pathlib import Path
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report
)

DATA_PATH = "data/processed/meajor_cleaned.parquet"
RESULT_PATH = Path("results/tfidf_baseline.json")

print("Loading dataset...")
df = pd.read_parquet(DATA_PATH)

# Recreate exactly the same reproducible grouped split
X = df
y = df["label"].astype(int)
groups = df["body_hash"]

splitter = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

train_idx, test_idx = next(
    splitter.split(X, y, groups)
)

train = df.iloc[train_idx]
test = df.iloc[test_idx]

# Text only: no sender, date, source, or other metadata
X_train = (
    train["subject"].fillna("").astype(str)
    + " "
    + train["body"].fillna("").astype(str)
)

X_test = (
    test["subject"].fillna("").astype(str)
    + " "
    + test["body"].fillna("").astype(str)
)

y_train = train["label"].astype(int)
y_test = test["label"].astype(int)

print("Training emails:", len(X_train))
print("Testing emails:", len(X_test))

print("\nBuilding TF-IDF features...")

vectorizer = TfidfVectorizer(
    lowercase=True,
    strip_accents="unicode",
    ngram_range=(1, 2),
    min_df=2,
    max_df=0.98,
    max_features=100000,
    sublinear_tf=True
)

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

print("Training feature count:", X_train_vec.shape[1])

print("\nTraining Logistic Regression...")

model = LogisticRegression(
    max_iter=1000,
    solver="liblinear",
    random_state=42
)

model.fit(X_train_vec, y_train)

print("Model trained.")

print("\nEvaluating...")
predictions = model.predict(X_test_vec)
probabilities = model.predict_proba(X_test_vec)[:, 1]

tn, fp, fn, tp = confusion_matrix(
    y_test,
    predictions,
    labels=[0, 1]
).ravel()

metrics = {
    "accuracy": accuracy_score(y_test, predictions),
    "precision": precision_score(y_test, predictions),
    "phishing_recall": recall_score(y_test, predictions),
    "f1": f1_score(y_test, predictions),
    "roc_auc": roc_auc_score(y_test, probabilities),
    "pr_auc": average_precision_score(y_test, probabilities),
    "false_positive_rate": fp / (fp + tn),
    "false_negative_rate": fn / (fn + tp),
    "true_negatives": int(tn),
    "false_positives": int(fp),
    "false_negatives": int(fn),
    "true_positives": int(tp),
    "training_samples": len(train),
    "testing_samples": len(test),
    "features": X_train_vec.shape[1]
}

print("\nBASELINE RESULTS")
print("=" * 60)

for name, value in metrics.items():
    if isinstance(value, float):
        print(f"{name}: {value:.4f}")
    else:
        print(f"{name}: {value}")

print("\nCLASSIFICATION REPORT")
print(classification_report(
    y_test,
    predictions,
    target_names=["Benign", "Phishing"],
    digits=4
))

RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)

with open(RESULT_PATH, "w", encoding="utf-8") as file:
    json.dump(metrics, file, indent=4)

print("\nMetrics saved to:", RESULT_PATH)
