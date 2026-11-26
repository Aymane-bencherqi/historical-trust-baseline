import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

DATA_PATH = "data/processed/meajor_cleaned.parquet"

df = pd.read_parquet(DATA_PATH)
df = df[df["source"].notna()].copy()

sources = sorted(df["source"].unique())

print("SOURCE-HELD-OUT EVALUATION")
print("=" * 65)

for held_out in sources:
    print(f"\nHELD-OUT SOURCE: {held_out}")
    print("-" * 65)

    test = df[df["source"] == held_out].copy()
    train = df[df["source"] != held_out].copy()

    # Prevent exact body overlap between training and testing
    test_hashes = set(test["body_hash"])
    train = train[~train["body_hash"].isin(test_hashes)].copy()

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

    model = LogisticRegression(
        max_iter=1000,
        solver="liblinear",
        random_state=42
    )

    model.fit(X_train_vec, y_train)

    predictions = model.predict(X_test_vec)
    probabilities = model.predict_proba(X_test_vec)[:, 1]

    tn, fp, fn, tp = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    ).ravel()

    print("Training samples:", len(train))
    print("Testing samples:", len(test))
    print("Training sources:", sorted(train["source"].unique()))
    print("Accuracy:", round(accuracy_score(y_test, predictions), 4))
    print("Precision:", round(precision_score(y_test, predictions), 4))
    print("Phishing recall:", round(recall_score(y_test, predictions), 4))
    print("F1:", round(f1_score(y_test, predictions), 4))
    print("ROC-AUC:", round(roc_auc_score(y_test, probabilities), 4))
    print("False negative rate:", round(fn / (fn + tp), 4))
    print("False positives:", fp)
    print("False negatives:", fn)

print("\nEvaluation completed.")
