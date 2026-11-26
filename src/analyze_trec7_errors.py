import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

df = pd.read_parquet("data/processed/meajor_cleaned.parquet")
df = df[df["source"].notna()].copy()

test = df[df["source"] == "trec7"].copy()
train = df[df["source"] != "trec7"].copy()

test_hashes = set(test["body_hash"])
train = train[~train["body_hash"].isin(test_hashes)].copy()

# Create analysis features BEFORE splitting errors
for part in [train, test]:
    part["body_length"] = part["body"].fillna("").astype(str).str.len()
    part["subject_length"] = part["subject"].fillna("").astype(str).str.len()

X_train = train["subject"].fillna("").astype(str) + " " + train["body"].fillna("").astype(str)
X_test = test["subject"].fillna("").astype(str) + " " + test["body"].fillna("").astype(str)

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

test["prediction"] = model.predict(X_test_vec)
test["phishing_probability"] = model.predict_proba(X_test_vec)[:, 1]

phishing = test[test["label"] == 1].copy()

false_negatives = phishing[phishing["prediction"] == 0]
true_positives = phishing[phishing["prediction"] == 1]

print("\nTREC7 PHISHING ERROR ANALYSIS")
print("=" * 65)
print("Total phishing emails:", len(phishing))
print("Correctly detected:", len(true_positives))
print("Missed phishing emails:", len(false_negatives))

features = [
    "body_length",
    "subject_length",
    "url_count",
    "url_length_max",
    "attachment_count",
    "phishing_probability"
]

print("\nAVERAGE CHARACTERISTICS")
print("-" * 65)

for feature in features:
    if feature not in test.columns:
        continue

    comparison = pd.DataFrame({
        "Missed phishing": false_negatives[feature].describe(),
        "Detected phishing": true_positives[feature].describe()
    })

    print(f"\n{feature}")
    print(comparison.round(2).to_string())

print("\nURL AND ATTACHMENT RATES")
print("-" * 65)

for feature in ["url_count", "attachment_count"]:
    if feature not in test.columns:
        continue

    print(f"\n{feature} > 0")

    for name, group in [
        ("Missed phishing", false_negatives),
        ("Detected phishing", true_positives)
    ]:
        print(f"{name}: {(group[feature] > 0).mean():.2%}")

print("\nLANGUAGE DISTRIBUTION")

if "language" in test.columns:
    print("\nMissed phishing:")
    print(false_negatives["language"].value_counts().head(10).to_string())

    print("\nDetected phishing:")
    print(true_positives["language"].value_counts().head(10).to_string())

print("\nAnalysis completed.")
