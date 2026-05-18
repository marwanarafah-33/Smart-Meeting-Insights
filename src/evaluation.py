# ============================================================
# EVALUATION
# Uses the SAME SAMSum data and train/test split as training.
# This gives honest, reproducible metrics.
# Run: python src/evaluation.py
# ============================================================

import pandas as pd
import numpy as np
import joblib
import os
import sys
import re
import nltk
nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    precision_recall_fscore_support,
    accuracy_score,
    confusion_matrix
)

print("=" * 55)
print("EVALUATING ACTION ITEM CLASSIFIER")
print("Using real SAMSum dataset — same split as training")
print("=" * 55)

# ── Load model ────────────────────────────────────────────────
try:
    model = joblib.load("models/action_classifier.pkl")
    tfidf = joblib.load("models/action_tfidf.pkl")
    info  = joblib.load("models/model_info.pkl")
except FileNotFoundError:
    print("⚠️  Model not found. Run: python src/model_training.py first.")
    sys.exit(1)

print(f"\n   Model         : {info['model_name']}")
print(f"   Dataset       : {info.get('dataset', 'SAMSum')}")
print(f"   Train size    : {info.get('train_size', 'N/A')} sentences")
print(f"   Test size     : {info.get('test_size', 'N/A')} sentences")
print(f"   Train Accuracy: {info['accuracy']*100:.1f}%")

# ── Rebuild the same test set used during training ────────────
# We use the same random_state=42 and test_size=0.20
# so we get the exact same split as model_training.py

print("\n   Rebuilding test set from SAMSum data...")

ACTION_KEYWORDS = [
    r"\bwill\b", r"\bshould\b", r"\bneeds? to\b", r"\bhas to\b",
    r"\bhave to\b", r"\bmust\b", r"\bplease\b", r"\bgoing to\b",
    r"\bfollow.?up\b", r"\bsend\b", r"\bschedule\b", r"\bprepare\b",
    r"\bsubmit\b", r"\bcomplete\b", r"\bfinish\b", r"\bdeliver\b",
    r"\breview\b", r"\bcontact\b", r"\breach out\b", r"\borganize\b",
    r"\bcoordinate\b", r"\bupdate\b", r"\bfix\b", r"\bcheck\b",
    r"\bbook\b", r"\bassign\b", r"\bhandle\b", r"\bpresent\b",
]

def is_action(sentence):
    s = sentence.lower()
    return any(re.search(p, s) for p in ACTION_KEYWORDS)

# Load SAMSum data
try:
    full_df = pd.concat([
        pd.read_csv("data/train_raw.csv"),
        pd.read_csv("data/test_raw.csv"),
        pd.read_csv("data/val_raw.csv"),
    ], ignore_index=True)
except FileNotFoundError:
    print("⚠️  data/ files not found. Run: python src/data_acquisition.py first.")
    sys.exit(1)

# Extract sentences (same process as model_training.py)
all_sentences = []
for _, row in full_df.iterrows():
    for line in str(row["dialogue"]).split("\n"):
        line = line.strip()
        clean = re.sub(r"^[A-Za-z\s]+:\s*", "", line).strip()
        if len(clean.split()) >= 4:
            all_sentences.append(clean)

all_sentences = list(set(all_sentences))

labeled   = [(s, 1 if is_action(s) else 0) for s in all_sentences]
df_labeled = pd.DataFrame(labeled, columns=["text", "label"])

action_df     = df_labeled[df_labeled["label"] == 1]
non_action_df = df_labeled[df_labeled["label"] == 0]
min_count     = min(len(action_df), len(non_action_df), 2000)

df_balanced = pd.concat([
    action_df.sample(min_count,     random_state=42),
    non_action_df.sample(min_count, random_state=42),
]).sample(frac=1, random_state=42)

# Same split as training — random_state=42, test_size=0.20
_, X_test, _, y_test = train_test_split(
    df_balanced["text"], df_balanced["label"],
    test_size=0.20, random_state=42,
    stratify=df_balanced["label"]
)

# ── Evaluate on real test set ─────────────────────────────────
print(f"   Test set size : {len(X_test)} sentences")
print(f"   Action items  : {y_test.sum()}")
print(f"   Non-action    : {(y_test==0).sum()}")

X_test_vec = tfidf.transform(X_test)
y_pred     = model.predict(X_test_vec)

acc           = accuracy_score(y_test, y_pred)
p, r, f1, _  = precision_recall_fscore_support(
    y_test, y_pred, average="binary", zero_division=0)

print("\n" + "=" * 55)
print("TEST SET RESULTS (Real SAMSum Data — Unseen during training)")
print("=" * 55)
print(f"\n   Accuracy  : {acc*100:.2f}%")
print(f"   Precision : {p*100:.2f}%")
print(f"   Recall    : {r*100:.2f}%")
print(f"   F1-Score  : {f1*100:.2f}%")

print("\n" + classification_report(
    y_test, y_pred,
    target_names=["Not Action", "Action Item"]
))

# ── Confusion matrix ──────────────────────────────────────────
cm = confusion_matrix(y_test, y_pred)
print("Confusion Matrix:")
print(f"              Predicted")
print(f"              Not Action  Action Item")
print(f"Actual Not Action  {cm[0][0]:>6}        {cm[0][1]:>6}")
print(f"       Action Item {cm[1][0]:>6}        {cm[1][1]:>6}")

print("\n✅ Evaluation complete!")
print(f"\n   Model achieves {acc*100:.1f}% accuracy on {len(X_test):,} "
      f"unseen SAMSum sentences.")
