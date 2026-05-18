# ============================================================
# MODEL TRAINING & EVALUATION
# Uses the ACTUAL SAMSum dataset to build training data.
# Extracts sentences from real dialogues, labels them as
# action items or not, then trains Logistic Regression
# and Naive Bayes classifiers.
# Run: python src/model_training.py
# ============================================================

import pandas as pd
import numpy as np
import joblib
import os
import re
import matplotlib.pyplot as plt
import seaborn as sns
import nltk
from nltk.tokenize import sent_tokenize
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, precision_recall_fscore_support
)
import warnings
warnings.filterwarnings("ignore")

nltk.download("punkt",     quiet=True)
nltk.download("punkt_tab", quiet=True)

print("=" * 55)
print("MODEL TRAINING: Action Item Classifier")
print("Using real SAMSum dataset sentences")
print("=" * 55)

# ════════════════════════════════════════════════════════════
# STEP 1: Load the REAL SAMSum dataset
# ════════════════════════════════════════════════════════════
print("\n[1/5] Loading SAMSum dataset...")

try:
    train_df = pd.read_csv("data/train_raw.csv")
    test_df  = pd.read_csv("data/test_raw.csv")
    val_df   = pd.read_csv("data/val_raw.csv")
    full_df  = pd.concat([train_df, test_df, val_df], ignore_index=True)
    print(f"      ✅ Loaded {len(full_df):,} real dialogues from SAMSum")
except FileNotFoundError:
    print("      ⚠️  data/train_raw.csv not found.")
    print("         Run: python src/data_acquisition.py first.")
    exit(1)

# ════════════════════════════════════════════════════════════
# STEP 2: Extract sentences from real dialogues
# Label each sentence as action item (1) or not (0)
# using keyword heuristics on the ACTUAL data
# ════════════════════════════════════════════════════════════
print("\n[2/5] Extracting & labeling sentences from real dialogues...")

# Action item keywords used for labeling
ACTION_KEYWORDS = [
    r"\bwill\b", r"\bshould\b", r"\bneeds? to\b", r"\bhas to\b",
    r"\bhave to\b", r"\bmust\b", r"\bplease\b", r"\bgoing to\b",
    r"\bfollow.?up\b", r"\bsend\b", r"\bschedule\b", r"\bprepare\b",
    r"\bsubmit\b", r"\bcomplete\b", r"\bfinish\b", r"\bdeliver\b",
    r"\breview\b", r"\bcontact\b", r"\breach out\b", r"\borganize\b",
    r"\bcoordinate\b", r"\bupdate\b", r"\bfix\b", r"\bcheck\b",
    r"\bbook\b", r"\bassign\b", r"\bhandle\b", r"\bpresent\b",
]

def is_action_sentence(sentence):
    s = sentence.lower()
    return any(re.search(p, s) for p in ACTION_KEYWORDS)

# Extract all sentences from real dialogues
all_sentences = []
for _, row in full_df.iterrows():
    dialogue = str(row["dialogue"])
    # Remove speaker labels
    lines = dialogue.split("\n")
    for line in lines:
        line = line.strip()
        if not line:
            continue
        # Remove speaker prefix like "Alice:"
        clean = re.sub(r"^[A-Za-z\s]+:\s*", "", line).strip()
        if len(clean.split()) >= 4:  # minimum 4 words
            all_sentences.append(clean)

# Remove duplicates
all_sentences = list(set(all_sentences))
print(f"      Extracted {len(all_sentences):,} unique sentences from real data")

# Label each sentence
labeled = [(s, 1 if is_action_sentence(s) else 0) for s in all_sentences]
df_labeled = pd.DataFrame(labeled, columns=["text", "label"])

# Check balance
n_action     = df_labeled["label"].sum()
n_non_action = (df_labeled["label"] == 0).sum()
print(f"      Action items    : {n_action:,}")
print(f"      Non-action      : {n_non_action:,}")

# Balance the dataset (equal action / non-action)
action_df     = df_labeled[df_labeled["label"] == 1]
non_action_df = df_labeled[df_labeled["label"] == 0]
min_count     = min(len(action_df), len(non_action_df), 2000)

action_df     = action_df.sample(min_count, random_state=42)
non_action_df = non_action_df.sample(min_count, random_state=42)
df_balanced   = pd.concat([action_df, non_action_df]).sample(frac=1, random_state=42)

print(f"\n      Balanced dataset : {len(df_balanced):,} sentences")
print(f"      ({min_count} action + {min_count} non-action)")

# Save labeled dataset
os.makedirs("data",   exist_ok=True)
os.makedirs("models", exist_ok=True)
df_balanced.to_csv("data/labeled_sentences.csv", index=False)
print(f"      Saved to data/labeled_sentences.csv")

# ════════════════════════════════════════════════════════════
# STEP 3: Train / Test split  (80% train, 20% test)
# ════════════════════════════════════════════════════════════
print("\n[3/5] Splitting into train/test sets (80/20)...")
X_train, X_test, y_train, y_test = train_test_split(
    df_balanced["text"], df_balanced["label"],
    test_size=0.20, random_state=42, stratify=df_balanced["label"]
)
print(f"      Train : {len(X_train):,} sentences")
print(f"      Test  : {len(X_test):,}  sentences")

# ════════════════════════════════════════════════════════════
# STEP 4: TF-IDF Feature Engineering
# ════════════════════════════════════════════════════════════
print("\n[4/5] Building TF-IDF features...")
tfidf = TfidfVectorizer(
    ngram_range=(1, 2),   # unigrams + bigrams
    max_features=5000,
    sublinear_tf=True,    # log normalization
    min_df=2              # ignore very rare terms
)
X_train_vec = tfidf.fit_transform(X_train)
X_test_vec  = tfidf.transform(X_test)
print(f"      Vocabulary size : {len(tfidf.vocabulary_):,} terms")
print(f"      Feature matrix  : {X_train_vec.shape}")

# ════════════════════════════════════════════════════════════
# STEP 5: Train & Compare Models
# ════════════════════════════════════════════════════════════
print("\n[5/5] Training models...")

# Model 1: Logistic Regression
print("\n      Training Logistic Regression...")
lr = LogisticRegression(max_iter=1000, C=1.0, solver="lbfgs")
lr.fit(X_train_vec, y_train)
lr_preds = lr.predict(X_test_vec)
lr_acc   = accuracy_score(y_test, lr_preds)
print(f"      ✅ Test Accuracy: {lr_acc*100:.2f}%")

# Model 2: Naive Bayes
print("\n      Training Multinomial Naive Bayes...")
nb = MultinomialNB(alpha=0.5)
nb.fit(X_train_vec, y_train)
nb_preds = nb.predict(X_test_vec)
nb_acc   = accuracy_score(y_test, nb_preds)
print(f"      ✅ Test Accuracy: {nb_acc*100:.2f}%")

# Pick best
if lr_acc >= nb_acc:
    best_model, best_name, best_preds = lr, "Logistic Regression", lr_preds
else:
    best_model, best_name, best_preds = nb, "Naive Bayes",         nb_preds

print(f"\n🏆 Best model: {best_name} ({max(lr_acc, nb_acc)*100:.2f}% accuracy)")

# ── Detailed metrics ──────────────────────────────────────────
print("\n" + "=" * 55)
print("CLASSIFICATION REPORT")
print("=" * 55)
print(classification_report(y_test, best_preds,
                             target_names=["Not Action", "Action Item"]))

p, r, f1, _ = precision_recall_fscore_support(
    y_test, best_preds, average="binary", zero_division=0)

print(f"  Precision : {p:.4f} ({p*100:.1f}%)")
print(f"  Recall    : {r:.4f} ({r*100:.1f}%)")
print(f"  F1-Score  : {f1:.4f} ({f1*100:.1f}%)")

# ── Plots ─────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

cm = confusion_matrix(y_test, best_preds)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Not Action", "Action Item"],
            yticklabels=["Not Action", "Action Item"], ax=axes[0])
axes[0].set_title(f"Confusion Matrix — {best_name}", fontweight="bold")
axes[0].set_xlabel("Predicted Label")
axes[0].set_ylabel("True Label")

model_names = ["Logistic Regression", "Naive Bayes"]
accs        = [lr_acc * 100, nb_acc * 100]
colors      = ["#2196F3" if n == best_name else "#90CAF9" for n in model_names]
bars        = axes[1].bar(model_names, accs, color=colors, width=0.4, edgecolor="white")
axes[1].set_ylim(50, 105)
axes[1].set_ylabel("Accuracy (%)")
axes[1].set_title("Model Comparison (Test Set)", fontweight="bold")
for bar, acc in zip(bars, accs):
    axes[1].text(bar.get_x() + bar.get_width() / 2,
                 bar.get_height() + 0.5,
                 f"{acc:.1f}%", ha="center", fontweight="bold")

plt.tight_layout()
plt.savefig("models/training_results.png", dpi=150, bbox_inches="tight")
plt.close()
print("\n📊 Plot saved to models/training_results.png")

# ── Save model ────────────────────────────────────────────────
joblib.dump(best_model, "models/action_classifier.pkl")
joblib.dump(tfidf,      "models/action_tfidf.pkl")
joblib.dump({
    "model_name":  best_name,
    "accuracy":    max(lr_acc, nb_acc),
    "precision":   p,
    "recall":      r,
    "f1":          f1,
    "lr_accuracy": lr_acc,
    "nb_accuracy": nb_acc,
    "train_size":  len(X_train),
    "test_size":   len(X_test),
    "dataset":     "SAMSum (real dialogues)",
}, "models/model_info.pkl")

print(f"\n✅ Model saved  → models/action_classifier.pkl")
print(f"   Vectorizer  → models/action_tfidf.pkl")
print(f"   Info        → models/model_info.pkl")
print("\n➡️  Next: streamlit run app.py")
