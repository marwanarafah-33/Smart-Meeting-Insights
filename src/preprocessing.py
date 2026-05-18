# ============================================================
# DATA CLEANING & PREPROCESSING
# Cleaning  : lowercasing, punctuation removal, noise removal
# Preprocessing: tokenization, stopword removal, lemmatization
# Run: python src/preprocessing.py
# ============================================================

import pandas as pd
import re
import nltk
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Download required NLTK resources
def download_nltk():
    for resource in ["punkt", "punkt_tab", "stopwords", "wordnet", "omw-1.4"]:
        nltk.download(resource, quiet=True)

download_nltk()

# ── Initialize tools ─────────────────────────────────────────
stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

# ════════════════════════════════════════════════════════════
# CLEANING FUNCTIONS
# ════════════════════════════════════════════════════════════

def clean_text(text: str) -> str:
    """
    Full text cleaning pipeline:
    1. Lowercase
    2. Remove URLs
    3. Remove punctuation
    4. Remove extra spaces
    """
    if not isinstance(text, str):
        return ""
    text = text.lower()                             # 1. Lowercase
    text = re.sub(r"http\S+|www\S+", " ", text)    # 2. Remove URLs
    text = re.sub(r"[^a-z0-9\s]", " ", text)       # 3. Remove punctuation
    text = re.sub(r"\s+", " ", text).strip()        # 4. Remove extra spaces
    return text


def clean_dialogue(text: str) -> str:
    """
    Dialogue-aware cleaning — preserves speaker names like 'Alice:'
    Used for the Streamlit app input (keeps structure readable).
    """
    if not isinstance(text, str):
        return ""
    text = re.sub(r"http\S+|www\S+", " ", text)    # Remove URLs
    text = re.sub(r"[^\w\s:.,!?'-]", " ", text)    # Keep punctuation for readability
    text = re.sub(r"\s+", " ", text).strip()        # Normalize spaces
    return text


# ════════════════════════════════════════════════════════════
# PREPROCESSING FUNCTIONS
# ════════════════════════════════════════════════════════════

def preprocess_text(text: str) -> str:
    """
    Full NLP preprocessing pipeline:
    1. Tokenization  — split into words
    2. Stopword removal — drop 'the', 'is', 'at', etc.
    3. Lemmatization — 'running' → 'run', 'meetings' → 'meeting'
    Returns a clean string of meaningful tokens.
    """
    cleaned = clean_text(text)
    tokens  = word_tokenize(cleaned)                         # 1. Tokenize
    tokens  = [t for t in tokens if t not in stop_words]    # 2. Remove stopwords
    tokens  = [lemmatizer.lemmatize(t) for t in tokens      # 3. Lemmatize
               if len(t) > 1]
    return " ".join(tokens)


def get_sentences(text: str) -> list:
    """
    Split dialogue into individual sentences.
    Used by the action extractor and summarizer.
    """
    return sent_tokenize(text) if text else []


def get_speaker_lines(dialogue: str) -> list:
    """
    Parse dialogue into list of (speaker, message) tuples.
    Handles format: 'Alice: Hello everyone'
    """
    lines = []
    for line in dialogue.strip().split("\n"):
        line = line.strip()
        if not line:
            continue
        if ":" in line:
            parts = line.split(":", 1)
            speaker = parts[0].strip()
            message = parts[1].strip() if len(parts) > 1 else ""
            lines.append((speaker, message))
        else:
            lines.append(("Unknown", line))
    return lines


# ════════════════════════════════════════════════════════════
# PROCESS & SAVE DATASET
# ════════════════════════════════════════════════════════════

def process_dataset():
    print("=" * 55)
    print("CLEANING & PREPROCESSING Dataset...")
    print("=" * 55)

    for split in ["train", "val", "test"]:
        path = f"data/{split}_raw.csv"
        try:
            df = pd.read_csv(path)
        except FileNotFoundError:
            print(f"   ⚠️  {path} not found — run data_acquisition.py first")
            continue

        # Clean
        df["dialogue_clean"] = df["dialogue"].apply(clean_text)
        df["summary_clean"]  = df["summary"].apply(clean_text)

        # Preprocess
        df["dialogue_processed"] = df["dialogue_clean"].apply(preprocess_text)
        df["summary_processed"]  = df["summary_clean"].apply(preprocess_text)

        # Drop empty rows
        df = df[df["dialogue_processed"].str.strip() != ""].reset_index(drop=True)

        df.to_csv(f"data/{split}_processed.csv", index=False)
        print(f"   ✅ {split:5s} — {len(df):,} samples processed → data/{split}_processed.csv")

    print("\n✅ Preprocessing complete!")
    print("\n➡️  Next: python src/feature_engineering.py")


if __name__ == "__main__":
    process_dataset()
