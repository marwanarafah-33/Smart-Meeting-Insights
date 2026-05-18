# ============================================================
# FEATURE ENGINEERING
# Technique 1: TF-IDF Vectorization
# Technique 2: Word2Vec Embeddings (averaged per document)
# Run: python src/feature_engineering.py
# ============================================================

import pandas as pd
import numpy as np
import joblib
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from gensim.models import Word2Vec

# ════════════════════════════════════════════════════════════
# TECHNIQUE 1 — TF-IDF
# Assigns importance scores to words based on how often
# they appear in a document vs the whole corpus.
# Great for keyword extraction and classification.
# ════════════════════════════════════════════════════════════

def build_tfidf(texts: list, max_features: int = 5000) -> TfidfVectorizer:
    """
    Fit a TF-IDF vectorizer on the provided texts.
    max_features: keep top N most important terms.
    ngram_range (1,2): captures single words AND pairs like 'action item'.
    """
    print("\n[1/2] Building TF-IDF Vectorizer...")
    tfidf = TfidfVectorizer(
        max_features=max_features,
        ngram_range=(1, 2),    # unigrams + bigrams
        sublinear_tf=True,     # log normalization
        min_df=2               # ignore very rare terms
    )
    tfidf.fit(texts)
    print(f"      ✅ Vocabulary size: {len(tfidf.vocabulary_):,} terms")
    return tfidf


def get_tfidf_features(tfidf: TfidfVectorizer, texts: list):
    """Transform texts into TF-IDF sparse matrix."""
    return tfidf.transform(texts)


# ════════════════════════════════════════════════════════════
# TECHNIQUE 2 — Word2Vec Embeddings
# Trains a Word2Vec model to learn semantic word vectors.
# Each document is represented as the average of its word vectors.
# Captures meaning — e.g. 'meeting' and 'conference' are close.
# ════════════════════════════════════════════════════════════

def build_word2vec(texts: list, vector_size: int = 100) -> Word2Vec:
    """
    Train a Word2Vec model on tokenized texts.
    vector_size: dimension of each word embedding.
    window: context window size.
    min_count: ignore words appearing fewer than N times.
    """
    print("\n[2/2] Training Word2Vec Embeddings...")
    tokenized = [text.split() for text in texts]
    model = Word2Vec(
        sentences=tokenized,
        vector_size=vector_size,
        window=5,
        min_count=2,
        workers=4,
        epochs=10
    )
    print(f"      ✅ Word2Vec vocabulary: {len(model.wv):,} words")
    print(f"         Vector dimensions : {vector_size}")
    return model


def get_doc_embedding(text: str, w2v_model: Word2Vec) -> np.ndarray:
    """
    Represent a document as the average of its word vectors.
    Words not in vocabulary are skipped.
    Returns a zero vector if no words are found.
    """
    tokens  = text.split()
    vectors = [w2v_model.wv[w] for w in tokens if w in w2v_model.wv]
    if vectors:
        return np.mean(vectors, axis=0)
    return np.zeros(w2v_model.vector_size)


def get_embedding_features(texts: list, w2v_model: Word2Vec) -> np.ndarray:
    """Transform a list of texts into a matrix of document embeddings."""
    return np.array([get_doc_embedding(t, w2v_model) for t in texts])


# ════════════════════════════════════════════════════════════
# BUILD & SAVE
# ════════════════════════════════════════════════════════════

def build_features():
    print("=" * 55)
    print("FEATURE ENGINEERING...")
    print("=" * 55)

    # Load processed data
    try:
        train_df = pd.read_csv("data/train_processed.csv")
    except FileNotFoundError:
        print("⚠️  data/train_processed.csv not found.")
        print("   Run: python src/preprocessing.py first.")
        return

    texts = train_df["dialogue_processed"].fillna("").tolist()

    # Build TF-IDF
    tfidf = build_tfidf(texts)

    # Build Word2Vec
    w2v = build_word2vec(texts)

    # Save models
    os.makedirs("models", exist_ok=True)
    joblib.dump(tfidf, "models/tfidf.pkl")
    w2v.save("models/word2vec.model")

    # Quick test
    sample = texts[0]
    tfidf_vec = get_tfidf_features(tfidf, [sample])
    w2v_vec   = get_doc_embedding(sample, w2v)

    print(f"\n✅ Feature engineering complete!")
    print(f"   TF-IDF vector shape  : {tfidf_vec.shape}")
    print(f"   Word2Vec embed shape : {w2v_vec.shape}")
    print(f"   Saved to: models/tfidf.pkl & models/word2vec.model")
    print("\n➡️  Next: python src/evaluation.py")


if __name__ == "__main__":
    build_features()
