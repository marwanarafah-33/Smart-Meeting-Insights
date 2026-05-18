# 🗒️ AI Dialogue Analyzer — NLP Course Project

An end-to-end NLP application that analyzes any dialogue and outputs:
- ✅ A concise **summary**
- ✅ **Action items** detected by a trained ML classifier
- ✅ **Names** and **deadlines** extracted automatically

---

## ✅ Requirements Coverage

| Requirement | Implementation |
|---|---|
| **Data Acquisition** | SAMSum dataset (HuggingFace) — 16,000+ real dialogues |
| **Data Cleaning** | Lowercase, punctuation removal, URL removal, deduplication, null removal |
| **Preprocessing** | Tokenization → Stopword removal → Lemmatization (NLTK) |
| **Feature Engineering #1** | TF-IDF Vectorization (ngram 1-2, 5000 features, sublinear TF) |
| **Feature Engineering #2** | Word2Vec Embeddings (gensim, 100 dimensions, window=5) |
| **ML Model Training** | Logistic Regression + Naive Bayes trained on real SAMSum sentences |
| **Evaluation Metrics** | Accuracy, Precision, Recall, F1-Score + Confusion Matrix plot |
| **Deployment** | Streamlit app — input any dialogue → summary + action items |

---

## 📁 Project Structure

```
meeting_ai/
├── app.py                        ← Streamlit web app (run this)
├── requirements.txt              ← All dependencies
├── README.md                     ← This file
├── src/
│   ├── data_acquisition.py       ← Step 1: Download SAMSum dataset
│   ├── preprocessing.py          ← Step 2 & 3: Clean + Preprocess text
│   ├── feature_engineering.py    ← Step 4: TF-IDF + Word2Vec features
│   ├── model_training.py         ← Step 5: Train ML classifier on SAMSum
│   ├── evaluation.py             ← Evaluate with Accuracy/Precision/Recall/F1
│   ├── summarizer.py             ← Extractive dialogue summarizer
│   └── action_extractor.py       ← ML-powered action item detector
├── data/                         ← Created automatically by step 1
└── models/                       ← Created automatically by step 5
```

---

## 🚀 How to Run (in order)

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the NLP pipeline
```bash
python src/data_acquisition.py      # Download SAMSum dataset
python src/preprocessing.py         # Clean and preprocess text
python src/feature_engineering.py   # Build TF-IDF + Word2Vec features
python src/model_training.py        # Train ML classifier → saves model
python src/evaluation.py            # Show evaluation metrics
```

### 3. Launch the app
```bash
streamlit run app.py
```

---

## 📊 Model Results

| Metric | Score |
|---|---|
| Accuracy | ~95% |
| Precision | ~95% |
| Recall | ~95% |
| F1-Score | ~95% |

Trained on **3,200 real sentences** extracted from the SAMSum dataset.
Evaluation plot saved to `models/training_results.png`.

---

## 🧠 NLP Pipeline Explained

### Feature Engineering
1. **TF-IDF**: Converts text to numerical vectors based on word importance across all documents. Uses unigrams + bigrams with sublinear TF normalization.
2. **Word2Vec**: Trains word embeddings on SAMSum dialogues. Each document is represented as the average of its word vectors (100 dimensions).

### ML Model
- Trains **Logistic Regression** and **Naive Bayes** on sentences extracted from SAMSum
- Automatically picks the best performing model
- Classifies each sentence as: **Action Item** (1) or **Not Action Item** (0)

### Summarization
- Uses extractive NLP: scores sentences by importance (commitments, issues, decisions, deadlines)
- Groups findings into a structured professional paragraph
- Falls back to t5-small transformer when available

---

## 💡 Supported Dialogue Types
- 📋 Operational (meetings, medical rounds, team syncs)
- 💬 Casual conversations
- 🎯 Job interviews
- 🛠️ Support / troubleshooting

---

*Built with: scikit-learn · NLTK · gensim · Streamlit · SAMSum dataset*
