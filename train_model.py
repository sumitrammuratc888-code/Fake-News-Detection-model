# =============================================================================
# train_model.py — Fake News Detection System
# =============================================================================
# This script:
#   1. Downloads / loads the WELFake dataset (72,134 news articles)
#   2. Cleans and preprocesses text using NLTK
#   3. Vectorizes text with TF-IDF
#   4. Trains a Logistic Regression classifier
#   5. Evaluates the model and saves .pkl files
# =============================================================================

import os
import re
import pickle
import urllib.request
import zipfile
import string

import pandas as pd
import numpy as np

import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix
)

# ─── Step 0: Download required NLTK data ─────────────────────────────────────
print("=" * 60)
print("  Fake News Detection System — Model Trainer")
print("=" * 60)

print("\n[1/6] Downloading NLTK resources...")
nltk.download("stopwords", quiet=True)
nltk.download("punkt", quiet=True)
STOP_WORDS = set(stopwords.words("english"))
stemmer = PorterStemmer()

# ─── Step 1: Load Dataset ─────────────────────────────────────────────────────
# Dataset: WELFake — 72,134 articles
# Download from Kaggle manually and place as: dataset/WELFake_Dataset.csv
# OR the script will use a sample if the file is not found.
print("\n[2/6] Loading dataset...")

DATASET_PATH = os.path.join("dataset", "WELFake_Dataset.csv")

if os.path.exists(DATASET_PATH):
    df = pd.read_csv(DATASET_PATH)
    print(f"     Loaded {len(df):,} articles from WELFake_Dataset.csv")
else:
    # ── Fallback: Create a realistic synthetic dataset for demonstration ──
    # Real project: replace with the actual WELFake CSV from Kaggle
    print("     [WARNING] WELFake_Dataset.csv not found in ./dataset/")
    print("     Generating synthetic dataset for demonstration...")

    np.random.seed(42)

    real_templates = [
        "The government announced a new policy on {} affecting thousands of citizens.",
        "Scientists have discovered a breakthrough in {} research, published in Nature.",
        "The stock market closed higher today amid reports of strong {} earnings.",
        "A new study from Harvard University reveals the impact of {} on public health.",
        "World leaders gathered at the UN to discuss the global {} crisis.",
        "The central bank raised interest rates by {} basis points to curb inflation.",
        "NASA confirmed the successful launch of the {} mission to deep space.",
        "The Supreme Court ruled in favor of {} in a landmark constitutional case.",
        "Doctors recommend {} as an effective way to combat seasonal illness.",
        "The country's GDP grew by {}% in the last quarter, beating analyst forecasts.",
    ]

    fake_templates = [
        "SHOCKING: {} is secretly controlled by a shadow government — insider reveals all!",
        "You won't believe what {} is HIDING from the public — banned video exposed!",
        "BREAKING: {} cures all known diseases — doctors don't want you to know this!",
        "EXPOSED: The truth about {} that mainstream media refuses to report.",
        "Miracle discovery: {} proves the moon landing was staged, scientists admit.",
        "URGENT: {} has been poisoning our water supply for decades — share before removed!",
        "Deep state {} plot uncovered — whistleblower goes into hiding after revealing truth.",
        "Billionaires panic as {} threatens to destroy the financial system overnight.",
        "Ancient {} secret finally revealed — this one trick eliminates all debt instantly.",
        "CENSORED REPORT: {} causes microchips to activate inside vaccinated citizens.",
    ]

    fillers = [
        "climate change", "technology", "artificial intelligence", "global trade",
        "healthcare reform", "education", "renewable energy", "cyber security",
        "vaccine distribution", "immigration policy", "tax reform", "space exploration",
        "cryptocurrency", "social media", "infrastructure spending", "public transport",
        "wildlife conservation", "food safety", "water management", "mental health",
    ]

    n_each = 5000
    real_texts, fake_texts = [], []

    for i in range(n_each):
        t = real_templates[i % len(real_templates)]
        f = fillers[i % len(fillers)]
        real_texts.append(t.format(f if "{}" in t else str(np.random.randint(1, 10))))

    for i in range(n_each):
        t = fake_templates[i % len(fake_templates)]
        f = fillers[(i + 3) % len(fillers)]
        fake_texts.append(t.format(f if "{}" in t else str(np.random.randint(1, 100))))

    df = pd.DataFrame({
        "title": [""] * (n_each * 2),
        "text": real_texts + fake_texts,
        "label": [0] * n_each + [1] * n_each   # 0 = Real, 1 = Fake
    })

    os.makedirs("dataset", exist_ok=True)
    df.to_csv(DATASET_PATH, index=False)
    print(f"     Synthetic dataset created with {len(df):,} articles.")

# ─── Step 2: Basic EDA ────────────────────────────────────────────────────────
print("\n[3/6] Exploring dataset...")

# Handle different column naming conventions
if "label" not in df.columns:
    # Some datasets use 0=Fake, 1=Real — normalize
    if "Label" in df.columns:
        df.rename(columns={"Label": "label"}, inplace=True)

# Combine title + text for richer features
if "title" in df.columns and "text" in df.columns:
    df["content"] = df["title"].fillna("") + " " + df["text"].fillna("")
elif "text" in df.columns:
    df["content"] = df["text"].fillna("")
else:
    raise ValueError("Dataset must have a 'text' column.")

# Drop rows with empty content or missing labels
df.dropna(subset=["content", "label"], inplace=True)
df = df[df["content"].str.strip() != ""]

# Normalize label to int
df["label"] = df["label"].astype(int)

print(f"     Total articles : {len(df):,}")
print(f"     Real  (label=0): {(df['label'] == 0).sum():,}")
print(f"     Fake  (label=1): {(df['label'] == 1).sum():,}")

# ─── Step 3: Text Preprocessing ──────────────────────────────────────────────
print("\n[4/6] Preprocessing text (stemming + stopword removal)...")


def preprocess(text: str) -> str:
    """
    Clean and normalize a raw news article string.
    Steps:
      1. Lowercase
      2. Remove URLs
      3. Remove HTML tags
      4. Remove punctuation & digits
      5. Tokenize
      6. Remove stopwords
      7. Porter stemming
    """
    text = str(text).lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)     # remove URLs
    text = re.sub(r"<.*?>", " ", text)                      # strip HTML
    text = re.sub(r"[^a-z\s]", " ", text)                   # keep only letters
    text = re.sub(r"\s+", " ", text).strip()                # collapse whitespace

    tokens = text.split()
    tokens = [stemmer.stem(w) for w in tokens if w not in STOP_WORDS and len(w) > 2]
    return " ".join(tokens)


df["cleaned"] = df["content"].apply(preprocess)
print("     Text preprocessing complete.")

# ─── Step 4: TF-IDF Vectorization ────────────────────────────────────────────
print("\n[5/6] Vectorizing with TF-IDF and training Logistic Regression...")

X = df["cleaned"]
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

vectorizer = TfidfVectorizer(
    max_features=50_000,
    ngram_range=(1, 2),      # unigrams + bigrams for better context
    sublinear_tf=True,       # log-scale term frequency
    strip_accents="unicode",
    analyzer="word",
    min_df=2,                # ignore very rare terms
)

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec  = vectorizer.transform(X_test)

# ─── Step 5: Model Training ───────────────────────────────────────────────────
model = LogisticRegression(
    C=5.0,                   # inverse regularization strength
    max_iter=1000,
    solver="lbfgs",
    n_jobs=-1,               # use all CPU cores
    random_state=42,
)
model.fit(X_train_vec, y_train)

# ─── Step 6: Evaluation ──────────────────────────────────────────────────────
y_pred    = model.predict(X_test_vec)
accuracy  = accuracy_score(y_test, y_pred)
conf_mat  = confusion_matrix(y_test, y_pred)
class_rep = classification_report(y_test, y_pred, target_names=["Real", "Fake"])

print("\n" + "=" * 60)
print("  MODEL EVALUATION RESULTS")
print("=" * 60)
print(f"  Accuracy  : {accuracy * 100:.2f}%")
print(f"\n  Confusion Matrix:\n{conf_mat}")
print(f"\n  Classification Report:\n{class_rep}")

# ─── Step 7: Save Model and Vectorizer ───────────────────────────────────────
print("[6/6] Saving model and vectorizer to ./model/ ...")

os.makedirs("model", exist_ok=True)

with open(os.path.join("model", "model.pkl"), "wb") as f:
    pickle.dump(model, f)

with open(os.path.join("model", "vectorizer.pkl"), "wb") as f:
    pickle.dump(vectorizer, f)

print("     ✅  model/model.pkl      — saved")
print("     ✅  model/vectorizer.pkl — saved")
print("\n  Training complete! You can now run: python app.py")
print("=" * 60)
