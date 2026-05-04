# 🛡️ FakeShield — AI-Powered Fake News Detection System

> Detect misinformation instantly using NLP and Machine Learning

[![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)](https://python.org)
[![Flask](https://img.shields.io/badge/Flask-3.0-lightgrey?logo=flask)](https://flask.palletsprojects.com)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.5-orange?logo=scikit-learn)](https://scikit-learn.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE)

---

## 📌 Overview

FakeShield is a full-stack machine learning web application that classifies news articles as **Real** or **Fake** using:

- **NLP preprocessing** via NLTK (stopword removal, Porter stemming)
- **TF-IDF Vectorization** (50,000 features, unigrams + bigrams)
- **Logistic Regression** classifier (~95% accuracy on WELFake dataset)
- **Flask REST API** backend
- **Glassmorphism dark UI** with animated confidence visualization

---

## 🗂️ Project Structure

```
Fake News Detection System/
├── dataset/                 # Place WELFake_Dataset.csv here
├── model/                   # Auto-generated .pkl files
├── static/
│   ├── css/style.css        # Dark glassmorphism UI
│   └── js/script.js         # Async fetch + animations
├── templates/
│   └── index.html           # Main SPA
├── train_model.py           # ML training pipeline
├── app.py                   # Flask backend
├── requirements.txt
├── Procfile                 # For Render deployment
└── README.md
```

---

## ⚙️ Quick Start (Local)

### 1. Clone and install dependencies
```bash
git clone https://github.com/YOUR_USERNAME/fake-news-detector.git
cd fake-news-detector
pip install -r requirements.txt
```

### 2. Add dataset (optional but recommended)
Download **WELFake_Dataset.csv** from [Kaggle](https://www.kaggle.com/datasets/saurabhshahane/fake-news-classification) and place it in the `dataset/` folder.

> If the dataset is missing, the script auto-generates a synthetic dataset for demonstration.

### 3. Train the model
```bash
python train_model.py
```
This creates `model/model.pkl` and `model/vectorizer.pkl`.

### 4. Run the Flask server
```bash
python app.py
```
Open `http://localhost:5000` in your browser.

---

## 🧠 Model Details

| Component       | Details                                |
|----------------|----------------------------------------|
| Dataset        | WELFake (72,134 articles, 2 classes)   |
| Vectorizer     | TF-IDF · 50K features · bigrams        |
| Algorithm      | Logistic Regression (C=5, lbfgs)       |
| Train/Test     | 80% / 20% stratified split             |
| Accuracy       | ~95% on held-out test set              |

---

## 🚀 Deployment on Render

### Step 1: Push to GitHub
```bash
git init
git add .
git commit -m "Initial commit: Fake News Detection System"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/fake-news-detector.git
git push -u origin main
```

### Step 2: Set up on Render
1. Go to [render.com](https://render.com) → **New Web Service**
2. Connect your GitHub repository
3. Set the following:
   - **Build Command:** `pip install -r requirements.txt && python train_model.py`
   - **Start Command:** `gunicorn app:app`
   - **Environment:** Python 3
4. Click **Deploy** — your app will be live in ~3 minutes!

> **Note:** Since `.pkl` files are gitignored, the Build Command also runs `train_model.py` on Render to generate the model in-container. If you have a large dataset, consider committing the `.pkl` files (remove from `.gitignore`) to save build time.

---

## 🔌 API Reference

### `POST /predict`
```json
// Request
{ "text": "Your news article text here..." }

// Response
{
  "label":      "Fake",
  "confidence": 97.3,
  "fake_prob":  97.3,
  "real_prob":  2.7
}
```

### `GET /health`
```json
{ "status": "healthy", "model": "Logistic Regression TF-IDF" }
```

---

## 📄 License
MIT © 2024 — Built for educational purposes.

> ⚠️ This tool is not a substitute for professional fact-checking. Always verify news through multiple reliable sources.
