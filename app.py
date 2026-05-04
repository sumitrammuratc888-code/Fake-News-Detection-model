# =============================================================================
# app.py — Fake News Detection System Flask Backend
# =============================================================================
# Routes:
#   GET  /          → serves the main HTML page
#   POST /predict   → accepts JSON {text: "..."}, returns prediction
# =============================================================================

import os
import re
import pickle
import logging

import nltk
import numpy as np
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
from flask import Flask, request, jsonify, render_template

# ─── Logging Setup ────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# ─── NLTK Resources ───────────────────────────────────────────────────────────
# Download silently if not already present (needed for first run on Render)
nltk.download("stopwords", quiet=True)
nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)

STOP_WORDS = set(stopwords.words("english"))
stemmer    = PorterStemmer()

# ─── Text Preprocessing ───────────────────────────────────────────────────────
def preprocess(text: str) -> str:
    """Mirror of the preprocessing used during training."""
    text = str(text).lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"<.*?>",                 " ", text)
    text = re.sub(r"[^a-z\s]",              " ", text)
    text = re.sub(r"\s+",                   " ", text).strip()
    tokens = text.split()
    tokens = [stemmer.stem(w) for w in tokens if w not in STOP_WORDS and len(w) > 2]
    return " ".join(tokens)

# ─── Flask App Init ───────────────────────────────────────────────────────────
app = Flask(__name__)

# ─── Load Saved Model & Vectorizer ───────────────────────────────────────────
MODEL_PATH      = os.path.join("model", "model.pkl")
VECTORIZER_PATH = os.path.join("model", "vectorizer.pkl")

if not os.path.exists(MODEL_PATH) or not os.path.exists(VECTORIZER_PATH):
    logger.error(
        "Model files not found! Please run: python train_model.py first."
    )
    raise FileNotFoundError(
        "model.pkl or vectorizer.pkl missing. Run train_model.py to generate them."
    )

with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

with open(VECTORIZER_PATH, "rb") as f:
    vectorizer = pickle.load(f)

logger.info("Model and vectorizer loaded successfully.")

# ─── Routes ──────────────────────────────────────────────────────────────────

@app.route("/", methods=["GET"])
def index():
    """Serve the main frontend page."""
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    """
    Accept a JSON body with a 'text' field.
    Returns:
        {
            "label":      "Fake" | "Real",
            "confidence": 0.97,       # model's probability for predicted class
            "fake_prob":  0.97,       # probability of being Fake
            "real_prob":  0.03        # probability of being Real
        }
    """
    try:
        data = request.get_json(force=True, silent=True)

        if not data or "text" not in data:
            return jsonify({"error": "Request body must be JSON with a 'text' key."}), 400

        raw_text = str(data["text"]).strip()

        # ── Minimum length guard ──
        if len(raw_text.split()) < 5:
            return jsonify({
                "error": "Please enter at least 5 words for a meaningful prediction."
            }), 400

        # ── Preprocess → Vectorize → Predict ──
        cleaned   = preprocess(raw_text)
        vec       = vectorizer.transform([cleaned])
        pred      = model.predict(vec)[0]           # 0 = Real, 1 = Fake
        proba     = model.predict_proba(vec)[0]     # [real_prob, fake_prob]

        real_prob = float(round(proba[0], 4))
        fake_prob = float(round(proba[1], 4))
        label     = "Fake" if pred == 1 else "Real"
        confidence = fake_prob if pred == 1 else real_prob

        logger.info(
            f"Prediction: {label}  (fake={fake_prob:.2%}, real={real_prob:.2%})"
        )

        return jsonify({
            "label":      label,
            "confidence": round(confidence * 100, 1),   # as percentage
            "fake_prob":  round(fake_prob * 100, 1),
            "real_prob":  round(real_prob * 100, 1),
        })

    except Exception as e:
        logger.exception("Unhandled error during prediction")
        return jsonify({"error": "Internal server error. Please try again."}), 500


# ─── Health Check ─────────────────────────────────────────────────────────────
@app.route("/health", methods=["GET"])
def health():
    """Simple health check endpoint for Render uptime monitoring."""
    return jsonify({"status": "healthy", "model": "Logistic Regression TF-IDF"})


# ─── Entry Point ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
