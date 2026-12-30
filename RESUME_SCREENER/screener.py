"""Resume Screener ML/NLP helpers (TF-IDF + OneVsRest KNN).

Handles PDF/TXT extraction, text cleaning, and role prediction using the
saved scikit-learn pipeline artifacts in ./models/.
"""

from io import BytesIO
from pathlib import Path
import pickle
import re

import nltk
import PyPDF2
from nltk.corpus import stopwords

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"

nltk.download("stopwords", quiet=True)
ENGLISH_STOPWORDS = set(stopwords.words("english"))

# Load trained artifacts once at startup
with open(MODELS_DIR / "resume_model.pkl", "rb") as f:
    MODEL = pickle.load(f)
with open(MODELS_DIR / "tfidf_vectorizer.pkl", "rb") as f:
    VECTORIZER = pickle.load(f)
with open(MODELS_DIR / "encoder.pkl", "rb") as f:
    LABEL_ENCODER = pickle.load(f)


def clean_text(text: str) -> str:
    """Remove URLs and punctuation, lowercase, and drop English stopwords."""
    text = re.sub(r"http[s]?://\S+|www\.\S+", "", text)
    text = re.sub(r"[^\w\s]", "", text, flags=re.UNICODE)
    words = [word for word in text.lower().split() if word not in ENGLISH_STOPWORDS]
    return " ".join(words)


def extract_text_from_pdf(data: bytes) -> str:
    """Extract concatenated text from all pages of a PDF file."""
    reader = PyPDF2.PdfReader(BytesIO(data))
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def extract_text_from_txt(data: bytes) -> str:
    """Decode a plain-text resume using UTF-8 with Latin-1 fallback."""
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return data.decode("latin-1")


def extract_text(filename: str, data: bytes) -> str:
    """Extract text from a supported resume upload (.pdf or .txt)."""
    extension = Path(filename).suffix.lower()
    if extension == ".pdf":
        return extract_text_from_pdf(data)
    if extension == ".txt":
        return extract_text_from_txt(data)
    raise ValueError("Unsupported file type. Please upload a PDF or TXT file.")


def predict_category(resume_text: str) -> str:
    """Clean, vectorize, and predict the job category for resume text."""
    cleaned = clean_text(resume_text)
    if not cleaned:
        raise ValueError("No readable text was found in the resume.")
    vector = VECTORIZER.transform([cleaned]).toarray()
    predicted_id = MODEL.predict(vector)
    return str(LABEL_ENCODER.inverse_transform(predicted_id)[0])
