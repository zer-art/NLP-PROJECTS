# Resume Screener

A lightweight NLP application that classifies resumes into 25+ job categories using **TF-IDF vectorization** and a **OneVsRest K-Nearest Neighbors (KNN)** classifier, served through a minimal **FastAPI + vanilla HTML/CSS/JS** web app (no Django or frontend frameworks).

## How It Works

1. **Text Extraction (`screener.py`):** Extracts text from uploaded `.pdf` or `.txt` files (or accepts pasted text directly).
2. **Preprocessing:** Removes URLs and punctuation, converts text to lowercase, and filters out English stopwords via NLTK.
3. **Vectorization:** Transforms cleaned text using the saved `tfidf_vectorizer.pkl`.
4. **Classification:** Predicts the category ID with `resume_model.pkl` (`OneVsRestClassifier(KNeighborsClassifier())`) and maps it back to the role name with `encoder.pkl`.
5. **Web UI (`static/`):** Plain HTML, CSS, and JavaScript using `fetch()` against `POST /api/predict`.

## Project Structure

```text
RESUME_SCREENER/
├── app.py                  # Minimal FastAPI server (API + static files)
├── screener.py             # Text cleaning, extraction, and prediction helpers
├── evaluate_screener.py    # Training & evaluation script
├── SCREENER.ipynb          # Exploratory notebook
├── UpdatedResumeDataSet.csv
├── models/                 # Saved model, TF-IDF vectorizer, and label encoder
│   ├── resume_model.pkl
│   ├── tfidf_vectorizer.pkl
│   └── encoder.pkl
├── static/                 # Vanilla HTML/CSS/JS interface
│   ├── index.html
│   ├── styles.css
│   └── app.js
└── requirements.txt
```

## Quick Start

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Run the web app:**
   ```bash
   uvicorn app:app --reload
   ```
   Open [http://localhost:8000](http://localhost:8000).

3. **Re-run model evaluation (optional):**
   ```bash
   python evaluate_screener.py
   ```

## Evaluation Metrics

> [!NOTE]
> Metrics are measured on a small static 80/20 split of 962 resumes (`random_state=42`). This is not cross-validated on a large external benchmark.

| Metric | Value | Details |
| :--- | :--- | :--- |
| **Overall Accuracy** | **98.45%** | 20% test set (193 samples) |
| **Dataset Size** | 962 | Total resumes in `UpdatedResumeDataSet.csv` |
| **Train / Test Split** | 80 / 20 | `random_state=42` |
| **Macro Avg F1** | 0.98 | Balanced across classes |

## Contact

- **Author:** Pawan Parida
- **GitHub:** [@zer-art](https://github.com/zer-art)
- **LinkedIn:** [pawan-parida-60134b276](https://www.linkedin.com/in/pawan-parida-60134b276/)
