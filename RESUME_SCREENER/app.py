"""Resume Screener — Minimal FastAPI + Vanilla HTML/CSS/JS Server."""

from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from screener import extract_text, predict_category

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
MAX_FILE_BYTES = 5 * 1024 * 1024  # 5 MB

app = FastAPI(title="Resume Screener API", version="2.0.0")


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/predict")
async def predict(
    file: UploadFile | None = File(default=None),
    text: str | None = Form(default=None),
) -> dict[str, object]:
    """Predict a resume's job category from an uploaded PDF/TXT or pasted text."""
    if file is not None and file.filename:
        data = await file.read()
        if not data:
            raise HTTPException(status_code=400, detail="The uploaded file is empty.")
        if len(data) > MAX_FILE_BYTES:
            raise HTTPException(status_code=413, detail="File must be smaller than 5 MB.")
        try:
            resume_text = extract_text(file.filename, data)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail="Could not read the uploaded file.") from exc
        source = file.filename
    elif text and text.strip():
        resume_text = text.strip()
        source = "pasted text"
    else:
        raise HTTPException(status_code=400, detail="Upload a PDF/TXT file or paste resume text.")

    try:
        category = predict_category(resume_text)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        "category": category,
        "source": source,
        "word_count": len(resume_text.split()),
    }


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
