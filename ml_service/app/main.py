import logging, os, tempfile

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel

from .inference import CLASSES, predict_file

log = logging.getLogger("ml-service")
MAX_BYTES = 25 * 1024 * 1024
ALLOWED = {".mp3", ".wav", ".flac", ".ogg"}


class Pred(BaseModel):
    label: str
    prob: float


class PredictResponse(BaseModel):
    classes: list[str] 
    top: list[Pred]
    probs: dict[str, float]
    chunks: list[list[float]]
    chunk_seconds: int
    clip_start_seconds: float
    clip_seconds: float
    spectrogram_png: str


app = FastAPI(title="genre-ml-service")


@app.get("/health")
def health():
    return {"status": "ok", "classes": CLASSES}


@app.post("/predict", response_model=PredictResponse)
def predict(file: UploadFile = File(...)):          # plain `def`, not `async def` (see note below)
    ext = os.path.splitext(file.filename or "")[1].lower()
    if ext not in ALLOWED:
        raise HTTPException(400, f"unsupported file type {ext!r}")
    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "file too large")

    fd, path = tempfile.mkstemp(suffix=ext)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        return predict_file(path)
    except ValueError as e:                          # our own checks: too short, silent
        raise HTTPException(422, str(e))
    except Exception:
        log.exception("prediction failed")
        raise HTTPException(400, "could not decode audio")
    finally:
        os.remove(path)