import base64, io, json
from pathlib import Path

import librosa
import numpy as np
import torch
from PIL import Image

from .model_def import GenreCNN

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
cfg = json.loads((MODEL_DIR / "config.json").read_text())

CLASSES = cfg["classes"]
SR, CHUNK_SEC = cfg["sample_rate"], cfg["chunk_seconds"]
N_FFT, HOP, N_MELS = cfg["n_fft"], cfg["hop_length"], cfg["n_mels"]
MEAN, STD = cfg["mean"], cfg["std"]
CLIP_SEC = 30                                       # training used 30-second clips

model = GenreCNN(len(CLASSES))
model.load_state_dict(torch.load(MODEL_DIR / "model.pt", map_location="cpu", weights_only=True))
model.eval()                                        # turns off dropout, fixes batch-norm statistics

# colour map for the spectrogram picture (dark -> purple -> orange -> pale yellow)
_anchors = np.array([[0, 0, 4], [80, 18, 123], [182, 54, 121], [251, 136, 97], [252, 253, 191]], dtype=np.float32)
_xs = np.linspace(0, 255, len(_anchors))
LUT = np.stack([np.interp(np.arange(256), _xs, _anchors[:, c]) for c in range(3)], axis=1).astype(np.uint8)


def load_clip(path):
    total = librosa.get_duration(path=path)
    # FMA clips are 30 s. For a full-length song, take the middle 30 s; for a clip, start at 0.
    offset = (total - CLIP_SEC) / 2 if total > CLIP_SEC + 1 else 0.0
    y, _ = librosa.load(path, sr=SR, mono=True, offset=offset, duration=CLIP_SEC)
    return y, offset


def to_chunks(y):
    chunk_len = SR * CHUNK_SEC                      # 66,150 samples
    chunks = []
    for start in range(0, len(y) - chunk_len + 1, chunk_len):
        mel = librosa.feature.melspectrogram(
            y=y[start:start + chunk_len], sr=SR, n_fft=N_FFT, hop_length=HOP, n_mels=N_MELS)
        chunks.append(librosa.power_to_db(mel, ref=np.max).astype(np.float32))   # (128, 130)
    return chunks


def spectrogram_png(y):
    mel = librosa.feature.melspectrogram(y=y, sr=SR, n_fft=N_FFT, hop_length=HOP, n_mels=N_MELS)
    db = librosa.power_to_db(mel, ref=np.max)                                    # about -80..0 dB
    gray = (np.clip((db + 80) / 80, 0, 1) * 255).astype(np.uint8)[::-1]          # low frequencies at the bottom
    buf = io.BytesIO()
    Image.fromarray(LUT[gray]).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


@torch.no_grad()
def predict_file(path):
    y, offset = load_clip(path)
    if len(y) < SR * CHUNK_SEC:
        raise ValueError("audio is shorter than 3 seconds")
    if float(np.abs(y).max()) < 1e-4:
        raise ValueError("audio is silent")

    chunks = to_chunks(y)
    x = torch.from_numpy((np.stack(chunks) - MEAN) / STD).float().unsqueeze(1)   # (n, 1, 128, 130)
    chunk_probs = torch.softmax(model(x), dim=1).numpy()                         # (n, n_classes)
    probs = chunk_probs.mean(axis=0)                                             # per-song average

    order = np.argsort(-probs)[:3]
    return {
        "classes": CLASSES, 
        "top": [{"label": CLASSES[i], "prob": float(probs[i])} for i in order],
        "probs": {c: float(p) for c, p in zip(CLASSES, probs)},
        "chunks": chunk_probs.round(4).tolist(),
        "chunk_seconds": CHUNK_SEC,
        "clip_start_seconds": float(offset),
        "clip_seconds": float(len(y) / SR),
        "spectrogram_png": spectrogram_png(y),
    }