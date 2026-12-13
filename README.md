# Underground Music Genre Classifier

A web app that predicts which of 5 underground styles a track belongs to: Ambient Electronic, Chip Music, IDM, Indie-Rock or Punk. A small CNN, trained in PyTorch on the [Free Music Archive (FMA)](https://github.com/mdeff/fma) dataset, classifies the audio from its mel-spectrogram.

![Web app screenshot](docs/images/app-screenshot.png)
<!-- PLACEHOLDER: screenshot of the web app showing a prediction -->

![Demo](docs/images/demo.gif)
<!-- PLACEHOLDER: short GIF of uploading a song and getting a result -->

## Architecture

```
React + TypeScript (Vite)  ->  Hono API  ->  FastAPI ML service  ->  PyTorch model
```

1. The front end sends an audio file to `/api/predict`.
2. The Hono API validates the file and forwards it to the ML service at `/predict`.
3. The ML service runs the model and returns class probabilities and visualization data.

## Project structure

```
.
├── frontend/        # React, TypeScript and Vite UI
├── backend/         # Hono API (Node.js, TypeScript)
└── ml_service/      # FastAPI inference service
    ├── app/         # endpoints, preprocessing, model architecture
    └── models/      # config.json and trained weights (model.pt)
```

## Getting started

You need Python 3, Node.js 22 and pnpm. Use three terminals, each starting from the project root.

```bash
# terminal 1: ML service (port 8000)
cd ml_service
pip install -r requirement.txt
uvicorn app.main:app --port 8000

# terminal 2: API
cd backend
pnpm install
pnpm dev

# terminal 3: front end
cd frontend
npm install
npm run dev
```

Open the address that Vite prints. The API looks for the ML service at `http://localhost:8000`; set `ML_SERVICE_URL` to change it.

## Model

1. Audio is loaded as mono at 22,050 Hz and cut into 3-second chunks.
2. Each chunk becomes a mel-spectrogram in decibels (128 mel bands x 130 frames, FFT size 2048, hop length 512).
3. A CNN classifies each chunk: four convolution blocks (32, 64, 128, 128 channels), global average pooling, dropout 0.3 and one linear layer.
4. The track's prediction is the average of its chunk probabilities.

**Training:** Adam (learning rate 1e-3, weight decay 1e-4), cosine learning rate schedule, 30 epochs, SpecAugment. The 5-style model also uses a class-weighted loss and keeps the epoch with the best validation balanced accuracy. Normalization statistics come from training data only.

### Test results

| Model | Balanced accuracy (556 tracks) |
|---|---|
| Random guessing | 20.0% |
| MFCC + logistic regression | TODO |
| **CNN** | **65.7%** |

![Confusion matrix](docs/images/confusion-5-styles.png)
<!-- PLACEHOLDER: confusion matrix for the test set -->

| Style | Precision | Recall | F1 | Tracks | Most common mistake |
|---|---|---|---|---|---|
| Ambient Electronic | 0.47 | 0.71 | 0.57 | 72 | IDM (15) |
| Chip Music | 0.95 | 0.71 | 0.82 | 105 | IDM (19) |
| IDM | 0.52 | 0.48 | 0.50 | 79 | Ambient Electronic (36) |
| Indie-Rock | 0.48 | 0.79 | 0.59 | 99 | Punk (11) |
| Punk | 0.90 | 0.59 | 0.71 | 201 | Indie-Rock (78) |

### Training data

5,329 tracks from `fma_medium`, using FMA's official training, validation and test splits. This repository contains the web app only; the training code is kept separately.

## Limitations

- The model always answers with one of its five styles, even for unrelated music.
- IDM and Ambient Electronic are often confused, as are Punk and Indie-Rock.
- Tracks tagged with two or more of the five styles were excluded from training and testing, which makes the task cleaner than real listening.
- The test set is small, and the result comes from a single training run.

## Acknowledgements

Defferrard, M., Benzi, K., Vandergheynst, P., and Bresson, X. "FMA: A Dataset for Music Analysis." ISMIR 2017.