# PosePerfect AI

ML-Based Photography Pose Evaluation and Outline-Based Pose Recommendation System.

## Overview

PosePerfect AI analyzes full-body photographs (uploaded or captured via webcam), detects 33 human body landmarks using MediaPipe Pose, evaluates pose quality (0–100) using a trained Machine Learning model, recommends a style-matched improved pose, and renders the recommended pose as a **clean full-body white contour outline** alongside the original photo—with an interactive **View Overlay** comparison mode.

## Tech Stack

- **Frontend:** React 18, TypeScript, Vite, Tailwind CSS, Framer Motion, Axios, Lucide Icons
- **Backend:** Python, FastAPI, Uvicorn, OpenCV, MediaPipe Pose, SQLite (`aiosqlite`)
- **Machine Learning:** Scikit-learn (`RandomForestRegressor` / `MLPRegressor`), NumPy, SciPy, Joblib

## Project Structure

```
ML Project/
├── backend/
│   ├── app/
│   │   ├── api/routes.py               # FastAPI endpoints
│   │   ├── data/reference_poses.json   # Curated reference pose dataset
│   │   ├── database/db.py              # Async SQLite persistence
│   │   ├── ml/
│   │   │   ├── train_evaluator.py      # ML training & evaluation pipeline
│   │   │   └── train_similarity.py     # Siamese-style similarity model
│   │   ├── models/
│   │   │   ├── body_model.py           # Human body proportions
│   │   │   ├── feature_extractor.py    # Joint angles, alignment, symmetry features
│   │   │   ├── outline_generator.py    # Full-body contour & overlay generator
│   │   │   ├── pose_detector.py        # MediaPipe Pose landmark detection
│   │   │   ├── pose_evaluator.py       # ML pose quality scorer
│   │   │   └── pose_recommender.py     # Reference pose matching
│   │   ├── utils/image_utils.py
│   │   ├── config.py
│   │   └── main.py
│   ├── requirements.txt
│   └── run.py
└── frontend/
    ├── src/
    │   ├── components/
    │   ├── pages/
    │   ├── services/api.ts
    │   ├── types/index.ts
    │   ├── App.tsx
    │   └── main.tsx
    ├── package.json
    └── vite.config.ts
```

## Running the Application

### 1. Backend (Port 8000)

```powershell
cd "backend"
python -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt
.\venv\Scripts\python.exe -m app.ml.train_evaluator
.\venv\Scripts\python.exe run.py
```

### 2. Frontend (Port 5173)

```powershell
cd "frontend"
npm.cmd install
npm.cmd run dev
```

Open `http://localhost:5173` in your browser.
