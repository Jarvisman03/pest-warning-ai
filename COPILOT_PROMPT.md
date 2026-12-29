# VS Code GitHub Copilot Master Prompt (Copy & Paste into Copilot Chat)

Act as a senior Python + Full-Stack ML engineer helping me build and extend my B.Tech CSE Major Project: **AI-Based Pest Early Warning & Crop Risk Prediction System** (SIRT Bhopal).

## Project Scope & Architecture
1. **Target Crops:** We are developing this system specifically for **Cabbage** (*Brassica oleracea var. capitata*) and **Tomato** (*Solanum lycopersicum*) across Madhya Pradesh districts (Bhopal, Sagar, Jabalpur, Indore, Betul, Sehore).
2. **ML Pipeline (`ml/train_models.py`):**
   - Features: `temperature_c`, `humidity_pct`, `rainfall_7d_mm`, `thi_index`, `crop_type`, `crop_stage`, `region`.
   - Models: Compare **Random Forest** and **XGBoost** using 5-fold `StratifiedKFold` cross-validation and save to `models/pest_models.joblib`.
3. **Backend (`backend/app.py`):**
   - FastAPI + SQLite (`data/pest_warning.db` with `predictions` and `pest_records` tables).
   - `POST /api/v1/predict`: Returns Low/Medium/High risk, confidence, THI, likely pests (e.g. Diamondback Moth, Black Rot, Downy Mildew for Cabbage; Fruit Borer, Whitefly/ToLCV, Early/Late Blight for Tomato), and IPM-first cure advice.
   - `POST /api/v1/analyze-leaf`: Uses Pillow + NumPy `ExG` vegetation validation (`green_ratio >= 0.12`, `plant_ratio >= 0.42`) to reject non-crop images and classify leaf health.
4. **Frontend (`frontend/index.html`):**
   - Clean **green emerald theme** using Tailwind CSS + Chart.js, connected to `/api/v1/*` endpoints.

## Coding Rules for Copilot
- Keep all code modular, PEP 8 compliant, and free of paid API keys (use Open-Meteo for live weather with offline fallback).
- Never skip the non-crop rejection gate in image analysis or the IPM field-verification safeguard in predictions.
