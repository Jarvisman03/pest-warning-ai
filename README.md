# AI-Based Pest Early Warning & Crop Risk Prediction System (Cabbage & Tomato)

## Project Structure
- `ml/train_models.py` — Trains Random Forest & XGBoost on Cabbage & Tomato data (5-fold Stratified CV) and saves `models/pest_models.joblib`.
- `backend/app.py` — FastAPI server with SQLite persistence, Open-Meteo live weather fetch, ML risk inference, and ExG Leaf Image Receiver.
- `frontend/index.html` — Green-themed responsive web dashboard served at `/`.
- `.github/copilot-instructions.md` & `COPILOT_PROMPT.md` — Ready-to-use instructions and prompt for VS Code GitHub Copilot.

## Quick Setup in VS Code
```bash
python -m venv venv
# Windows: venv\Scripts\activate
# macOS/Linux: source venv/bin/activate
pip install -r requirements.txt

# 1. Train & save Random Forest + XGBoost models
python ml/train_models.py

# 2. Run the FastAPI backend + frontend
uvicorn backend.app:app --reload --port 8000
```
Open `http://127.0.0.1:8000` in your browser.
