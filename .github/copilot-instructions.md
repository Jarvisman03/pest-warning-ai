# GitHub Copilot Instructions — AI Pest Early Warning System
- Focus crops: **Cabbage** (`Brassica oleracea var. capitata`) and **Tomato** (`Solanum lycopersicum`).
- Backend: Python 3.10+, FastAPI, SQLite3 (`data/pest_warning.db`), Scikit-learn Random Forest & XGBoost (`models/pest_models.joblib`).
- Image Receiver (`/api/v1/analyze-leaf`): Always enforce the Excess Green (`ExG = 2*G - R - B`) vegetation gate (`green_ratio >= 0.12` and `plant_ratio >= 0.42`) to reject non-crop images before computing green/yellow/brown percentages.
- Frontend: Green emerald Tailwind theme (`frontend/index.html`) calling `/api/v1/*` endpoints.
- Safety: Every prediction response must include the IPM-first advisory disclaimer reminding users to verify field thresholds before spraying.
