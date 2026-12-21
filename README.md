# SMARTTRANSIT AI — React and FastAPI web application

This is a separate Netlify-ready web client for the existing SMARTTRANSIT AI
project. The original Streamlit application, model files, data files, and
preprocessing/prediction modules remain in place.

## What is included

- React + Vite responsive dashboard: overview, prediction center, model
  comparison, historical analytics, and project information.
- FastAPI backend in `backend/main.py`, using the existing
  `app.data_loader` and `app.prediction_engine` code.
- The saved `models/random_forest.joblib` is the only model used for new
  predictions. Missing optional Prophet/LSTM artifacts and missing saved
  forecasts are reported as unavailable; no synthetic model output is created.
- Existing holdout files are shown as **saved historical forecasts**, not live
  predictions.
- Demonstration data is labelled. No live GPS, vehicle, or weather feed is
  connected.

## Requirements

- Python 3.11
- Node.js 20.19+ and npm
- Existing project artifacts, especially:
  - `models/random_forest.joblib`
  - `models/random_forest_encoders.joblib`
  - `data/processed/cleaned_transit_data.csv`, or
    `data/deployment_sample.csv` if the full processed CSV is not included

Install Node.js LTS if it is not already available, then open two PowerShell
terminals in the repository root.

## Run locally

### Terminal 1: install and start FastAPI

```powershell
py -3.11 -m venv .venv-netlify
.\.venv-netlify\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r netlify_frontend\backend\requirements-dev.txt
$env:CORS_ORIGINS = "http://localhost:5173,http://127.0.0.1:5173"
python -m uvicorn netlify_frontend.backend.main:app --reload --host 127.0.0.1 --port 8000
```

Verify the API at `http://127.0.0.1:8000/api/health` and interactive API
documentation at `http://127.0.0.1:8000/docs`.

### Terminal 2: install and start React

```powershell
Copy-Item netlify_frontend\.env.example netlify_frontend\.env.local
npm install --prefix netlify_frontend
npm --prefix netlify_frontend run dev
```

Open `http://localhost:5173`. The Vite client reads `VITE_API_BASE_URL` from
`netlify_frontend/.env.local`; the example points to the local FastAPI server.

### Tests and production build

With the Python virtual environment active:

```powershell
python -m pytest netlify_frontend\backend\test_api.py -q
npm --prefix netlify_frontend run build
```

## API endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/api/health` | Backend and saved Random Forest availability |
| `GET` | `/api/summary` | Dataset counts, date range, and source disclosure |
| `GET` | `/api/analytics` | Historical hourly, daily, and route-level delay summaries |
| `POST` | `/api/options` | Available route, stop, direction, and vehicle choices |
| `GET` | `/api/models` | Saved model metrics and artifact availability |
| `GET` | `/api/forecasts?model=Random%20Forest` | Saved actual-vs-predicted holdout points |
| `POST` | `/api/predict` | Delay estimate from the existing Random Forest pipeline |

`POST /api/predict` accepts JSON fields `route_id`, `stop_id`, `vehicle_id`,
`direction`, and `prediction_time` (ISO 8601). It returns the model prediction
in seconds and minutes, plus the dataset disclosure. If the required model is
absent, the API returns HTTP 503; it never replaces the model output with
synthetic predictions.

## Deploy the frontend to Netlify

1. Make sure the new `netlify_frontend/` files and root `netlify.toml` are in
   the Git branch selected for deployment.
2. In Netlify, create a site from that Git repository. The root
   `netlify.toml` sets the base directory to `netlify_frontend`, runs
   `npm run build`, and publishes `dist`.
3. Configure the Netlify environment variable
   `VITE_API_BASE_URL` to the public HTTPS origin of the deployed FastAPI
   backend, for example `https://your-service.onrender.com` (no trailing
   slash).
4. Deploy and open the resulting Netlify URL. Check the API connection badge,
   model comparison, historical charts, and prediction form.

The API base URL is embedded at frontend build time. Rebuild the Netlify site
after changing `VITE_API_BASE_URL`.

## Deploy FastAPI (example: Render Web Service)

The Python service must be deployed from the repository root so it can import
the existing `app`/`src` modules and read the model files.

1. Create a Render Web Service connected to the same repository and choose the
   repository root (`.`) as the Root Directory.
2. Set **Build Command** to:

   ```sh
   python -m pip install -r netlify_frontend/backend/requirements.txt
   ```

3. Set **Start Command** to:

   ```sh
   python -m uvicorn netlify_frontend.backend.main:app --host 0.0.0.0 --port $PORT
   ```

4. Set `CORS_ORIGINS` to the exact public Netlify origin, for example
   `https://your-site.netlify.app`. Add any preview origin you intentionally
   use. Do not use `*` for a credentialed production API.
5. Ensure the host checks out Git LFS objects. The API requires the actual
   `models/random_forest.joblib` contents, not a small Git LFS pointer. Verify
   the model file is approximately 88 MB and `GET /api/health` reports
   `model_available: true` before pointing Netlify at the service.
6. Copy the service's HTTPS origin into Netlify's `VITE_API_BASE_URL` setting
   and redeploy the frontend.

Do not retrain, replace, or delete the checked-in model to deploy the API. If
the hosting service cannot materialize the Git LFS model, deploy the unchanged
model artifact using a supported private artifact-storage method and configure
the backend working tree to contain it.

## Dataset and model limitations

The current data in this workspace is synthetic demonstration data. Results,
metrics, and estimates based on it are not real operator measurements. This
application is not connected to real-time GPS, public-transport, or weather
services. ARIMA/SARIMA have saved holdout forecasts but no reusable fitted
model files; Prophet and LSTM are optional and currently unavailable.
