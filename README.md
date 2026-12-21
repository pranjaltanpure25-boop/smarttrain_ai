# SMARTTRANSIT AI

Delay forecasting and public-transport analytics dashboard built with Streamlit.
The app's interactive prediction uses the saved Random Forest model and predicts
the dataset's `delay_seconds` target. It does not label travel runtime as delay.

## Runtime

- Python 3.11
- Streamlit entry point: `app/streamlit_app.py`
- The saved Random Forest model was verified with scikit-learn 1.9.1 and the
  app's 14-column feature contract.

## Local setup

```powershell
py -3.11 -m venv .venv311
.\.venv311\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run app\streamlit_app.py
```

Open `http://localhost:8501`.

Run the test suite:

```powershell
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

To run the preprocessing/training pipeline with optional Prophet and TensorFlow
support, install `requirements-optional-ml.txt` first. The website itself does
not require those large optional packages. It reports Prophet and LSTM as
unavailable until actual fitted models and evaluation results are supplied.

## Data and models

If `data/processed/cleaned_transit_data.csv` is absent, the dashboard uses the
compact, clearly labelled synthetic `data/deployment_sample.csv`. For local
analysis, `python run_project.py` generates the full synthetic dataset and
processed outputs. Supply a real CSV as an argument to use real data:

```powershell
python run_project.py path\to\transit_data.csv
```

The CSV schema is validated by the pipeline. Delay prediction requires valid
historical `delay_seconds`; the dashboard does not calculate delay by
subtracting runtime from a schedule. Synthetic records are for demonstration
only and are not observed transit performance.

The trained `models/random_forest.joblib` is approximately 88.2 MB. It is
tracked with Git LFS in `.gitattributes`, below GitHub's 100 MB hard per-file
limit but above its recommended regular-Git size. `models/random_forest_encoders.joblib`
contains the matching identifier encodings. The compact deployment sample and
the saved ARIMA/SARIMA/RF holdout forecasts are allow-listed by `.gitignore`;
full raw and processed datasets remain excluded.

ARIMA and SARIMA currently have saved hourly holdout forecasts and metrics but
no reusable fitted model objects. Prophet and LSTM have no saved model or
evaluation artifacts. Metrics from Random Forest's record-level holdout are
not directly comparable with hourly aggregate ARIMA/SARIMA metrics.

## Streamlit Community Cloud

See [DEPLOYMENT_GUIDE.md](DEPLOYMENT_GUIDE.md) for verified artifact checks,
safe synchronization into the older GitHub repository, and step-by-step Cloud
deployment instructions.

1. Make sure the project files are in the GitHub repository
   `pranjaltanpure25-boop/SmartTransit-AI`. The currently inspected remote
   `main` branch is an older project layout (`app.py` at the root); this local
   workspace is not a Git clone of that repository. Review and merge the new
   structure rather than blindly replacing the remote files.
2. In the repository clone, install Git LFS (`git lfs install`) and ensure
   `models/random_forest.joblib` is added through the `.gitattributes` rule.
   Commit the small identifier encoder, deployment sample, metrics, and saved
   forecast CSVs as well.
3. Push through your authenticated Git client after reviewing the diff. This
   project does not push code or change remote settings.
4. In Streamlit Community Cloud, select the repository and a reviewed branch
   containing this project (use `main` only after it has been synchronized),
   set the app file to `app/streamlit_app.py`, and deploy with Python 3.11.
5. Confirm the app starts and test the Prediction Center and every dashboard
   section from the deployed URL. No public deployment is claimed until that
   URL is verified.

The `requirements.txt` file is the lean deployment/core-pipeline dependency
set. Optional model-training dependencies are isolated in
`requirements-optional-ml.txt`.
