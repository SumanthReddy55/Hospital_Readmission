# Hospital Readmission Prediction

Predict whether a diabetic patient will be readmitted to hospital **within 30 days** of discharge — using the UCI Diabetes 130-US Hospitals dataset, XGBoost, SHAP explainability, and a Flask REST API.

---

## Project structure

```
hospital_readmission/
├── data/
│   └── diabetic_data.csv          ← download manually (see below)
├── notebooks/
│   └── 01_eda.ipynb               ← exploratory data analysis
├── src/
│   ├── preprocess.py              ← load & clean raw data
│   ├── features.py                ← feature engineering
│   ├── train.py                   ← XGBoost training
│   └── evaluate.py                ← metrics + SHAP plots
├── models/                        ← saved model files & plots (auto-created)
├── api/
│   └── app.py                     ← Flask REST API
├── tests/
│   ├── test_preprocess.py
│   └── test_api.py
├── run_pipeline.py                ← one-command full pipeline
├── requirements.txt
├── .env.example
└── .gitignore
```

---

## Quick start

### 1. Clone / open in VS Code
```bash
cd hospital_readmission
code .
```

### 2. Create and activate a virtual environment
```bash
python -m venv venv
# macOS / Linux
source venv/bin/activate
# Windows
venv\Scripts\activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Download the dataset
Go to:
```
https://archive.ics.uci.edu/ml/datasets/Diabetes+130-US+hospitals+for+years+1999-2008
```
Download `dataset_diabetes.zip`, unzip it, and place `diabetic_data.csv` inside the `data/` folder.

### 5. Run the full pipeline
```bash
python run_pipeline.py
```
This will:
- Clean and preprocess the data
- Engineer features
- Train the XGBoost model
- Evaluate and save plots to `models/`

Add `--cv` for 5-fold cross-validation:
```bash
python run_pipeline.py --cv
```

### 6. Start the Flask API
```bash
python api/app.py
```
The API starts at `http://localhost:5000`.

### 7. Run tests
```bash
pytest tests/ -v
```

---

## API reference

### `GET /health`
```json
{"status": "ok", "model_loaded": true, "n_features": 45}
```

### `POST /predict`
Request body:
```json
{
    "age": 7,
    "num_lab_procedures": 42,
    "num_medications": 15,
    "number_diagnoses": 7,
    "time_in_hospital": 5
}
```
Response:
```json
{
    "readmission_probability": 0.6123,
    "readmit_predicted": true,
    "risk_band": "high"
}
```
Risk bands: `low` (< 0.40) · `medium` (0.40–0.65) · `high` (≥ 0.65)

### `POST /predict/batch`
Request: JSON array of patient objects.
Response:
```json
{
    "predictions": [...],
    "count": 2
}
```

### Test with curl
```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"age": 7, "num_lab_procedures": 42, "num_medications": 15}'
```

---

## Model performance (expected)

| Metric   | Value    |
|----------|----------|
| ROC-AUC  | ~0.64–0.68 |
| PR-AUC   | ~0.25–0.30 |
| Precision (readmit) | ~0.55 |
| Recall (readmit)    | ~0.60 |

Class imbalance (~11% positive) is handled via `compute_sample_weight('balanced')` in XGBoost.

---

## Output files (after training)

| File | Description |
|------|-------------|
| `models/xgb_model.pkl` | Trained XGBoost classifier |
| `models/feature_names.pkl` | Ordered list of feature names |
| `models/encoders.pkl` | Fitted LabelEncoders for inference |
| `models/roc_curve.png` | ROC curve plot |
| `models/confusion_matrix.png` | Confusion matrix heatmap |
| `models/shap_summary.png` | SHAP beeswarm (global importance) |
| `models/shap_bar.png` | Mean \|SHAP\| bar chart |

---

## Dataset citation

Beata Strack et al. "Impact of HbA1c Measurement on Hospital Readmission Rates: Analysis of 70,000 Clinical Database Patient Records." *BioMed Research International*, 2014.
