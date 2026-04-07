# 🏥 Patient Readmission Risk Prediction



## 📁 Project Structure
```
readmission_pipeline/
├── pipeline.py       # Full ML pipeline (EDA → Features → Model → Eval → SHAP)
├── api.py            # FastAPI REST deployment
├── requirements.txt  # Dependencies
├── models/           # Saved model (after training)
└── reports/          # EDA plots, ROC, SHAP, calibration curves
```

## 🚀 Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the full pipeline
```bash
python pipeline.py
```
> Downloads the UCI Diabetes dataset automatically and runs all steps.

### 3. Launch the API
```bash
uvicorn api:app --reload
```
Visit: http://localhost:8000/docs for interactive Swagger UI.

## 🔁 Pipeline Steps
| Step | Description |
|------|-------------|
| EDA | Distribution plots, correlation heatmap |
| Preprocessing | ICD-9 grouping, missing value imputation, label encoding |
| Feature Engineering | Comorbidity index, polypharmacy flag, medication change count |
| Imbalance Handling | SMOTE-NC |
| Models | Logistic Regression, Random Forest, XGBoost, LightGBM, Stacking Ensemble |
| Evaluation | AUC-ROC, Avg Precision, Confusion Matrix, Calibration Curve |
| Explainability | SHAP summary + feature importance plots |
| Tracking | MLflow experiment logging |
| Deployment | FastAPI REST API |

## 📊 Expected Results
| Model | AUC-ROC (approx) |
|-------|-----------------|
| Logistic Regression | ~0.62 |
| Random Forest | ~0.67 |
| XGBoost | ~0.70 |
| LightGBM | ~0.71 |
| **Stacking Ensemble** | **~0.72+** |

## 🗂 Dataset
- **Diabetes 130-US Hospitals** (UCI ML Repository)
- 100,000+ patient records, 50 features
- Target: readmitted within 30 days

## 🩺 API Example
```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "age": 7,
    "time_in_hospital": 5,
    "num_medications": 15,
    "number_inpatient": 2,
    "on_insulin": 1
  }'
```

Response:
```json
{
  "readmission_probability": 0.6823,
  "prediction": "Readmitted <30 days",
  "risk_level": "High",
  "recommendation": "Immediate follow-up care recommended."
}
```
