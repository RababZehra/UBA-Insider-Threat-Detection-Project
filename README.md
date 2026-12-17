# SentinelIQ Streamlit Dashboard

## Run

1. Put `app.py` and `requirements.txt` in the same folder.
2. Optional: put your dataset in the same folder as `employee_activity.csv`.
3. Open terminal in VS Code.
4. Run:

```bash
pip install -r requirements.txt
streamlit run app.py
```

If `employee_activity.csv` is not present, the app automatically uses demo data.

## Dataset

The app tries to recognize common column names such as:

- user_id / userid / employee_id
- user_name / name / employee_name
- department / dept
- role / designation
- timestamp / datetime / date
- activity / event / action
- its_score / risk_score / threat_score / score

If an ITS/risk score column is not present, a dashboard-level heuristic score is generated.

## SHAP

The Explainability page is SHAP-ready but the displayed feature contribution chart is NOT a real SHAP explanation until your trained model is connected.

Once your model and feature columns are finalized, replace that section with the actual SHAP code.
