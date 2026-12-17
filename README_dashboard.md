# UBA Research Dashboard

A compact, single-page Streamlit dashboard for the research project **Adaptive User Behaviour Analytics for Continuous Insider Threat Detection and Interpretable Risk Scoring**.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## CSV prediction

The upload/preview interface is available immediately. Genuine predictions are enabled only when a compatible fitted model bundle is placed in `models/` as `.joblib` or `.pkl`.

Supported bundle formats:

- A fitted scikit-learn `Pipeline`; or
- A dictionary containing `pipeline` (or `model`) and optionally `feature_columns`.

Example bundle creation:

```python
import joblib
joblib.dump({"pipeline": fitted_pipeline, "feature_columns": feature_columns}, "models/uba_pipeline.joblib")
```

The fitted pipeline must include the same preprocessing used during training and must expect the uploaded CSV feature schema. No predictions are fabricated when a compatible model is absent.

## Deployment

Set the Streamlit Community Cloud main file path to `app.py` and install dependencies from `requirements.txt`.
