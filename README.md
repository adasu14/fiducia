# Fiducia

Fiducia is a hackathon-grade prototype: an AI assistant for financial advisors that predicts portfolio suitability risk and 90-day client churn risk, with explainability and simple deterministic recommendations.

Overview
- Synthetic, realistic tabular data generation (no external datasets).
- Two separate models: suitability risk and churn risk.
- Explainability using SHAP when available, with coefficient/permutation fallbacks.
- Deterministic mapping from explanations to advisor actions.

How to train
1. Create and activate a Python 3.10+ environment.
2. Install dependencies:

   pip install -r requirements.txt

3. Train models and generate synthetic data:

   python -m src.train --n 6000 --seed 7

This will produce artifacts in `./artifacts/` and the synthetic dataset in `./data/train.csv`.

How to run demo

Run the Streamlit demo:

   streamlit run app/streamlit_app.py

ML approach
- The dataset is entirely synthetic and generated programmatically in `src/synth_data.py`.
- Features include demographics, preferences, portfolio composition, risk metrics, engagement signals, and engineered mismatch metrics.
- The training script `src/train.py` trains two models. XGBoost is used when available; otherwise logistic regression is used. Models are evaluated with ROC-AUC.

Explainability approach
- If SHAP is installed and the model is tree-based, SHAP TreeExplainer is used to produce per-client attributions.
- Otherwise the code uses coefficient-based contributions for logistic regression or a simple feature-value fallback. Explanations are translated into human-readable reasons.

Hackathon pitch

Fiducia provides advisors with an ML-driven, explainable snapshot of client risk: who may be in an unsuitable portfolio and who is at risk of churning. The data pipeline is fully synthetic so teams can run and iterate quickly without data access. The focus is on model behavior, clear explanations, and practical recommendations advisors can act on.
# fiducia