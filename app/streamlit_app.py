"""Minimal Streamlit demo for Fiducia"""
import streamlit as st
import pandas as pd
import os

from src.utils import load_model, load_json
from src.features import prepare_X
from src.explain import explain_batch
from src.recommend import recommend_from_reasons


@st.cache_data
def load_artifacts():
    artifacts = {}
    try:
        artifacts["model_suit"] = load_model(os.path.join("artifacts", "model_suitability.joblib"))
    except Exception:
        artifacts["model_suit"] = None
    try:
        artifacts["model_churn"] = load_model(os.path.join("artifacts", "model_churn.joblib"))
    except Exception:
        artifacts["model_churn"] = None
    try:
        artifacts["features"] = load_json(os.path.join("artifacts", "features.json"))["features"]
    except Exception:
        artifacts["features"] = None
    try:
        artifacts["metrics"] = load_json(os.path.join("artifacts", "metrics.json"))
    except Exception:
        artifacts["metrics"] = None
    return artifacts


@st.cache_data
def load_demo_data():
    try:
        csvs = [os.path.join("artifacts", f) for f in os.listdir("artifacts") if f.endswith('.csv')]
        if csvs:
            df = pd.read_csv(csvs[0])
            return df
    except Exception:
        pass
    from src.synth_data import generate
    return generate(n=500, seed=42, save=False)


def main():
    st.title("Fiducia — Advisor Risk & Explainability Demo")
    artifacts = load_artifacts()
    df = load_demo_data()

    st.sidebar.header("Demo Controls")
    n_rows = st.sidebar.slider("Show rows", min_value=5, max_value=200, value=50)

    X = prepare_X(df)
    if artifacts.get("model_suit") is not None:
        try:
            suit_scores = artifacts["model_suit"].predict_proba(X)[:, 1]
        except Exception:
            suit_scores = artifacts["model_suit"].predict(X)
        df["SuitabilityRisk"] = suit_scores
    else:
        df["SuitabilityRisk"] = 0.0

    if artifacts.get("model_churn") is not None:
        try:
            churn_scores = artifacts["model_churn"].predict_proba(X)[:, 1]
        except Exception:
            churn_scores = artifacts["model_churn"].predict(X)
        df["ChurnRisk"] = churn_scores
    else:
        df["ChurnRisk"] = 0.0

    st.subheader("Clients")
    st.dataframe(df[["age", "income", "net_worth", "SuitabilityRisk", "ChurnRisk"]].head(n_rows))

    st.sidebar.markdown("---")
    st.sidebar.header("Client details")
    idx = st.sidebar.number_input("Row index", min_value=0, max_value=len(df) - 1, value=0)

    client = df.iloc[int(idx):int(idx)+1]
    st.header(f"Client #{idx}")
    st.json(client.to_dict(orient="records")[0])

    features = artifacts.get("features")
    if features is None:
        features = prepare_X(df).columns.tolist()

    explanations = explain_batch(artifacts.get("model_suit") or artifacts.get("model_churn"), prepare_X(client), features)
    expl = explanations[0]

    st.subheader("Risk scores")
    st.metric("Suitability risk", f"{float(client['SuitabilityRisk']):.3f}")
    st.metric("Churn risk", f"{float(client['ChurnRisk']):.3f}")

    st.subheader("Top reasons (Suitability)")
    for r in expl.get("suitability_reasons", []):
        st.write("- ", r)

    st.subheader("Top reasons (Churn)")
    for r in expl.get("churn_reasons", []):
        st.write("- ", r)

    st.subheader("Recommended actions")
    recs = recommend_from_reasons(expl.get("suitability_reasons", []), expl.get("churn_reasons", []))
    for a in recs:
        st.write("- ", a)

    st.subheader("Top contributing features (approx)")
    top_pos = expl.get("top_pos", [])
    top_neg = expl.get("top_neg", [])
    st.write("Positive contributors:")
    for k, v in top_pos:
        st.write(f"{k}: {v:.3f}")
    st.write("Negative contributors:")
    for k, v in top_neg:
        st.write(f"{k}: {v:.3f}")


if __name__ == "__main__":
    main()
