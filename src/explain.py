"""Explainability utilities for Fiducia"""
from typing import List, Dict, Any
import pandas as pd
from src.config import DEFAULTS


def explain_batch(model, X: pd.DataFrame, feature_names: List[str]) -> List[Dict[str, Any]]:
    try:
        import shap
        explainer = shap.Explainer(model)
        shap_values = explainer(X)
        saliences = shap_values.values
        has_shap = True
    except Exception:
        has_shap = False
        saliences = None

    results = []
    for i in range(len(X)):
        row = X.iloc[i:i+1]
        if has_shap:
            contribs = dict(zip(feature_names, saliences[i].tolist()))
        else:
            if hasattr(model, "coef_"):
                coefs = model.coef_.ravel()
                contribs = {f: float(coefs[j] * row.iloc[0, j]) for j, f in enumerate(feature_names)}
            else:
                contribs = {f: 0.0 for f in feature_names}

        items = sorted(contribs.items(), key=lambda x: x[1], reverse=True)
        top_pos = items[:5]
        top_neg = [it for it in items if it[1] < 0][:5]

        reasons = []
        r = row.iloc[0]
        if r.get("risk_gap", 0) > 0.05:
            reasons.append("Portfolio volatility exceeds client risk tolerance target")
        if r.get("liq_mismatch", 0) > DEFAULTS.get("illiquid_high", 0.25) * 0.5:
            reasons.append("Illiquid allocation conflicts with high liquidity need")
        if r.get("concentration_excess", 0) > 0.05:
            reasons.append("Single-position concentration exceeds threshold")
        if r.get("crypto_w", 0) > 0.1 and r.get("risk_tol", 3) <= 2:
            reasons.append("Crypto exposure high for low risk tolerance")
        if r.get("horizon_mismatch", 0) > 0.02:
            reasons.append("Short horizon with high equity allocation")

        churn_reasons = []
        if r.get("logins_30d", 0) < 1 and r.get("opened_rate", 0) < 0.2:
            churn_reasons.append("Low engagement: few logins and low email opens")
        if r.get("days_since_contact", 0) > 60:
            churn_reasons.append("Client not contacted recently")
        if r.get("trailing_ret_6m", 0) < -0.03 or r.get("drawdown_1y", 0) > 0.2:
            churn_reasons.append("Recent underperformance or large drawdown")
        if r.get("transfers_out_90d", 0) > 0.01 * r.get("net_worth", 1):
            churn_reasons.append("Recent transfers or withdrawals")
        if r.get("complaints_90d", 0) > 0:
            churn_reasons.append("Recent complaints logged")

        results.append({
            "contribs": contribs,
            "top_pos": top_pos,
            "top_neg": top_neg,
            "suitability_reasons": reasons,
            "churn_reasons": churn_reasons,
        })

    return results
