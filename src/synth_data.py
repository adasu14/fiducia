"""Synthetic data generator for Fiducia

Generates a tabular dataset with features described in the project spec. Saves to ./data/ as CSV.
"""
from __future__ import annotations

import os
import numpy as np
import pandas as pd
from typing import Tuple
from .config import RISK_TOL_TO_TARGET_VOL


def _softmax(a: np.ndarray) -> np.ndarray:
    e = np.exp(a - a.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def generate(n: int = 1000, seed: int = 0, save: bool = True) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    # Demographics
    age = rng.normal(55, 12, size=n).clip(22, 90).round().astype(int)
    income = np.exp(rng.normal(np.log(120000), 0.8, size=n)).clip(20000, 5_000_000)
    net_worth = np.exp(rng.normal(np.log(500000), 1.2, size=n)).clip(5000, 100_000_000)

    # Preferences/constraints
    risk_tol = rng.choice([1, 2, 3, 4, 5], size=n, p=[0.08, 0.18, 0.48, 0.18, 0.08])
    horizon_years = rng.integers(1, 31, size=n)
    liquidity_need = rng.choice([0, 1, 2], size=n, p=[0.6, 0.3, 0.1])

    # Portfolio composition
    base = np.vstack([
        (risk_tol - 3) * 0.6,
        (horizon_years - 10) / 20,
        rng.normal(0, 1, size=n),
    ]).T

    logits = np.column_stack([
        1.5 * base[:, 1] + base[:, 2] + (risk_tol - 3) * 0.5,
        1.0 - 0.6 * base[:, 1] - 0.1 * (risk_tol - 3) + 0.2 * base[:, 2],
        0.2 + 0.4 * (risk_tol - 3) + 0.3 * base[:, 2],
        -1.0 + 0.8 * (risk_tol - 3) + 0.6 * base[:, 2],
        0.5 - 0.3 * (risk_tol - 3) - 0.5 * base[:, 1],
    ])

    weights = _softmax(logits)
    equity_w, bond_w, alt_w, crypto_w, cash_w = weights.T

    concentration_top1 = (0.1 + 0.4 * alt_w + 0.6 * crypto_w + rng.normal(0, 0.05, size=n)).clip(0, 0.95)
    illiquid_w = (0.05 + 0.6 * alt_w + 0.1 * equity_w + rng.normal(0, 0.03, size=n)).clip(0, 0.9)

    target_vol = np.array([RISK_TOL_TO_TARGET_VOL[int(r)] for r in risk_tol])

    vol_1y = (target_vol * (1 + 0.4 * (crypto_w + alt_w) - 0.2 * bond_w) + rng.normal(0, 0.05, size=n)).clip(0.03, 1.0)
    drawdown_1y = (np.abs(rng.normal(0.08 + 0.6 * vol_1y, 0.05, size=n))).clip(0.0, 1.0)
    trailing_ret_6m = (rng.normal(0.02 + 0.12 * (equity_w - bond_w) - 0.06 * crypto_w, 0.07, size=n)).clip(-1.0, 2.0)

    logins_30d = rng.poisson(3 - 0.5 * (age > 70).astype(int) + 0.5 * (income > 200000).astype(int), size=n).clip(0, 60)
    days_since_contact = rng.poisson(30 - 0.2 * logins_30d + 0.1 * (income < 50000).astype(int), size=n).clip(0, 365)
    opened_rate = (rng.beta(2 + 0.3 * logins_30d, 5 - 0.1 * logins_30d, size=n) * 1.0).clip(0, 1)
    complaints_90d = rng.poisson(0.02 * (1 + (trailing_ret_6m < -0.05).astype(int)), size=n)
    transfers_out_90d = rng.exponential(scale=0.01 * net_worth / (1 + income / 100000), size=n)

    df = pd.DataFrame({
        "age": age,
        "income": income,
        "net_worth": net_worth,
        "risk_tol": risk_tol,
        "horizon_years": horizon_years,
        "liquidity_need": liquidity_need,
        "equity_w": equity_w,
        "bond_w": bond_w,
        "alt_w": alt_w,
        "crypto_w": crypto_w,
        "cash_w": cash_w,
        "concentration_top1": concentration_top1,
        "illiquid_w": illiquid_w,
        "vol_1y": vol_1y,
        "drawdown_1y": drawdown_1y,
        "trailing_ret_6m": trailing_ret_6m,
        "logins_30d": logins_30d,
        "days_since_contact": days_since_contact,
        "opened_rate": opened_rate,
        "complaints_90d": complaints_90d,
        "transfers_out_90d": transfers_out_90d,
    })

    df["target_vol"] = target_vol
    df["risk_gap"] = df["vol_1y"] - df["target_vol"]
    df["liq_mismatch"] = df["illiquid_w"] * (df["liquidity_need"] == 2).astype(float)
    df["horizon_mismatch"] = df["equity_w"] * (df["horizon_years"] < 3).astype(float)
    df["concentration_excess"] = (df["concentration_top1"] - 0.35).clip(0)

    suitability_logit = (
        6.0 * df["risk_gap"]
        + 3.5 * df["liq_mismatch"]
        + 4.0 * df["concentration_excess"]
        + 5.0 * df["crypto_w"] * (3 - (df["risk_tol"].clip(1, 3))) / 2.0
        + 4.0 * df["horizon_mismatch"]
        - 1.0 * (df["net_worth"] > 5e6).astype(int)
    )

    suitability_prob = 1 / (1 + np.exp(- (suitability_logit + rng.normal(0, 1.5, size=n))))
    y_suitability = rng.binomial(1, suitability_prob)

    churn_logit = (
        0.02 * df["days_since_contact"]
        - 0.4 * np.log1p(df["logins_30d"] + 1)
        - 3.0 * df["opened_rate"]
        + 6.0 * (df["trailing_ret_6m"] < -0.03).astype(float)
        + 4.0 * df["drawdown_1y"]
        + 1.5 * (df["complaints_90d"] > 0).astype(float)
        + 0.000001 * df["transfers_out_90d"]
    )

    churn_prob = 1 / (1 + np.exp(- (churn_logit + rng.normal(0, 1.2, size=n))))
    y_churn_90d = rng.binomial(1, churn_prob)

    df["y_suitability"] = y_suitability
    df["y_churn_90d"] = y_churn_90d

    if save:
        os.makedirs("data", exist_ok=True)
        out_path = os.path.join("data", f"synthetic_clients_n{n}_seed{seed}.csv")
        df.to_csv(out_path, index=False)
        print(f"Saved synthetic dataset to {out_path}")

    return df
