"""Feature utilities and preprocessing for Fiducia"""
from typing import List
import pandas as pd


def feature_columns() -> List[str]:
    return [
        "age",
        "income",
        "net_worth",
        "risk_tol",
        "horizon_years",
        "liquidity_need",
        "equity_w",
        "bond_w",
        "alt_w",
        "crypto_w",
        "cash_w",
        "concentration_top1",
        "illiquid_w",
        "vol_1y",
        "drawdown_1y",
        "trailing_ret_6m",
        "logins_30d",
        "days_since_contact",
        "opened_rate",
        "complaints_90d",
        "transfers_out_90d",
        "target_vol",
        "risk_gap",
        "liq_mismatch",
        "horizon_mismatch",
        "concentration_excess",
    ]


def prepare_X(df: pd.DataFrame) -> pd.DataFrame:
    cols = feature_columns()
    X = df.copy()
    for c in cols:
        if c not in X.columns:
            X[c] = 0
    return X[cols].fillna(0)
