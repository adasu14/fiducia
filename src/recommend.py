"""Recommendation engine mapping reasons -> advisor actions"""
SUITABILITY_ACTIONS = {
    "vol": "Rebalance portfolio to reduce volatility",
    "liq": "Increase liquidity buffer",
    "conc": "Diversify concentrated positions",
    "crypto": "Reduce crypto exposure",
    "horizon": "Reduce equity exposure for short horizon",
}

CHURN_ACTIONS = {
    "checkin": "Schedule proactive check-in",
    "performance": "Discuss performance expectations",
    "complaint": "Address concerns and complaints",
    "transfer": "Review withdrawals and goals",
    "engagement": "Send targeted re-engagement communication",
}


def recommend_from_reasons(suitability_reasons, churn_reasons):
    recs = []
    for r in suitability_reasons:
        if "volatility" in r:
            recs.append(SUITABILITY_ACTIONS["vol"])
        if "Illiquid" in r:
            recs.append(SUITABILITY_ACTIONS["liq"])
        if "concentration" in r:
            recs.append(SUITABILITY_ACTIONS["conc"])
        if "Crypto" in r or "crypto" in r:
            recs.append(SUITABILITY_ACTIONS["crypto"])
        if "Short horizon" in r or "horizon" in r:
            recs.append(SUITABILITY_ACTIONS["horizon"])

    for r in churn_reasons:
        if "Low engagement" in r:
            recs.append(CHURN_ACTIONS["engagement"])
        if "not contacted" in r:
            recs.append(CHURN_ACTIONS["checkin"])
        if "underperformance" in r or "drawdown" in r:
            recs.append(CHURN_ACTIONS["performance"])
        if "transfers" in r:
            recs.append(CHURN_ACTIONS["transfer"])
        if "complaints" in r:
            recs.append(CHURN_ACTIONS["complaint"])

    seen = set()
    final = []
    for x in recs:
        if x not in seen:
            seen.add(x)
            final.append(x)
    return final
