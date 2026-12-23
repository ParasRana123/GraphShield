"""Calibrated composite fraud risk scoring fusing GNN, GBDT, and graph motif signals."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class RiskDecision:
    """Calibrated fraud risk decision returned by the scoring engine."""

    account_id: str
    risk_score: float  # 0.0 - 100.0
    risk_tier: str     # LOW | MEDIUM | HIGH | CRITICAL
    gnn_prob: float
    gbdt_prob: float
    motif_score: float
    recommended_action: str
    reason_codes: list[str] = field(default_factory=list)
    latency_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "account_id": self.account_id,
            "risk_score": self.risk_score,
            "risk_tier": self.risk_tier,
            "components": {
                "gnn_prob": round(self.gnn_prob, 4),
                "gbdt_prob": round(self.gbdt_prob, 4),
                "motif_score": round(self.motif_score, 4),
            },
            "recommended_action": self.recommended_action,
            "reason_codes": self.reason_codes,
            "latency_ms": round(self.latency_ms, 3),
        }


class RiskFusionScorer:
    """Combines GNN, GBDT, and heuristic motif scores into a 0-100 risk score and tier."""

    def __init__(
        self,
        w_gnn: float = 0.45,
        w_gbdt: float = 0.35,
        w_motif: float = 0.20,
        tier_low: float = 30.0,
        tier_medium: float = 60.0,
        tier_high: float = 80.0,
    ) -> None:
        total = w_gnn + w_gbdt + w_motif
        self.w_gnn = w_gnn / total
        self.w_gbdt = w_gbdt / total
        self.w_motif = w_motif / total
        self.tier_low = tier_low
        self.tier_medium = tier_medium
        self.tier_high = tier_high

    def score(
        self,
        account_id: str,
        gnn_prob: float,
        gbdt_prob: float,
        motif_score: float = 0.0,
        motif_codes: list[str] | None = None,
        latency_ms: float = 0.0,
    ) -> RiskDecision:
        """Compute fused 0-100 risk score, tier, action, and explainable reason codes."""
        g = max(0.0, min(1.0, float(gnn_prob)))
        b = max(0.0, min(1.0, float(gbdt_prob)))
        m = max(0.0, min(1.0, float(motif_score)))

        raw = self.w_gnn * g + self.w_gbdt * b + self.w_motif * m
        # Boost slightly when both GNN and GBDT strongly agree on high risk
        if g >= 0.75 and b >= 0.75:
            raw = min(1.0, raw + 0.05)

        score_100 = round(100.0 * raw, 2)

        if score_100 >= self.tier_high:
            tier = "CRITICAL"
            action = "HOLD_AND_ESCALATE_SAR"
        elif score_100 >= self.tier_medium:
            tier = "HIGH"
            action = "STEP_UP_AUTH_AND_REVIEW"
        elif score_100 >= self.tier_low:
            tier = "MEDIUM"
            action = "ENHANCED_MONITORING"
        else:
            tier = "LOW"
            action = "ALLOW"

        reasons: list[str] = []
        if g >= 0.65:
            reasons.append("GNN_NETWORK_ANOMALY")
        if b >= 0.65:
            reasons.append("GBDT_BEHAVIORAL_RISK")
        if motif_codes:
            reasons.extend(motif_codes[:4])
        if not reasons and tier != "LOW":
            reasons.append("COMPOSITE_THRESHOLD_BREACH")

        return RiskDecision(
            account_id=account_id,
            risk_score=score_100,
            risk_tier=tier,
            gnn_prob=g,
            gbdt_prob=b,
            motif_score=m,
            recommended_action=action,
            reason_codes=list(dict.fromkeys(reasons)),
            latency_ms=latency_ms,
        )
