"""
Action Ranking Engine.

Formula: priority_score = (impact × confidence) / cost

Design decisions:
- All three dimensions (impact, confidence, cost) are normalized to [0, 1].
- Cost represents effort/risk, not financial cost — keeps the formula generic.
- We expose both raw scores and normalized ranks so the UI can display both.
- The formula is explicit and auditable — a stakeholder can verify any ranking.

This separates SCORING LOGIC from DECISION LOGIC intentionally.
The ranking module doesn't know about hypotheses or root causes —
it just scores actions. This is single-responsibility principle.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

from loguru import logger


@dataclass
class RawAction:
    """Input to the ranker — unscored action."""
    action: str
    impact: float       # 0.0–1.0: expected business impact if action succeeds
    confidence: float   # 0.0–1.0: confidence that this action will work
    cost: float         # 0.0–1.0: effort/resource cost (higher = more expensive)
    rationale: str = ""


@dataclass
class RankedAction:
    """Output from the ranker — scored and ranked action."""
    rank: int
    action: str
    impact: float
    confidence: float
    cost: float
    priority_score: float
    rationale: str

    def to_dict(self) -> dict:
        return {
            "rank": self.rank,
            "action": self.action,
            "impact": round(self.impact, 3),
            "confidence": round(self.confidence, 3),
            "cost": round(self.cost, 3),
            "priority_score": round(self.priority_score, 3),
            "rationale": self.rationale,
        }


class ActionRanker:
    """
    Ranks a list of candidate actions using the priority score formula.

    priority_score = (impact × confidence) / max(cost, ε)

    Why this formula?
    - impact × confidence = expected value (classic expected utility theory)
    - Dividing by cost = efficiency ratio (bang per buck)
    - This is equivalent to a simplified ICE score (Impact, Confidence, Ease)
      widely used in product management.
    """

    EPSILON = 0.05  # Prevents division by near-zero cost

    def rank(self, actions: List[RawAction]) -> List[RankedAction]:
        """
        Score and rank all actions.
        Returns sorted list (highest score first).
        """
        if not actions:
            return []

        scored = []
        for action in actions:
            score = (action.impact * action.confidence) / max(action.cost, self.EPSILON)
            scored.append((score, action))

        # Sort descending by score
        scored.sort(key=lambda x: x[0], reverse=True)

        ranked = []
        for rank_idx, (score, action) in enumerate(scored, start=1):
            ranked.append(
                RankedAction(
                    rank=rank_idx,
                    action=action.action,
                    impact=action.impact,
                    confidence=action.confidence,
                    cost=action.cost,
                    priority_score=round(score, 3),
                    rationale=action.rationale,
                )
            )

        logger.info(
            f"Ranked {len(ranked)} actions. Top: '{ranked[0].action[:60]}…' "
            f"(score={ranked[0].priority_score})"
        )
        return ranked

    def explain(self, action: RankedAction) -> str:
        """
        Returns a human-readable explanation of the score.
        Useful for transparency — users should understand why an action is ranked #1.
        """
        return (
            f"Priority score {action.priority_score:.3f} = "
            f"(impact {action.impact:.2f} × confidence {action.confidence:.2f}) "
            f"/ cost {action.cost:.2f}"
        )


if __name__ == "__main__":
    ranker = ActionRanker()
    actions = [
        RawAction("Rollback deployment", impact=0.9, confidence=0.85, cost=0.2,
                  rationale="Direct fix for page load regression"),
        RawAction("Audit third-party scripts", impact=0.7, confidence=0.6, cost=0.3,
                  rationale="Identify script causing slowdown"),
        RawAction("Pause paid ads", impact=0.5, confidence=0.8, cost=0.1,
                  rationale="Stop wasting budget during low-conversion period"),
        RawAction("Enable CDN caching", impact=0.6, confidence=0.7, cost=0.2,
                  rationale="Partial mitigation while root cause is fixed"),
    ]
    ranked = ranker.rank(actions)
    for a in ranked:
        print(f"#{a.rank} score={a.priority_score:.3f}  {a.action}")
        print(f"   {ranker.explain(a)}")
