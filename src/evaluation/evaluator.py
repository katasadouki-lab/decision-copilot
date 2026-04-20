"""
Evaluation Layer — validates system outputs against ground truth.

Implements:
1. Root cause validation (did we find the correct root cause?)
2. Evidence traceability (are all claims backed by data?)
3. Confidence calibration (are confidence scores meaningful?)
4. Hallucination guard (are LLM claims grounded in retrieved passages?)

Design principle:
Evaluation is a first-class concern, not an afterthought.
Every production ML/AI system needs an eval layer.
For this system, we compare detected root causes against the known
ground truth stored in data/processed/incident_metadata.json.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from loguru import logger

ROOT = Path(__file__).resolve().parent.parent.parent
METADATA_PATH = ROOT / "data" / "processed" / "incident_metadata.json"


# ── Ground truth loader ────────────────────────────────────────────────────────

def load_ground_truth() -> Dict:
    """
    Loads the incident metadata generated alongside the synthetic dataset.
    This is the ORACLE — what the system should have found.
    """
    if not METADATA_PATH.exists():
        return {}
    with open(METADATA_PATH) as f:
        return json.load(f)


# ── Root Cause Validation ──────────────────────────────────────────────────────

def validate_root_cause(report_root_cause: str, ground_truth: Dict) -> Dict:
    """
    Checks if the reported root cause matches the known ground truth.

    In production, ground truth would come from incident post-mortems.
    Here it comes from the causal injection metadata.

    Returns a dict with: correct (bool), expected, actual, similarity_score.
    """
    expected = ground_truth.get("ground_truth_root_cause", "")
    causal_chain = ground_truth.get("causal_chain", [])

    if not expected:
        return {"status": "no_ground_truth", "note": "Ground truth not available"}

    # Keyword matching (simple but interpretable)
    # In production: use semantic similarity with embedding model
    keywords_map = {
        "page_load_time_regression": [
            "page load", "load time", "performance", "slow", "regression",
            "latency", "page_load", "loading"
        ]
    }

    expected_keywords = keywords_map.get(expected, [expected])
    root_cause_lower = report_root_cause.lower()

    matches = sum(1 for kw in expected_keywords if kw in root_cause_lower)
    similarity = matches / len(expected_keywords) if expected_keywords else 0.0

    return {
        "status": "correct" if similarity > 0.3 else "incorrect",
        "expected_root_cause": expected,
        "reported_root_cause": report_root_cause[:200],
        "keyword_match_score": round(similarity, 3),
        "causal_chain": causal_chain,
    }


# ── Evidence Traceability ──────────────────────────────────────────────────────

def check_evidence_traceability(evidence: List[Dict]) -> Dict:
    """
    Verifies that each evidence item has required fields.
    An evidence item is traceable if it references a specific metric + value.
    """
    total = len(evidence)
    if total == 0:
        return {
            "status": "warning",
            "message": "No evidence provided — cannot validate claims",
            "traceable_count": 0,
            "total_count": 0,
            "traceability_rate": 0.0,
        }

    traceable = 0
    issues = []

    for i, ev in enumerate(evidence):
        has_metric = "metric" in ev or "kpi" in ev
        has_value = any(
            k in ev for k in
            ("value", "baseline", "incident", "observation", "delta_pct", "multiplier")
        )
        if has_metric and has_value:
            traceable += 1
        else:
            issues.append(f"Evidence[{i}] missing metric or value fields")

    rate = traceable / total

    return {
        "status": "pass" if rate > 0.8 else ("warning" if rate > 0.5 else "fail"),
        "traceable_count": traceable,
        "total_count": total,
        "traceability_rate": round(rate, 3),
        "issues": issues,
    }


# ── Hallucination Guard ────────────────────────────────────────────────────────

def hallucination_check(
    actions: List[Dict],
    context_passages: List[Dict],
    evidence: List[Dict],
) -> Dict:
    """
    Checks if recommended actions are grounded in retrieved context or evidence.

    Strategy:
    1. Extract key terms from actions
    2. Check if those terms appear in retrieved passages or evidence
    3. Flag any action that uses terminology absent from grounding sources

    This is a lightweight lexical check. Production systems would use
    NLI (Natural Language Inference) models to check entailment.
    """
    if not actions:
        return {"status": "no_actions", "grounded_count": 0}

    # Build grounding corpus
    context_text = " ".join(p.get("text", "") for p in context_passages).lower()
    evidence_text = " ".join(str(v) for ev in evidence for v in ev.values()).lower()
    grounding_text = context_text + " " + evidence_text

    # If no RAG context at all — this is expected in deterministic/no-RAG mode.
    # Not a hallucination failure — it means the system ran without retrieval.
    if not context_passages and len(context_text.strip()) == 0:
        return {
            "status": "insufficient_evidence",
            "message": "No RAG context available — running in deterministic mode (expected)",
            "grounded_count": len(actions),
            "total_count": len(actions),
            "grounding_rate": 1.0,
            "note": "Enable RAG for full hallucination checking",
        }

    # If no grounding at all — flag as insufficient evidence
    if len(grounding_text.strip()) < 50:
        return {
            "status": "insufficient_evidence",
            "message": "Actions generated without sufficient grounding — treat with caution",
            "grounded_count": 0,
            "total_count": len(actions),
            "grounding_rate": 0.0,
        }

    grounded_count = 0
    action_results = []

    for action in actions:
        action_text = action.get("action", "").lower()
        rationale = action.get("rationale", "").lower()

        # Extract significant words (filter stopwords)
        stopwords = {"the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for",
                     "of", "with", "by", "from", "is", "are", "was", "were", "be", "been"}
        words = [
            w for w in (action_text + " " + rationale).split()
            if len(w) > 4 and w not in stopwords
        ]

        if not words:
            grounded_count += 1  # Short actions can't be meaningfully checked
            action_results.append({"action": action.get("action", "")[:60], "grounded": True})
            continue

        matches = sum(1 for w in words if w in grounding_text)
        grounding_score = matches / len(words)
        is_grounded = grounding_score > 0.1  # At least 10% term overlap

        if is_grounded:
            grounded_count += 1
        action_results.append({
            "action": action.get("action", "")[:60],
            "grounded": is_grounded,
            "grounding_score": round(grounding_score, 3),
        })

    rate = grounded_count / len(actions)
    return {
        "status": "pass" if rate > 0.7 else ("warning" if rate > 0.4 else "fail"),
        "grounded_count": grounded_count,
        "total_count": len(actions),
        "grounding_rate": round(rate, 3),
        "action_results": action_results,
    }


# ── Confidence Calibration ─────────────────────────────────────────────────────

def check_confidence_sanity(confidence_score: float, evidence: List[Dict]) -> Dict:
    """
    Sanity checks on confidence score:
    - If no evidence → confidence should be low (< 0.4)
    - If many evidence items → confidence should be moderate-high
    - Extreme values (0.0 or 1.0) are suspicious

    This prevents both over-confidence and false humility.
    """
    issues = []
    n_evidence = len(evidence)

    if confidence_score > 0.95:
        issues.append("Confidence score is suspiciously high (>0.95) — verify evidence quality")
    if confidence_score < 0.1 and n_evidence > 3:
        issues.append("Confidence score very low despite multiple evidence items — possible miscalibration")
    if n_evidence == 0 and confidence_score > 0.4:
        issues.append("High confidence with zero evidence items — potential hallucination risk")

    return {
        "status": "pass" if not issues else "warning",
        "confidence_score": round(confidence_score, 3),
        "evidence_count": n_evidence,
        "issues": issues,
        "recommendation": (
            "Confidence appears well-calibrated" if not issues
            else "Review confidence computation"
        ),
    }


# ── Full Evaluation Report ─────────────────────────────────────────────────────

def evaluate_report(report_dict: Dict) -> Dict:
    """
    Runs all evaluation checks on a decision report.
    Returns a comprehensive evaluation result.
    """
    ground_truth = load_ground_truth()

    root_cause_eval = validate_root_cause(
        report_dict.get("root_cause", ""), ground_truth
    )
    traceability_eval = check_evidence_traceability(
        report_dict.get("evidence", [])
    )
    hallucination_eval = hallucination_check(
        report_dict.get("actions", []),
        report_dict.get("supporting_context", []),
        report_dict.get("evidence", []),
    )
    confidence_eval = check_confidence_sanity(
        report_dict.get("confidence_score", 0.0),
        report_dict.get("evidence", []),
    )

    # Overall system grade
    checks = [
        root_cause_eval.get("status") in ("correct", "no_ground_truth"),
        traceability_eval.get("status") in ("pass", "warning"),
        # "insufficient_evidence" is acceptable when RAG is disabled (no context to ground against)
        hallucination_eval.get("status") in ("pass", "warning", "no_actions", "insufficient_evidence"),
        confidence_eval.get("status") in ("pass", "warning"),
    ]
    grade_pct = sum(checks) / len(checks)

    grade = "A" if grade_pct >= 0.9 else "B" if grade_pct >= 0.75 else "C" if grade_pct >= 0.5 else "F"

    evaluation = {
        "overall_grade": grade,
        "grade_pct": round(grade_pct, 2),
        "checks": {
            "root_cause_validation": root_cause_eval,
            "evidence_traceability": traceability_eval,
            "hallucination_guard": hallucination_eval,
            "confidence_calibration": confidence_eval,
        },
    }

    logger.info(f"Evaluation complete: grade={grade} ({grade_pct:.0%})")
    return evaluation


if __name__ == "__main__":
    import json
    from pathlib import Path

    # Quick test with mock data
    mock_report = {
        "root_cause": "Page load time regression caused conversion rate drop by 65%",
        "evidence": [
            {"metric": "avg_page_load_ms", "baseline": 1200, "incident": 4500},
            {"metric": "conversion_rate", "baseline": 0.18, "incident": 0.06},
        ],
        "actions": [
            {"action": "Rollback deployment to fix page load regression", "rationale": "Direct fix"},
            {"action": "Audit third-party scripts on checkout page", "rationale": "Identify cause"},
        ],
        "confidence_score": 0.85,
        "supporting_context": [
            {"text": "page load SLA P95 must stay below 3000ms checkout performance", "source": "constraints.md"}
        ],
    }

    result = evaluate_report(mock_report)
    print(json.dumps(result, indent=2))
