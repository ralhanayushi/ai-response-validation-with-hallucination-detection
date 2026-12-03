"""
Verdict Agent (Milestone 3.2)
===========================
Combines outputs of the Relevance, Accuracy, Hallucination Detection, and Completeness
Judge Agents using a weighted scoring model, applies critical failure overrides, and
produces a consolidated reasoning summary with major issues.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

from backend.schemas.models import (
    DimensionScore,
    EvaluationResult,
    HallucinationLevel,
    Verdict,
)

logger = logging.getLogger(__name__)


VERDICT_DISPLAY_LABELS: dict[Verdict, str] = {
    Verdict.PASS: "Pass",
    Verdict.PARTIAL: "Needs Improvement",
    Verdict.FAIL: "Fail",
    Verdict.INSUFFICIENT_EVIDENCE: "Insufficient Evidence",
}


@dataclass
class VerdictDecision:
    overall_score: float
    verdict: Verdict
    verdict_label: str
    major_issues: list[str]
    consolidated_reasoning: str
    summary: str


class VerdictAgent:
    """
    Aggregates per-dimension scores into a weighted overall score, determines the
    final quality verdict (Pass / Needs Improvement / Fail), and synthesizes a
    consolidated reasoning summary.
    """

    PASS_THRESHOLD = 7.0
    NEEDS_IMPROVEMENT_THRESHOLD = 4.0
    CRITICAL_ACCURACY_FLOOR = 2.5

    def compute_weighted_score(self, result: EvaluationResult) -> float:
        """Compute normalized weighted average across available, non-failed dimensions."""
        total_weight = 0.0
        weighted_sum = 0.0
        for dim in self._iter_dimensions(result):
            if "Agent temporarily unavailable" in (dim.explanation or ""):
                logger.warning("Skipping failed dimension '%s' from score calculation.", dim.dimension)
                continue
            normalized_score = min(10.0, max(0.0, float(dim.score)))
            weighted_sum += normalized_score * dim.weight
            total_weight += dim.weight

        if total_weight == 0:
            return 0.0
        return round(weighted_sum / total_weight, 2)

    def determine_verdict(self, result: EvaluationResult) -> Verdict:
        """
        Determine final verdict using weighted score and critical failure rules:
          - Severe hallucination -> FAIL
          - Critical factual contradiction (accuracy < 2.5) -> FAIL
          - Score >= 7.0 -> PASS
          - Score 4.0 - 6.99 -> PARTIAL (Needs Improvement)
          - Score < 4.0 -> FAIL
        """
        score = result.overall_score if result.overall_score is not None else 0.0

        if result.hallucination_level == HallucinationLevel.SEVERE:
            return Verdict.FAIL

        if (
            result.accuracy is not None
            and "Agent temporarily unavailable" not in (result.accuracy.explanation or "")
            and result.accuracy.score < self.CRITICAL_ACCURACY_FLOOR
        ):
            return Verdict.FAIL

        if score >= self.PASS_THRESHOLD:
            return Verdict.PASS
        if score >= self.NEEDS_IMPROVEMENT_THRESHOLD:
            return Verdict.PARTIAL
        return Verdict.FAIL

    def evaluate(self, result: EvaluationResult) -> VerdictDecision:
        """Run full Verdict Agent aggregation and reasoning synthesis."""
        overall_score = self.compute_weighted_score(result)
        result.overall_score = overall_score
        verdict = self.determine_verdict(result)
        verdict_label = VERDICT_DISPLAY_LABELS.get(verdict, verdict.value)

        strengths: list[str] = []
        weaknesses: list[str] = []
        major_issues: list[str] = []

        for dim in self._iter_dimensions(result):
            name = dim.dimension.capitalize()
            if dim.score >= 7.5:
                strengths.append(f"{name} ({dim.score:.1f}/10)")
            elif dim.score >= 4.0:
                weaknesses.append(f"{name} ({dim.score:.1f}/10)")
            else:
                weaknesses.append(f"{name} ({dim.score:.1f}/10)")
                major_issues.append(f"Critical low score in {name}: {dim.score:.1f}/10.")

        if result.hallucination_level == HallucinationLevel.SEVERE:
            major_issues.append("Severe hallucination detected — response contains fabricated or contradictory claims (auto-FAIL).")
        elif result.hallucination_level == HallucinationLevel.MODERATE:
            major_issues.append("Moderate hallucination risk — multiple ungrounded assertions detected.")

        if result.flagged_claims:
            major_issues.append(
                f"{len(result.flagged_claims)} unsupported/fabricated claim(s) flagged."
            )

        if result.completeness and result.completeness.missing_aspects:
            omissions_preview = "; ".join(result.completeness.missing_aspects[:3])
            major_issues.append(f"Missing completeness aspects: {omissions_preview}")

        # Build consolidated reasoning narrative
        reasoning_parts = [
            f"Final Verdict: {verdict_label} (Weighted Score: {overall_score:.2f}/10.0)."
        ]
        if strengths:
            reasoning_parts.append("Strengths: " + ", ".join(strengths) + ".")
        if weaknesses:
            reasoning_parts.append("Areas Needing Improvement: " + ", ".join(weaknesses) + ".")
        if major_issues:
            reasoning_parts.append("Major Issues: " + " | ".join(major_issues))
        else:
            reasoning_parts.append("Major Issues: None — response meets quality and grounding standards.")

        consolidated_reasoning = " ".join(reasoning_parts)
        summary = self.build_summary(result, verdict_label, major_issues)

        return VerdictDecision(
            overall_score=overall_score,
            verdict=verdict,
            verdict_label=verdict_label,
            major_issues=major_issues,
            consolidated_reasoning=consolidated_reasoning,
            summary=summary,
        )

    def build_summary(
        self,
        result: EvaluationResult,
        verdict_label: str,
        major_issues: list[str] | None = None,
    ) -> str:
        """Build a concise human-readable multi-line evaluation summary."""
        parts = [
            f"Overall Score: {result.overall_score}/10 — Verdict: {verdict_label}",
        ]
        for dim in self._iter_dimensions(result):
            parts.append(
                f"• {dim.dimension.capitalize()} ({int(dim.weight * 100)}%): "
                f"{dim.score}/10 — {dim.explanation[:120]}"
            )
        if result.hallucination_level:
            parts.append(f"• Hallucination Level: {result.hallucination_level.value.upper()}")
        if result.flagged_claims:
            parts.append(f"• Flagged Claims: {len(result.flagged_claims)} statement(s) identified")
        if result.completeness and result.completeness.missing_aspects:
            parts.append(f"• Missing Aspects: {len(result.completeness.missing_aspects)} omission(s) noted")
        if major_issues:
            parts.append(f"• Key Issue: {major_issues[0]}")
        return "\n".join(parts)

    @staticmethod
    def _iter_dimensions(result: EvaluationResult) -> list[DimensionScore]:
        return [
            d for d in [result.relevance, result.accuracy, result.hallucination, result.completeness]
            if d is not None
        ]


_verdict_agent: VerdictAgent | None = None


def get_verdict_agent() -> VerdictAgent:
    global _verdict_agent
    if _verdict_agent is None:
        _verdict_agent = VerdictAgent()
    return _verdict_agent
