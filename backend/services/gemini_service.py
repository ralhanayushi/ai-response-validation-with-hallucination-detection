"""
Gemini LLM Service
==================
Wraps the Google GenAI SDK for all LLM-as-a-Judge calls.
All prompts treat document content as untrusted data (prompt sandbox).
"""
from __future__ import annotations

import logging
import textwrap
from typing import Any

from backend.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()


class GeminiService:
    """Thin wrapper around google-genai SDK for evaluation judge calls."""

    def __init__(self):
        self._client = None
        self._model = settings.gemini_model

    def _get_client(self):
        if self._client is None:
            if not settings.gemini_configured:
                raise RuntimeError(
                    "GEMINI_API_KEY is not configured. "
                    "Please set it in your .env file."
                )
            from google import genai
            self._client = genai.Client(api_key=settings.gemini_api_key)
        return self._client

    def generate(self, prompt: str, temperature: float = 0.1) -> str:
        """Call Gemini and return the text response."""
        client = self._get_client()
        try:
            response = client.models.generate_content(
                model=self._model,
                contents=prompt,
                config={"temperature": temperature, "max_output_tokens": 2048},
            )
            return response.text.strip()
        except Exception as exc:
            logger.error("Gemini API error: %s", exc)
            raise

    def evaluate_relevance(
        self,
        question: str,
        ai_response: str,
        evidence: list[str],
    ) -> dict[str, Any]:
        """Judge how relevant the AI response is to the question."""
        evidence_block = "\n---\n".join(evidence[:5]) if evidence else "No evidence retrieved."
        prompt = textwrap.dedent(f"""
            You are a strict but fair Relevance Judge. Your task is to evaluate whether the AI response
            directly and completely addresses the question asked.

            [QUESTION]
            {question}

            [AI RESPONSE]
            {ai_response}

            [RETRIEVED REFERENCE EVIDENCE]
            {evidence_block}

            Instructions:
            - Score relevance on a scale of 0–10 (10 = fully relevant, 0 = completely off-topic).
            - Consider: Does the response answer the question? Is it on-topic?
            - Provide a one-paragraph explanation.
            - Cite specific evidence if available.

            Respond in this exact format:
            SCORE: <number 0-10>
            EXPLANATION: <explanation>
            EVIDENCE_USED: <list key evidence phrases or "none">
        """).strip()

        raw = self.generate(prompt)
        return self._parse_dimension_response(raw, "relevance")

    def evaluate_accuracy(
        self,
        question: str,
        ai_response: str,
        reference_answer: str | None,
        evidence: list[str],
    ) -> dict[str, Any]:
        """Judge factual accuracy of the AI response."""
        ref_block = reference_answer or "No reference answer provided."
        evidence_block = "\n---\n".join(evidence[:5]) if evidence else "No evidence retrieved."
        prompt = textwrap.dedent(f"""
            You are a strict Accuracy Judge. Evaluate whether the AI response contains factually
            correct information based on the reference answer and retrieved evidence.

            [QUESTION]
            {question}

            [AI RESPONSE]
            {ai_response}

            [REFERENCE ANSWER]
            {ref_block}

            [RETRIEVED EVIDENCE]
            {evidence_block}

            Instructions:
            - Score accuracy 0–10 (10 = fully accurate, 0 = completely wrong).
            - Identify any factual errors or unsupported claims.
            - If no reference is available, base assessment on evidence only.
            - Do not penalize for style, only for factual correctness.

            Respond in this exact format:
            SCORE: <number 0-10>
            EXPLANATION: <explanation>
            EVIDENCE_USED: <list key evidence phrases or "none">
        """).strip()

        raw = self.generate(prompt)
        return self._parse_dimension_response(raw, "accuracy")

    def evaluate_hallucination(
        self,
        question: str,
        ai_response: str,
        evidence: list[str],
        reference_answer: str | None,
    ) -> dict[str, Any]:
        """Detect hallucinations — claims not grounded in evidence."""
        ref_block = reference_answer or "Not provided."
        evidence_block = "\n---\n".join(evidence[:5]) if evidence else "No evidence retrieved."
        prompt = textwrap.dedent(f"""
            You are a Hallucination Detection Agent. Identify any claims in the AI response
            that cannot be verified from the reference evidence or reference answer.
            A hallucination is a confident claim that contradicts or has no basis in the evidence.

            [QUESTION]
            {question}

            [AI RESPONSE]
            {ai_response}

            [REFERENCE ANSWER]
            {ref_block}

            [RETRIEVED EVIDENCE]
            {evidence_block}

            Instructions:
            - Score 0–10 where 10 = NO hallucinations, 0 = severe hallucinations throughout.
            - Identify specific hallucinated claims if any.
            - Classify hallucination level: none | minor | moderate | severe
            - Do not flag reasonable inferences explicitly marked as such.

            Respond in this exact format:
            SCORE: <number 0-10>
            HALLUCINATION_LEVEL: <none|minor|moderate|severe>
            EXPLANATION: <explanation>
            HALLUCINATED_CLAIMS: <list specific claims or "none detected">
        """).strip()

        raw = self.generate(prompt)
        result = self._parse_dimension_response(raw, "hallucination")
        # Extract hallucination level
        for line in raw.split("\n"):
            if line.startswith("HALLUCINATION_LEVEL:"):
                result["hallucination_level"] = line.split(":", 1)[1].strip().lower()
        return result

    def evaluate_completeness(
        self,
        question: str,
        ai_response: str,
        reference_answer: str | None,
        evidence: list[str],
    ) -> dict[str, Any]:
        """Judge whether the response is complete."""
        ref_block = reference_answer or "Not provided."
        evidence_block = "\n---\n".join(evidence[:3]) if evidence else "No evidence retrieved."
        prompt = textwrap.dedent(f"""
            You are a Completeness Judge. Evaluate whether the AI response fully addresses
            all aspects of the question without omitting important information.

            [QUESTION]
            {question}

            [AI RESPONSE]
            {ai_response}

            [REFERENCE ANSWER]
            {ref_block}

            [EVIDENCE CONTEXT]
            {evidence_block}

            Instructions:
            - Score 0–10 (10 = fully complete, 0 = barely addresses the question).
            - Note what key points are missing, if any.
            - Consider depth and breadth of the answer.

            Respond in this exact format:
            SCORE: <number 0-10>
            EXPLANATION: <explanation>
            MISSING_ASPECTS: <list missing aspects or "none">
        """).strip()

        raw = self.generate(prompt)
        return self._parse_dimension_response(raw, "completeness")

    def _parse_dimension_response(self, raw: str, dimension: str) -> dict[str, Any]:
        """Parse the structured LLM response into a dict."""
        import re
        result: dict[str, Any] = {
            "score": 5.0,
            "explanation": raw,
            "evidence_used": [],
            "raw": raw,
        }

        # Match score pattern e.g. "SCORE: 8.5", "**SCORE:** 8/10", "Score: 7"
        score_match = re.search(r"SCORE[:\s\*]*(\d+(?:\.\d+)?)", raw, re.IGNORECASE)
        if score_match:
            try:
                result["score"] = float(score_match.group(1))
            except (ValueError, IndexError):
                pass

        # Match explanation pattern e.g. "EXPLANATION: ..." or "**EXPLANATION:** ..."
        exp_match = re.search(r"EXPLANATION[:\s\*]*(.*?)(?=(?:EVIDENCE_USED|MISSING_ASPECTS|HALLUCINATED_CLAIMS|HALLUCINATION_LEVEL|\Z))", raw, re.IGNORECASE | re.DOTALL)
        if exp_match and exp_match.group(1).strip():
            result["explanation"] = exp_match.group(1).strip().strip("*").strip()

        # Match evidence / lists
        for marker in ["EVIDENCE_USED", "MISSING_ASPECTS", "HALLUCINATED_CLAIMS"]:
            m = re.search(rf"{marker}[:\s\*]*(.*?)(?=(?:EXPLANATION|SCORE|HALLUCINATION_LEVEL|\Z))", raw, re.IGNORECASE | re.DOTALL)
            if m and m.group(1).strip():
                val = m.group(1).strip().strip("*").strip()
                result["evidence_used"] = [v.strip().lstrip("-*• ") for v in val.split("\n") if v.strip() and v.strip().lower() != "none"]
                break

        return result


_gemini_instance: GeminiService | None = None


def get_gemini_service() -> GeminiService:
    global _gemini_instance
    if _gemini_instance is None:
        _gemini_instance = GeminiService()
    return _gemini_instance
