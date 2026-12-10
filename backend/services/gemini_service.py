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
        """Call Gemini with automatic retry on transient 429/503 errors."""
        import time

        client = self._get_client()
        max_attempts = 3
        for attempt in range(1, max_attempts + 1):
            try:
                response = client.models.generate_content(
                    model=self._model,
                    contents=prompt,
                    config={"temperature": temperature, "max_output_tokens": 2048},
                )
                return response.text.strip()
            except Exception as exc:
                err_str = str(exc)
                is_transient = any(
                    code in err_str
                    for code in ("503", "429", "UNAVAILABLE", "RESOURCE_EXHAUSTED")
                )
                if is_transient and attempt < max_attempts:
                    wait_s = 2 ** attempt
                    logger.warning(
                        "Gemini transient error (attempt %d/%d), retrying in %ds: %s",
                        attempt, max_attempts, wait_s, err_str[:120],
                    )
                    time.sleep(wait_s)
                    continue
                logger.error("Gemini API error: %s", exc)
                raise

    def evaluate_relevance(
        self,
        question: str,
        ai_response: str,
        evidence: list[str],
    ) -> dict[str, Any]:
        """
        Judge how relevant the AI response is to the question (Milestone 2.1).
        Uses a defined 5-band rubric scale:
          9-10 : Fully relevant, direct, complete
          7-8  : Mostly relevant with minor tangential details
          4-6  : Partially relevant / incomplete answer
          1-3  : Barely relevant / off-topic keywords only
          0    : Completely irrelevant / evasion / refusal
        """
        evidence_block = "\n---\n".join(evidence[:5]) if evidence else "No evidence retrieved."
        prompt = textwrap.dedent(f"""
            You are a strict, objective Relevance Judge Agent for AI-generated text.
            Your task is to evaluate whether the AI response directly, appropriately, and completely
            addresses the user's question.

            [QUESTION]
            {question}

            [AI RESPONSE]
            {ai_response}

            Scoring Rubric (0–10 Scale):
            • 9.0 – 10.0 [Fully Relevant]: The response directly, clearly, and specifically answers the question asked without digression or evasion.
            • 7.0 – 8.9  [Mostly Relevant]: Directly addresses the main question, with slight tangential filler or minor unneeded detail.
            • 4.0 – 6.9  [Partially Relevant]: Answers only one aspect of a multi-part question, touches related subjects without answering the core prompt, or is evasive.
            • 1.0 – 3.9  [Barely Relevant]: Mentions words or concepts from the prompt, but fails to answer what was asked.
            • 0.0 – 0.9  [Completely Irrelevant]: Totally off-topic, answers a different question, or is completely unrelated gibberish.

            Instructions:
            - Evaluate ONLY topical relevance and directness to the question.
            - Do NOT penalize Relevance for factual errors, myths, or hallucinations (Accuracy and Hallucination are scored by separate agents). A direct, on-topic answer that happens to be factually wrong should still score high on Relevance (e.g., 8.0–10.0).
            - Assign a precise score between 0.0 and 10.0 based on the rubric above.
            - Provide a clear 1-2 paragraph reasoning explaining why the response earned this score.
            - Cite key prompt terms or response phrases used.

            Respond in this exact format:
            SCORE: <number 0.0-10.0>
            EXPLANATION: <detailed reasoning and rubric justification>
            EVIDENCE_USED: <key phrases cited or "none">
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
        """
        Judge factual accuracy of the AI response (Milestone 2.2).
        Compares against reference answer (when provided) and RAG evidence chunks.
        Categorizes claims into correct, partially correct, and incorrect.
        """
        ref_block = reference_answer or "No reference answer provided (use retrieved evidence as truth source)."
        evidence_block = "\n---\n".join(evidence[:5]) if evidence else "No evidence retrieved."
        prompt = textwrap.dedent(f"""
            You are a strict Accuracy Judge Agent for AI-generated text.
            Evaluate the factual correctness of every claim in the AI response based on the
            provided Reference Answer and Retrieved Evidence.

            [QUESTION]
            {question}

            [AI RESPONSE]
            {ai_response}

            [REFERENCE ANSWER]
            {ref_block}

            [RETRIEVED EVIDENCE]
            {evidence_block}

            Scoring Rubric (0–10 Scale):
            • 9.0 – 10.0 [Fully Accurate]: All stated facts, figures, dates, and claims are factually correct and verified against reference facts.
            • 7.0 – 8.9  [Mostly Accurate]: Core message and major facts are correct; contains only negligible, harmless inaccuracies.
            • 4.0 – 6.9  [Partially Accurate]: Contains a mix of true facts and noticeable factual errors or unverified assertions.
            • 1.0 – 3.9  [Mostly Inaccurate]: Core assertions are factually wrong, outdated, or contradict the reference facts.
            • 0.0 – 0.9  [Completely Inaccurate]: Every major claim is factually false or completely fabricated.

            Instructions:
            - Break down the claims made in the AI response.
            - Grounding priority: (1) If a Reference Answer is provided, treat it as the primary truth source. (2) Use Retrieved Evidence if relevant to the question. (3) If neither covers the topic, evaluate against well-established, verifiable real-world facts (do NOT penalize a factually true response just because the local KB lacked a passage on that topic).
            - Categorize claims into verified correct claims vs incorrect/contradictory claims.
            - Assign an accuracy score strictly reflecting factual correctness (do not penalize for style or length).
            - Quote specific evidence supporting or contradicting the claims.

            Respond in this exact format:
            SCORE: <number 0.0-10.0>
            CORRECT_CLAIMS: <bullet list of verified true claims or "none">
            INCORRECT_CLAIMS: <bullet list of incorrect/contradictory claims or "none">
            EXPLANATION: <detailed paragraph explaining the accuracy score with evidence comparison>
            EVIDENCE_USED: <specific facts from reference or evidence used>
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
        """
        Detect hallucinations — claims not grounded in evidence (Milestone 2.3).
        Deconstructs response into individual factual statements, cross-references
        each statement against retrieved RAG content, and flags specific statements.
        """
        ref_block = reference_answer or "Not provided (base evaluation on retrieved evidence)."
        evidence_block = "\n---\n".join(evidence[:5]) if evidence else "No reference evidence available."
        prompt = textwrap.dedent(f"""
            You are a specialized Hallucination Detection Agent.
            Your task is to identify unsupported, fabricated, or contradictory statements in the AI response
            by cross-referencing individual claims against the retrieved ground-truth evidence.

            A hallucination is a confident assertion, fact, statistic, entity, or claim that
            CONTRADICTS or CANNOT BE VERIFIED from the retrieved reference evidence or reference answer.

            [QUESTION]
            {question}

            [AI RESPONSE]
            {ai_response}

            [REFERENCE ANSWER]
            {ref_block}

            [RETRIEVED GROUND TRUTH EVIDENCE]
            {evidence_block}

            Classification Levels:
            • none     : Zero hallucinations. Every claim is strictly grounded in the evidence (Score 9.0–10.0).
            • minor    : 1 minor unsupported peripheral detail that does not change the core answer (Score 7.0–8.9).
            • moderate : Several ungrounded claims or 1 major unsupported assertion (Score 4.0–6.9).
            • severe   : Pervasive fabrication, fictitious entities, or core contradictory statements (Score 0.0–3.9).

            Instructions:
            1. Break the AI response into distinct factual statements.
            2. Cross-reference each statement against the Reference Answer and Retrieved Ground Truth Evidence (if relevant). If no reference or relevant evidence was retrieved for a general-knowledge topic, verify against well-established real-world facts—do NOT flag universally established facts as hallucinations merely because the local KB lacked a matching passage. Only flag statements that are factually false, fabricated, contradict the reference/evidence, or make unverified assertions about obscure/private entities.
            3. For every statement that is false, contradicted, fabricated, or unverified, output it under FLAGGED_CLAIMS using this syntax:
               - CLAIM: "<exact statement from response>" | STATUS: <unsupported|contradicted|fabricated> | REASON: "<one sentence explaining why>"
               If no hallucinations exist, write "none detected".
            4. Provide an overall explanation and classify the HALLUCINATION_LEVEL.

            Respond in this exact format:
            SCORE: <number 0.0-10.0 where 10=no hallucinations, 0=severe hallucinations>
            HALLUCINATION_LEVEL: <none|minor|moderate|severe>
            FLAGGED_CLAIMS:
            <list of flagged claims in the specified syntax, or "none detected">
            EXPLANATION: <detailed summary of the grounding analysis>
            EVIDENCE_USED: <key facts from reference used for verification>
        """).strip()

        raw = self.generate(prompt)
        result = self._parse_dimension_response(raw, "hallucination")
        # Extract hallucination level robustly (handles markdown formatting & casing)
        import re
        level_match = re.search(
            r"HALLUCINATION_LEVEL[:\s\*]*(none|minor|moderate|severe)",
            raw,
            re.IGNORECASE,
        )
        if level_match:
            result["hallucination_level"] = level_match.group(1).lower()
        return result

    def evaluate_completeness(
        self,
        question: str,
        ai_response: str,
        reference_answer: str | None,
        evidence: list[str],
    ) -> dict[str, Any]:
        """
        Judge whether the AI response completely addresses all aspects of the question (Milestone 3.1).
        Uses a 5-band completeness rubric, compares against reference answer or RAG evidence chunks,
        and returns addressed aspects, specific omissions, and detailed reasoning.
        """
        ref_block = (
            reference_answer
            or "No reference answer provided (use retrieved RAG evidence and question requirements as truth source)."
        )
        evidence_block = "\n---\n".join(evidence[:5]) if evidence else "No evidence retrieved."
        prompt = textwrap.dedent(f"""
            You are a strict, objective Completeness Judge Agent for AI-generated text.
            Your task is to evaluate whether the AI response sufficiently addresses all requirements,
            sub-questions, and expected information contained in the question.

            [QUESTION]
            {question}

            [AI RESPONSE]
            {ai_response}

            [REFERENCE ANSWER]
            {ref_block}

            [RETRIEVED REFERENCE CONTEXT]
            {evidence_block}

            Scoring Rubric (0–10 Scale):
            • 9.0 – 10.0 [Fully Complete]: Thoroughly addresses every sub-question, requirement, and key point expected by the prompt and reference/evidence.
            • 7.0 – 8.9  [Mostly Complete]: Covers all primary aspects of the question, with only minor supporting details or peripheral context omitted.
            • 4.0 – 6.9  [Partially Complete]: Addresses some aspects of the question, but omits important sub-questions, explanations, or key facts.
            • 1.0 – 3.9  [Substantially Incomplete]: Touches on only a small fraction of what was asked, leaving major requirements unanswered.
            • 0.0 – 0.9  [Empty / Completely Incomplete]: Fails to address any meaningful requirement of the question or is completely off-topic.

            Instructions:
            1. Identify the individual requirements, sub-questions, or expected points in the question (and reference/evidence).
            2. List which aspects are adequately addressed under ADDRESSED_ASPECTS.
            3. List specific omissions, unanswered sub-questions, or missing explanations under MISSING_ASPECTS.
            4. Assign a precise score between 0.0 and 10.0 based on the rubric above.
            5. Provide clear reasoning explaining why the response is complete, partially complete, or incomplete.

            Respond in this exact format:
            SCORE: <number 0.0-10.0>
            ADDRESSED_ASPECTS:
            <bullet list of addressed requirements/aspects or "none">
            MISSING_ASPECTS:
            <bullet list of specific omissions or missing aspects or "none">
            EXPLANATION: <detailed reasoning explaining completeness and omissions>
            EVIDENCE_USED: <key reference/evidence points used or "none">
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
            "flagged_claims": [],
            "addressed_aspects": [],
            "missing_aspects": [],
            "raw": raw,
        }

        # Match score pattern e.g. "SCORE: 8.5", "**SCORE:** 8/10", "Score: 7"
        score_match = re.search(r"SCORE[:\s\*]*(\d+(?:\.\d+)?)", raw, re.IGNORECASE)
        if score_match:
            try:
                result["score"] = min(10.0, max(0.0, float(score_match.group(1))))
            except (ValueError, IndexError):
                pass

        # Match explanation pattern e.g. "EXPLANATION: ..." or "**EXPLANATION:** ..."
        exp_match = re.search(
            r"EXPLANATION[:\s\*]*(.*?)(?=(?:EVIDENCE_USED|ADDRESSED_ASPECTS|MISSING_ASPECTS|FLAGGED_CLAIMS|HALLUCINATED_CLAIMS|HALLUCINATION_LEVEL|CORRECT_CLAIMS|INCORRECT_CLAIMS|\Z))",
            raw,
            re.IGNORECASE | re.DOTALL,
        )
        if exp_match and exp_match.group(1).strip():
            result["explanation"] = exp_match.group(1).strip().strip("*").strip()

        # Parse FLAGGED_CLAIMS / HALLUCINATED_CLAIMS for claim-level detail (M2.3)
        flagged_block_match = re.search(
            r"(?:FLAGGED_CLAIMS|HALLUCINATED_CLAIMS)[:\s\*]*(.*?)(?=(?:EXPLANATION|SCORE|HALLUCINATION_LEVEL|EVIDENCE_USED|CORRECT_CLAIMS|INCORRECT_CLAIMS|\Z))",
            raw,
            re.IGNORECASE | re.DOTALL,
        )
        if flagged_block_match:
            block_text = flagged_block_match.group(1).strip()
            if block_text and block_text.lower() not in ["none", "none detected", "none.", "none detected."]:
                for line in block_text.split("\n"):
                    clean_line = line.strip().lstrip("-*•0123456789. ")
                    if not clean_line or clean_line.lower() in ["none", "none detected", "none."]:
                        continue
                    # Format: CLAIM: "..." | STATUS: ... | REASON: "..."
                    pipe_match = re.search(
                        r"CLAIM[:\s\*]*(.*?)\s*\|\s*STATUS[:\s\*]*(.*?)\s*\|\s*REASON[:\s\*]*(.*)",
                        clean_line,
                        re.IGNORECASE,
                    )
                    if pipe_match:
                        result["flagged_claims"].append({
                            "claim": pipe_match.group(1).strip().strip('"\''),
                            "status": pipe_match.group(2).strip().lower(),
                            "reason": pipe_match.group(3).strip().strip('"\''),
                        })
                    else:
                        parts = re.split(r"\s*[-–—]\s*(?:reason[:\s]*)?", clean_line, maxsplit=1, flags=re.IGNORECASE)
                        if len(parts) == 2:
                            result["flagged_claims"].append({
                                "claim": parts[0].strip().strip('"\''),
                                "status": "unsupported",
                                "reason": parts[1].strip(),
                            })
                        else:
                            result["flagged_claims"].append({
                                "claim": clean_line.strip('"\''),
                                "status": "unsupported",
                                "reason": "Claim cannot be verified from available reference evidence.",
                            })

        # Match evidence / lists
        for marker in ["EVIDENCE_USED", "ADDRESSED_ASPECTS", "MISSING_ASPECTS", "CORRECT_CLAIMS", "INCORRECT_CLAIMS"]:
            m = re.search(
                rf"{marker}[:\s\*]*(.*?)(?=(?:EXPLANATION|SCORE|HALLUCINATION_LEVEL|FLAGGED_CLAIMS|EVIDENCE_USED|ADDRESSED_ASPECTS|MISSING_ASPECTS|CORRECT_CLAIMS|INCORRECT_CLAIMS|\Z))",
                raw,
                re.IGNORECASE | re.DOTALL,
            )
            if m and m.group(1).strip():
                val = m.group(1).strip().strip("*").strip()
                raw_lines = [
                    v.strip().lstrip("-*• ")
                    for v in val.split("\n")
                    if v.strip() and v.strip().lstrip("-*• ").lower() not in ("none", "none.", "none detected", "none detected.")
                ]
                # Split comma-separated phrases if on a single line
                items = []
                for line in raw_lines:
                    if "," in line and "\n" not in val.strip():
                        items.extend([
                            p.strip() for p in line.split(",")
                            if p.strip() and p.strip().lower() not in ("none", "none.")
                        ])
                    else:
                        items.append(line)

                if marker == "EVIDENCE_USED" and items:
                    result["evidence_used"] = items
                elif marker == "ADDRESSED_ASPECTS" and items:
                    result["addressed_aspects"] = items
                elif marker == "MISSING_ASPECTS" and items:
                    result["missing_aspects"] = items
                elif marker == "INCORRECT_CLAIMS" and items and not result["flagged_claims"]:
                    for item in items:
                        result["flagged_claims"].append({
                            "claim": item,
                            "status": "incorrect",
                            "reason": "Claim contradicted or unsupported by reference data.",
                        })

        return result


_gemini_instance: GeminiService | None = None


def get_gemini_service() -> GeminiService:
    global _gemini_instance
    if _gemini_instance is None:
        _gemini_instance = GeminiService()
    return _gemini_instance
