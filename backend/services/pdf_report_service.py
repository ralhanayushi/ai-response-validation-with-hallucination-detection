"""
PDF Evaluation Report Export Service — Milestone 4.2
====================================================
Generates structured PDF summary reports for batch (or aggregated) evaluations
using ReportLab, including executive metrics, dimension breakdowns, flagged
responses, and data-driven improvement recommendations.
"""
from __future__ import annotations

import io
from datetime import datetime
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from backend.schemas.models import BatchEvaluationResponse, BatchSummaryStats


def _safe(text: str | None, max_len: int = 400) -> str:
    """Escape XML special chars for ReportLab Paragraphs and truncate safely."""
    if not text:
        return ""
    cleaned = " ".join(str(text).split())
    if len(cleaned) > max_len:
        cleaned = cleaned[: max_len - 3] + "..."
    return escape(cleaned)


def _score_band(score: float) -> str:
    if score >= 7.0:
        return "Strong (Pass)"
    if score >= 4.0:
        return "Moderate (Needs Improvement)"
    return "Critical (Fail)"


def generate_recommendations(batch: BatchEvaluationResponse) -> list[str]:
    """Derive concrete, data-driven improvement recommendations from batch results."""
    stats: BatchSummaryStats = batch.stats
    recs: list[str] = []

    if stats.completed_count == 0:
        return ["No completed evaluations available. Submit valid Q&A pairs and re-run."]

    dims = {
        "Relevance": stats.avg_relevance,
        "Accuracy": stats.avg_accuracy,
        "Hallucination Grounding": stats.avg_hallucination,
        "Completeness": stats.avg_completeness,
    }
    weakest_name, weakest_score = min(dims.items(), key=lambda x: x[1])

    if stats.hallucination_frequency > 20.0 or stats.avg_hallucination < 7.0:
        recs.append(
            f"Reduce Hallucinations ({stats.hallucination_frequency:.1f}% frequency, "
            f"avg grounding {stats.avg_hallucination:.2f}/10): Enforce strict RAG retrieval grounding, "
            "lower generation temperature, and instruct the model to abstain when reference context is absent."
        )

    if stats.avg_accuracy < 7.0:
        recs.append(
            f"Improve Factual Accuracy (avg {stats.avg_accuracy:.2f}/10): Expand domain-specific "
            "documents in ChromaDB and include verified reference answers for high-stakes queries."
        )

    if stats.avg_completeness < 7.0:
        recs.append(
            f"Address Answer Completeness (avg {stats.avg_completeness:.2f}/10): Prompt the target "
            "AI system to cover all sub-questions and provide concise supporting explanations rather than terse replies."
        )

    if stats.avg_relevance < 7.0:
        recs.append(
            f"Improve Prompt Alignment (avg Relevance {stats.avg_relevance:.2f}/10): Add explicit "
            "system-prompt guardrails to prevent off-topic deflections and ensure direct answers."
        )

    if weakest_score >= 7.0 and stats.fail_count == 0:
        recs.append(
            f"Overall Quality is Strong (all dimensions >= 7.0; weakest: {weakest_name} at "
            f"{weakest_score:.2f}/10). Continue periodic batch audits on new prompt categories."
        )
    elif not recs:
        recs.append(
            f"Prioritize improvements in {weakest_name} (lowest dimension at {weakest_score:.2f}/10) "
            "and review flagged rows below before production deployment."
        )

    return recs


def generate_batch_pdf_report(batch: BatchEvaluationResponse) -> bytes:
    """Render a structured PDF summary report for a BatchEvaluationResponse."""
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        leftMargin=0.65 * inch,
        rightMargin=0.65 * inch,
        topMargin=0.65 * inch,
        bottomMargin=0.65 * inch,
        title=f"Spectra Evaluation Report - {batch.batch_id}",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "SpectraTitle",
        parent=styles["Heading1"],
        fontSize=18,
        textColor=colors.HexColor("#1e1b4b"),
        spaceAfter=4,
    )
    subtitle_style = ParagraphStyle(
        "SpectraSubtitle",
        parent=styles["Normal"],
        fontSize=9.5,
        textColor=colors.HexColor("#475569"),
        spaceAfter=14,
    )
    h2_style = ParagraphStyle(
        "SpectraH2",
        parent=styles["Heading2"],
        fontSize=13,
        textColor=colors.HexColor("#312e81"),
        spaceBefore=12,
        spaceAfter=6,
    )
    body_style = ParagraphStyle(
        "SpectraBody",
        parent=styles["Normal"],
        fontSize=9.5,
        leading=13,
        textColor=colors.HexColor("#1e293b"),
    )
    small_style = ParagraphStyle(
        "SpectraSmall",
        parent=styles["Normal"],
        fontSize=8.5,
        leading=11.5,
        textColor=colors.HexColor("#334155"),
    )

    stats = batch.stats
    total_eval = max(1, stats.completed_count)
    pass_rate = (stats.pass_count / total_eval) * 100.0
    generated_at = datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC")

    story = []

    # ── Header ────────────────────────────────────────────────
    story.append(Paragraph("Spectra — AI Response Evaluation Report", title_style))
    story.append(
        Paragraph(
            f"Source: {_safe(batch.filename, 50)} (Batch ID: {_safe(batch.batch_id, 24)}) &nbsp;|&nbsp; Generated: {generated_at} &nbsp;|&nbsp; "
            f"Total Rows: {stats.total_rows} (Completed: {stats.completed_count}, Failed/Invalid: {stats.failed_count + stats.invalid_rows})",
            subtitle_style,
        )
    )

    # ── 1. Executive Summary ──────────────────────────────────
    story.append(Paragraph("1. Executive Summary", h2_style))
    summary_data = [
        ["Metric", "Value", "Metric", "Value"],
        [
            "Average Overall Score",
            f"{stats.avg_overall_score:.2f} / 10.0",
            "Pass Rate",
            f"{pass_rate:.1f}% ({stats.pass_count}/{stats.completed_count})",
        ],
        [
            "Pass / Needs Improvement / Fail",
            f"{stats.pass_count} / {stats.needs_improvement_count} / {stats.fail_count}",
            "Hallucination Frequency",
            f"{stats.hallucination_frequency:.1f}%",
        ],
    ]
    summary_table = Table(summary_data, colWidths=[1.9 * inch, 1.6 * inch, 1.9 * inch, 1.6 * inch])
    summary_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#312e81")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor("#f8fafc")),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                ("PADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(summary_table)
    story.append(Spacer(1, 8))

    # ── 2. Dimension Breakdown ────────────────────────────────
    story.append(Paragraph("2. Evaluation Dimension Breakdown", h2_style))
    dim_data = [
        ["Dimension", "Weight", "Average Score", "Quality Assessment"],
        ["Relevance Judge", "25%", f"{stats.avg_relevance:.2f} / 10", _score_band(stats.avg_relevance)],
        ["Accuracy Judge", "30%", f"{stats.avg_accuracy:.2f} / 10", _score_band(stats.avg_accuracy)],
        ["Hallucination Grounding", "30%", f"{stats.avg_hallucination:.2f} / 10", _score_band(stats.avg_hallucination)],
        ["Completeness Judge", "15%", f"{stats.avg_completeness:.2f} / 10", _score_band(stats.avg_completeness)],
    ]
    dim_table = Table(dim_data, colWidths=[2.1 * inch, 0.9 * inch, 1.5 * inch, 2.5 * inch])
    dim_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e293b")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f1f5f9")]),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                ("PADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(dim_table)
    story.append(Spacer(1, 8))

    # ── 3. Flagged Responses & Hallucination Audit ────────────
    story.append(Paragraph("3. Flagged Responses & Audit Details", h2_style))
    flagged_items = [
        item
        for item in batch.items
        if item.result
        and (
            (item.result.verdict and item.result.verdict.value in ("FAIL", "PARTIAL"))
            or bool(item.result.flagged_claims)
        )
    ]

    if not flagged_items:
        story.append(Paragraph("No flagged responses or hallucinations detected in this batch.", body_style))
    else:
        for item in flagged_items[:20]:
            res = item.result
            assert res is not None
            verdict_lbl = res.verdict_label or (res.verdict.value if res.verdict else "N/A")
            hal_lvl = res.hallucination_level.value.upper() if res.hallucination_level else "NONE"

            story.append(
                Paragraph(
                    f"<b>Row #{item.row_number} [{_safe(verdict_lbl, 30)}]</b> — "
                    f"Overall: {(res.overall_score or 0.0):.2f}/10 | Hallucination: {hal_lvl}<br/>"
                    f"<b>Question:</b> {_safe(res.question, 220)}<br/>"
                    f"<b>AI Response:</b> {_safe(res.ai_response, 240)}",
                    small_style,
                )
            )
            if res.flagged_claims:
                for fc in res.flagged_claims[:4]:
                    claim_txt = _safe(fc.get("claim", ""), 140)
                    status_txt = _safe(fc.get("status", "unsupported").upper(), 20)
                    reason_txt = _safe(fc.get("reason", ""), 160)
                    story.append(
                        Paragraph(
                            f"&nbsp;&nbsp;&bull; <b>[{status_txt}]</b> \"{claim_txt}\" &mdash; {reason_txt}",
                            small_style,
                        )
                    )
            if res.completeness and res.completeness.missing_aspects:
                missing_joined = "; ".join(_safe(m, 90) for m in res.completeness.missing_aspects[:3])
                story.append(
                    Paragraph(f"&nbsp;&nbsp;&bull; <b>Missing Aspects:</b> {missing_joined}", small_style)
                )
            story.append(Spacer(1, 6))

    # ── 4. Improvement Recommendations ────────────────────────
    story.append(Paragraph("4. Improvement Recommendations", h2_style))
    for idx, rec in enumerate(generate_recommendations(batch), start=1):
        story.append(Paragraph(f"{idx}. {_safe(rec, 500)}", body_style))
        story.append(Spacer(1, 4))

    doc.build(story)
    return buffer.getvalue()
