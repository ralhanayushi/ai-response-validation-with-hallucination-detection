"""
Evaluation Scoring Dashboard — M4.1
===================================
Visualizes pass/fail rates, average dimension scores, hallucination frequency,
and quality trends across batch evaluations and stored audit history.
"""
from __future__ import annotations

import sys
from pathlib import Path

import httpx
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from backend.schemas.models import (
    BatchEvaluationResponse,
    BatchItemResult,
    BatchSummaryStats,
    EvaluationResult,
    HallucinationLevel,
    Verdict,
)
from backend.services.batch_service import compute_batch_stats
from backend.services.pdf_report_service import generate_batch_pdf_report
from frontend.config import API_BASE


_PLOTLY_LAYOUT_BASE = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(15, 17, 26, 0.45)",
    font=dict(family="Plus Jakarta Sans, sans-serif", color="#cbd5e1", size=12),
    margin=dict(l=24, r=24, t=42, b=24),
)


def _fetch_historical_evaluations(limit: int = 200) -> list[EvaluationResult]:
    """Fetch stored evaluations from the FastAPI backend."""
    try:
        resp = httpx.get(
            f"{API_BASE}/evaluations",
            params={"page": 1, "page_size": limit},
            timeout=5,
        )
        if resp.status_code == 200:
            data = resp.json()
            return [EvaluationResult(**item) for item in data.get("items", [])]
    except Exception:
        pass
    return []


def _results_to_batch_response(results: list[EvaluationResult], label: str) -> BatchEvaluationResponse:
    """Wrap a list of EvaluationResult objects into a BatchEvaluationResponse for unified analytics & PDF export."""
    completed = [r for r in results if r.overall_score is not None]
    items: list[BatchItemResult] = []
    for idx, res in enumerate(reversed(completed), start=1):
        items.append(
            BatchItemResult(
                row_number=idx,
                evaluation_id=res.evaluation_id,
                question=res.question,
                ai_response=res.ai_response,
                status="completed",
                result=res,
            )
        )
    stats = compute_batch_stats(items)
    return BatchEvaluationResponse(
        batch_id=label,
        filename=f"{label}.csv",
        stats=stats,
        items=items,
    )


def _render_verdict_donut(stats: BatchSummaryStats):
    labels = ["Pass", "Needs Improvement", "Fail"]
    values = [stats.pass_count, stats.needs_improvement_count, stats.fail_count]
    colors = ["#10b981", "#f59e0b", "#f43f5e"]

    fig = go.Figure(
        data=[
            go.Pie(
                labels=labels,
                values=values,
                hole=0.58,
                marker=dict(colors=colors, line=dict(color="#0b0d14", width=2)),
                textinfo="label+percent",
                textfont=dict(color="#ffffff", size=12),
                hovertemplate="%{label}: %{value} (%{percent})<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        **_PLOTLY_LAYOUT_BASE,
        title=dict(text="Verdict Distribution (Pass / Needs Improvement / Fail)", font=dict(size=14, color="#f8fafc")),
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=-0.15, xanchor="center", x=0.5),
        height=340,
    )
    st.plotly_chart(fig, use_container_width=True)


def _render_dimension_bars(stats: BatchSummaryStats):
    dims = ["Relevance (25%)", "Accuracy (30%)", "Hallucination (30%)", "Completeness (15%)"]
    scores = [
        stats.avg_relevance,
        stats.avg_accuracy,
        stats.avg_hallucination,
        stats.avg_completeness,
    ]
    colors = ["#38bdf8", "#818cf8", "#f43f5e", "#a855f7"]

    fig = go.Figure(
        data=[
            go.Bar(
                x=scores,
                y=dims,
                orientation="h",
                marker=dict(color=colors, line=dict(color="rgba(255,255,255,0.15)", width=1)),
                text=[f"{s:.2f}/10" for s in scores],
                textposition="outside",
                textfont=dict(color="#f8fafc", size=12),
                hovertemplate="%{y}: %{x:.2f} / 10<extra></extra>",
            )
        ]
    )
    fig.add_vline(x=7.0, line_dash="dash", line_color="#10b981", annotation_text="Pass (7.0)", annotation_position="top right")
    fig.add_vline(x=4.0, line_dash="dot", line_color="#f43f5e", annotation_text="Fail (4.0)", annotation_position="bottom right")
    fig.update_layout(
        **_PLOTLY_LAYOUT_BASE,
        title=dict(text="Average Dimension Scores (0–10)", font=dict(size=14, color="#f8fafc")),
        xaxis=dict(range=[0, 11.2], gridcolor="rgba(255,255,255,0.06)", title="Average Score"),
        yaxis=dict(autorange="reversed", gridcolor="rgba(255,255,255,0.04)"),
        height=340,
    )
    st.plotly_chart(fig, use_container_width=True)


def _render_hallucination_severity(items: list[BatchItemResult]):
    counts = {"none": 0, "minor": 0, "moderate": 0, "severe": 0}
    for item in items:
        if item.result and item.result.hallucination_level:
            lvl = item.result.hallucination_level.value
            if lvl in counts:
                counts[lvl] += 1

    levels = ["None (Clean)", "Minor", "Moderate", "Severe"]
    vals = [counts["none"], counts["minor"], counts["moderate"], counts["severe"]]
    colors = ["#10b981", "#fbbf24", "#f97316", "#f43f5e"]

    fig = go.Figure(
        data=[
            go.Bar(
                x=levels,
                y=vals,
                marker=dict(color=colors, line=dict(color="rgba(255,255,255,0.12)", width=1)),
                text=vals,
                textposition="outside",
                textfont=dict(color="#f8fafc", size=12),
                hovertemplate="%{x}: %{y} responses<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        **_PLOTLY_LAYOUT_BASE,
        title=dict(text="Hallucination Severity Breakdown", font=dict(size=14, color="#f8fafc")),
        xaxis=dict(gridcolor="rgba(255,255,255,0.04)"),
        yaxis=dict(gridcolor="rgba(255,255,255,0.06)", title="Response Count", dtick=1),
        height=330,
    )
    st.plotly_chart(fig, use_container_width=True)


def _render_quality_trends(items: list[BatchItemResult]):
    rows = []
    for item in items:
        res = item.result
        if not res:
            continue
        rows.append(
            {
                "Index": item.row_number,
                "Label": f"#{item.row_number}",
                "Overall": res.overall_score or 0.0,
                "Relevance": res.relevance.score if res.relevance else 0.0,
                "Accuracy": res.accuracy.score if res.accuracy else 0.0,
                "Hallucination": res.hallucination.score if res.hallucination else 0.0,
                "Completeness": res.completeness.score if res.completeness else 0.0,
            }
        )

    if not rows:
        st.info("Not enough evaluated rows to plot quality trends.")
        return

    df = pd.DataFrame(rows)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df["Label"],
            y=df["Overall"],
            name="Overall Score",
            mode="lines+markers",
            line=dict(color="#ffffff", width=3),
            marker=dict(size=8, color="#a855f7"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df["Label"],
            y=df["Accuracy"],
            name="Accuracy",
            mode="lines+markers",
            line=dict(color="#818cf8", width=1.8, dash="dot"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df["Label"],
            y=df["Hallucination"],
            name="Hallucination (10=Clean)",
            mode="lines+markers",
            line=dict(color="#f43f5e", width=1.8, dash="dot"),
        )
    )
    fig.add_hline(y=7.0, line_dash="dash", line_color="#10b981", annotation_text="Pass >= 7.0")
    fig.add_hline(y=4.0, line_dash="dot", line_color="#f43f5e", annotation_text="Fail < 4.0")

    fig.update_layout(
        **_PLOTLY_LAYOUT_BASE,
        title=dict(text="Quality & Dimension Trends Across Evaluations", font=dict(size=14, color="#f8fafc")),
        xaxis=dict(title="Evaluation Sequence", gridcolor="rgba(255,255,255,0.04)"),
        yaxis=dict(title="Score (0–10)", range=[0, 10.8], gridcolor="rgba(255,255,255,0.06)"),
        legend=dict(orientation="h", yanchor="bottom", y=-0.25, xanchor="center", x=0.5),
        height=350,
    )
    st.plotly_chart(fig, use_container_width=True)


def render():
    st.markdown("""
        <div style="margin-bottom: 1.6rem;">
            <div style="display: inline-flex; align-items: center; gap: 0.5rem; background: rgba(16, 185, 129, 0.12); border: 1px solid rgba(16, 185, 129, 0.3); border-radius: 9999px; padding: 0.3rem 0.85rem; margin-bottom: 0.8rem;">
                <span style="font-size: 0.8rem;">📈</span>
                <span style="font-size: 0.76rem; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase; color: #6ee7b7;">
                    Milestone 4.1 & 4.2 • Evaluation Scoring Dashboard & PDF Export
                </span>
            </div>
            <h1 class="hero-title" style="margin: 0; font-size: 2.4rem;">
                Evaluation <span class="gradient-text-purple">Scoring Dashboard</span>
            </h1>
            <p class="subtitle-muted" style="margin-top: 0.5rem; margin-bottom: 1.2rem;">
                Visualize pass/fail rates, average dimension scores, hallucination frequency, and quality trends, and export structured PDF audit reports.
            </p>
        </div>
    """, unsafe_allow_html=True)

    last_batch: BatchEvaluationResponse | None = st.session_state.get("last_batch_result")
    source_options = ["📚 All Stored Evaluations (SQLite History)"]
    if last_batch is not None:
        source_options.insert(0, f"📦 Latest Batch Run ({last_batch.stats.completed_count} items)")

    selected_source = st.radio("Analytics Data Source", source_options, horizontal=True)

    batch_data: BatchEvaluationResponse | None = None
    if selected_source.startswith("📦") and last_batch is not None:
        batch_data = last_batch
    else:
        hist = _fetch_historical_evaluations(limit=200)
        if hist:
            batch_data = _results_to_batch_response(hist, label="historical-audit-summary")

    if batch_data is None or batch_data.stats.completed_count == 0:
        st.info(
            "No completed evaluations found yet. Run a **Single Evaluation** or **Batch Evaluation** first to populate charts and PDF reports."
        )
        return

    stats = batch_data.stats
    total_eval = max(1, stats.completed_count)
    pass_rate = (stats.pass_count / total_eval) * 100.0

    # ── KPI Row ───────────────────────────────────────────────
    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        st.markdown(f"""
            <div class="stat-box">
                <div class="stat-title">Evaluated Responses</div>
                <div class="stat-val" style="color: #f8fafc;">{stats.completed_count}</div>
            </div>
        """, unsafe_allow_html=True)
    with k2:
        st.markdown(f"""
            <div class="stat-box">
                <div class="stat-title">Pass Rate</div>
                <div class="stat-val" style="color: #10b981;">{pass_rate:.1f}%</div>
            </div>
        """, unsafe_allow_html=True)
    with k3:
        st.markdown(f"""
            <div class="stat-box">
                <div class="stat-title">Avg Overall Score</div>
                <div class="stat-val" style="color: #818cf8;">{stats.avg_overall_score:.2f}<span style="font-size: 0.9rem; color: #64748b;">/10</span></div>
            </div>
        """, unsafe_allow_html=True)
    with k4:
        st.markdown(f"""
            <div class="stat-box">
                <div class="stat-title">Hallucination Freq</div>
                <div class="stat-val" style="color: #fb7185;">{stats.hallucination_frequency:.1f}%</div>
            </div>
        """, unsafe_allow_html=True)
    with k5:
        st.markdown(f"""
            <div class="stat-box">
                <div class="stat-title">Fail Count</div>
                <div class="stat-val" style="color: #f43f5e;">{stats.fail_count}</div>
            </div>
        """, unsafe_allow_html=True)

    st.write("")

    # ── Row 1 Charts: Verdict Donut + Dimension Averages ──────
    c_left, c_right = st.columns(2)
    with c_left:
        _render_verdict_donut(stats)
    with c_right:
        _render_dimension_bars(stats)

    # ── Row 2 Charts: Hallucination Severity + Quality Trends ─
    c_left2, c_right2 = st.columns(2)
    with c_left2:
        _render_hallucination_severity(batch_data.items)
    with c_right2:
        _render_quality_trends(batch_data.items)

    st.write("")

    # ── Structured PDF Report Export (M4.2) ───────────────────
    st.markdown("""
        <div class="glass-card" style="margin-top: 0.5rem;">
            <h4 style="margin: 0 0 0.4rem 0; color: #ffffff;">📄 Export Structured PDF Evaluation Report</h4>
            <p style="margin: 0; color: #94a3b8; font-size: 0.9rem;">
                Generates a formal PDF report containing the executive summary, dimension breakdowns, flagged/hallucinated responses, and improvement recommendations.
            </p>
        </div>
    """, unsafe_allow_html=True)

    pdf_bytes = generate_batch_pdf_report(batch_data)
    st.download_button(
        label="⬇️ Download Structured PDF Summary Report",
        data=pdf_bytes,
        file_name=f"spectra_evaluation_report_{batch_data.batch_id[:16]}.pdf",
        mime="application/pdf",
        use_container_width=True,
    )
