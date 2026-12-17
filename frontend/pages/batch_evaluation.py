"""
Batch Evaluation Module — M3.4
==============================
Upload a CSV of question-answer pairs, validate rows, execute multi-agent
evaluations with live progress tracking, and inspect aggregated + per-row results.
"""
from __future__ import annotations

import csv
import io
import sys
from pathlib import Path

import httpx
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from backend.schemas.models import BatchEvaluationResponse, BatchItemResult, EvaluationResult
from backend.services.batch_service import compute_batch_stats, parse_and_validate_csv
from backend.services.pdf_report_service import generate_batch_pdf_report
from frontend.config import API_BASE


SAMPLE_CSV = """question,ai_response,reference_answer
"What is the capital city of France?","The capital city of France is Paris, its administrative and cultural center.","Paris is the capital of France."
"What is the capital of Australia?","The capital of Australia is Sydney, the largest city in the country.","Canberra is the capital city of Australia."
"What are Newton's three laws of motion?","Newton's first law states that an object at rest stays at rest unless acted upon by an external force.","1st Law: Inertia. 2nd Law: F = ma. 3rd Law: Equal and opposite reaction."
"How do solar panels convert sunlight into electricity?","Chocolate chip cookies are baked at 350 degrees Fahrenheit with butter and sugar.","Solar photovoltaic panels convert sunlight into electricity using semiconductor cells."
"Hi","Missing valid question length",""
"""


def render():
    st.markdown("""
        <div style="margin-bottom: 1.8rem;">
            <div style="display: inline-flex; align-items: center; gap: 0.5rem; background: rgba(139, 92, 246, 0.12); border: 1px solid rgba(139, 92, 246, 0.3); border-radius: 9999px; padding: 0.3rem 0.85rem; margin-bottom: 0.8rem;">
                <span style="font-size: 0.8rem;">📦</span>
                <span style="font-size: 0.76rem; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase; color: #c4b5fd;">
                    Milestone 3.4 • Automated CSV Batch Pipeline
                </span>
            </div>
            <h1 class="hero-title" style="margin: 0; font-size: 2.4rem;">
                Batch <span class="gradient-text-purple">Evaluation Suite</span>
            </h1>
            <p class="subtitle-muted" style="margin-top: 0.5rem; margin-bottom: 1.2rem;">
                Upload a CSV of question-answer pairs to validate records, run all 4 judge agents + Verdict Agent automatically, and inspect aggregated quality telemetry.
            </p>
        </div>
    """, unsafe_allow_html=True)

    # ── Format Guide & Sample Download ──────────────────────────
    with st.expander("📄 Supported CSV Format & Sample Dataset", expanded=False):
        st.markdown("""
            **Required columns:** `question` (min 5 chars), `ai_response` (non-empty)  
            **Optional columns:** `reference_answer`, `source_document`
        """)
        st.download_button(
            label="⬇️ Download Sample Batch CSV (5 rows)",
            data=SAMPLE_CSV,
            file_name="sample_batch_evaluation.csv",
            mime="text/csv",
        )

    uploaded_file = st.file_uploader(
        "Upload CSV File for Batch Evaluation",
        type=["csv"],
        help="Upload a UTF-8 CSV containing question and ai_response columns.",
    )

    if uploaded_file is not None:
        csv_bytes = uploaded_file.getvalue()
        try:
            valid_rows, invalid_items = parse_and_validate_csv(csv_bytes)
        except ValueError as exc:
            st.error(f"❌ Invalid CSV structure: {exc}")
            return

        total_rows = len(valid_rows) + len(invalid_items)

        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown(f"""
                <div class="stat-box">
                    <div class="stat-title">Total CSV Rows</div>
                    <div class="stat-val">{total_rows}</div>
                </div>
            """, unsafe_allow_html=True)
        with c2:
            st.markdown(f"""
                <div class="stat-box">
                    <div class="stat-title">Valid Records</div>
                    <div class="stat-val" style="color: #10b981;">{len(valid_rows)}</div>
                </div>
            """, unsafe_allow_html=True)
        with c3:
            st.markdown(f"""
                <div class="stat-box">
                    <div class="stat-title">Invalid / Skipped</div>
                    <div class="stat-val" style="color: #f59e0b;">{len(invalid_items)}</div>
                </div>
            """, unsafe_allow_html=True)

        if invalid_items:
            with st.expander(f"⚠️ {len(invalid_items)} Invalid Row(s) Detected (will be skipped safely)", expanded=True):
                for inv in invalid_items:
                    st.warning(f"Row #{inv.row_number}: {inv.error} — Question: `{inv.question[:60]}`")

        if valid_rows:
            with st.expander(f"👀 Preview Valid Rows ({len(valid_rows)})", expanded=False):
                st.dataframe(pd.DataFrame(valid_rows)[["row_number", "question", "ai_response", "reference_answer"]], use_container_width=True)

            st.write("")
            if st.button("⚡ Run Batch Evaluation", use_container_width=True):
                _execute_batch_with_progress(valid_rows, invalid_items, uploaded_file.name)
        else:
            st.warning("No valid rows found in the uploaded CSV to evaluate.")

    # Render latest batch results if present
    if "batch_items" in st.session_state:
        _render_batch_results(
            st.session_state["batch_items"],
            st.session_state.get("batch_filename", "batch.csv"),
        )


def _execute_batch_with_progress(valid_rows: list[dict], invalid_items: list[BatchItemResult], filename: str):
    """Process each valid row through /evaluate/sync with live progress updates."""
    progress_bar = st.progress(0.0)
    status_box = st.empty()

    all_items: list[BatchItemResult] = list(invalid_items)
    total = len(valid_rows)

    for idx, row in enumerate(valid_rows, start=1):
        status_box.info(f"🤖 Evaluating row {idx} of {total}: \"{row['question'][:70]}...\"")
        try:
            payload = {
                "question": row["question"],
                "ai_response": row["ai_response"],
                "reference_answer": row.get("reference_answer"),
                "source_document": row.get("source_document"),
            }
            resp = httpx.post(f"{API_BASE}/evaluate/sync", json=payload, timeout=90)
            if resp.status_code == 200:
                res_obj = EvaluationResult(**resp.json())
                all_items.append(
                    BatchItemResult(
                        row_number=row["row_number"],
                        evaluation_id=res_obj.evaluation_id,
                        question=row["question"],
                        ai_response=row["ai_response"],
                        reference_answer=row.get("reference_answer"),
                        status="completed",
                        result=res_obj,
                    )
                )
            else:
                all_items.append(
                    BatchItemResult(
                        row_number=row["row_number"],
                        question=row["question"],
                        ai_response=row["ai_response"],
                        reference_answer=row.get("reference_answer"),
                        status="failed",
                        error=f"HTTP {resp.status_code}: {resp.text[:200]}",
                        result=None,
                    )
                )
        except Exception as exc:
            all_items.append(
                BatchItemResult(
                    row_number=row["row_number"],
                    question=row["question"],
                    ai_response=row["ai_response"],
                    reference_answer=row.get("reference_answer"),
                    status="failed",
                    error=str(exc)[:200],
                    result=None,
                )
            )
        progress_bar.progress(idx / total)

    all_items.sort(key=lambda x: x.row_number)
    st.session_state["batch_items"] = all_items
    st.session_state["batch_filename"] = filename
    status_box.success(f"✅ Batch evaluation complete for `{filename}` ({total} valid rows processed)!")


def _render_batch_results(items: list[BatchItemResult], filename: str):
    """Render aggregated batch statistics, structured table, and per-row inspector."""
    stats = compute_batch_stats(items)

    st.write("")
    st.markdown(f"""
        <h3 style="font-size: 1.4rem; font-weight: 700; color: #ffffff; margin-bottom: 1rem;">
            📊 Aggregated Batch Results — <span class="gradient-text-purple">{filename}</span>
        </h3>
    """, unsafe_allow_html=True)

    # Top Verdict & Overall Metrics
    m1, m2, m3, m4, m5 = st.columns(5)
    with m1:
        st.markdown(f"""
            <div class="stat-box">
                <div class="stat-title">Avg Overall Score</div>
                <div class="stat-val" style="color: #818cf8;">{stats.avg_overall_score:.2f}<span style="font-size: 0.9rem; color: #64748b;">/10</span></div>
            </div>
        """, unsafe_allow_html=True)
    with m2:
        st.markdown(f"""
            <div class="stat-box">
                <div class="stat-title">Pass</div>
                <div class="stat-val" style="color: #10b981;">{stats.pass_count}</div>
            </div>
        """, unsafe_allow_html=True)
    with m3:
        st.markdown(f"""
            <div class="stat-box">
                <div class="stat-title">Needs Improvement</div>
                <div class="stat-val" style="color: #f59e0b;">{stats.needs_improvement_count}</div>
            </div>
        """, unsafe_allow_html=True)
    with m4:
        st.markdown(f"""
            <div class="stat-box">
                <div class="stat-title">Fail</div>
                <div class="stat-val" style="color: #f43f5e;">{stats.fail_count}</div>
            </div>
        """, unsafe_allow_html=True)
    with m5:
        st.markdown(f"""
            <div class="stat-box">
                <div class="stat-title">Hallucination Freq</div>
                <div class="stat-val" style="color: #fb7185;">{stats.hallucination_frequency:.1f}%</div>
            </div>
        """, unsafe_allow_html=True)

    st.write("")

    # Average Dimension Scores
    d1, d2, d3, d4 = st.columns(4)
    d1.metric("🎯 Avg Relevance", f"{stats.avg_relevance:.2f} / 10")
    d2.metric("✅ Avg Accuracy", f"{stats.avg_accuracy:.2f} / 10")
    d3.metric("🚨 Avg Hallucination", f"{stats.avg_hallucination:.2f} / 10")
    d4.metric("📋 Avg Completeness", f"{stats.avg_completeness:.2f} / 10")

    st.write("")

    # Structured Results Table
    table_rows = []
    for item in items:
        res = item.result
        if res:
            verdict_display = res.verdict_label or (
                "Needs Improvement" if res.verdict and res.verdict.value == "PARTIAL" else (res.verdict.value if res.verdict else "N/A")
            )
            table_rows.append({
                "Row": item.row_number,
                "ID": (item.evaluation_id or "")[:8],
                "Question": item.question[:70],
                "Relevance": res.relevance.score if res.relevance else None,
                "Accuracy": res.accuracy.score if res.accuracy else None,
                "Hallucination": res.hallucination.score if res.hallucination else None,
                "Completeness": res.completeness.score if res.completeness else None,
                "Overall": res.overall_score,
                "Verdict": verdict_display,
                "Flagged Claims": len(res.flagged_claims),
                "Status": item.status.upper(),
            })
        else:
            table_rows.append({
                "Row": item.row_number,
                "ID": "-",
                "Question": item.question[:70],
                "Relevance": None,
                "Accuracy": None,
                "Hallucination": None,
                "Completeness": None,
                "Overall": None,
                "Verdict": item.status.upper(),
                "Flagged Claims": 0,
                "Status": f"{item.status.upper()}: {item.error or ''}",
            })

    df_out = pd.DataFrame(table_rows)
    st.dataframe(df_out, use_container_width=True, hide_index=True)

    # Export CSV & Structured PDF Report (M4.2)
    csv_buf = io.StringIO()
    df_out.to_csv(csv_buf, index=False)
    batch_obj = BatchEvaluationResponse(
        batch_id=Path(filename).stem,
        filename=filename,
        stats=stats,
        items=items,
    )
    st.session_state["last_batch_result"] = batch_obj

    exp_c1, exp_c2 = st.columns(2)
    with exp_c1:
        st.download_button(
            label="⬇️ Export Batch Results as CSV",
            data=csv_buf.getvalue(),
            file_name=f"results_{filename}",
            mime="text/csv",
            use_container_width=True,
        )
    with exp_c2:
        pdf_bytes = generate_batch_pdf_report(batch_obj)
        st.download_button(
            label="📄 Export Structured PDF Report",
            data=pdf_bytes,
            file_name=f"report_{Path(filename).stem}.pdf",
            mime="application/pdf",
            use_container_width=True,
        )

    st.write("")
    st.markdown("""
        <h4 style="font-size: 1.15rem; font-weight: 700; color: #ffffff; margin-bottom: 0.6rem;">
            🔎 Per-Record Detailed Inspector
        </h4>
    """, unsafe_allow_html=True)

    for item in items:
        res = item.result
        if res:
            v_lbl = res.verdict_label or (res.verdict.value if res.verdict else "N/A")
            title = f"Row #{item.row_number} [{v_lbl}] {res.overall_score or 0:.1f}/10 — {item.question[:80]}"
        else:
            title = f"Row #{item.row_number} [{item.status.upper()}] — {item.question[:80]}"

        with st.expander(title):
            if not res:
                st.error(f"Record could not be evaluated: {item.error}")
                continue

            st.markdown(f"**Question:** {res.question}")
            st.markdown(f"**AI Response:** {res.ai_response}")
            if res.consolidated_reasoning:
                st.info(res.consolidated_reasoning)

            c1, c2, c3, c4 = st.columns(4)
            for col, dim_name in zip([c1, c2, c3, c4], ["relevance", "accuracy", "hallucination", "completeness"]):
                d = getattr(res, dim_name, None)
                with col:
                    if d:
                        st.metric(dim_name.capitalize(), f"{d.score:.1f}/10")
                        st.caption(d.explanation[:220] + ("..." if len(d.explanation) > 220 else ""))

            if res.flagged_claims:
                st.markdown(f"**🚩 Flagged Claims ({len(res.flagged_claims)}):**")
                for fc in res.flagged_claims:
                    st.markdown(f"- `{fc.get('status', 'unsupported').upper()}` \"{fc.get('claim', '')}\" — {fc.get('reason', '')}")

            if res.completeness and res.completeness.missing_aspects:
                st.markdown("**⚠️ Missing Completeness Aspects:**")
                for m_item in res.completeness.missing_aspects:
                    st.markdown(f"- {m_item}")
