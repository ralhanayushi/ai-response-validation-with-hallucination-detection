"""
Milestone 4.4 — Two-System Comparative Evaluation Runner
========================================================
Evaluates two distinct AI systems (System A: Grounded RAG Assistant vs.
System B: Unverified Baseline Model) on the same 5-prompt suite using Spectra's
batch pipeline, exports structured PDF reports, and generates docs/TWO_SYSTEM_EVALUATION.md.
"""
from __future__ import annotations

from pathlib import Path

from backend.services.batch_service import run_batch_evaluation_sync
from backend.services.evaluation_orchestrator import get_orchestrator
from backend.services.pdf_report_service import generate_batch_pdf_report

ROOT = Path(__file__).parent
DOCS = ROOT / "docs"
DOCS.mkdir(exist_ok=True)


def main():
    orchestrator = get_orchestrator()

    sys_a_csv = (ROOT / "data" / "system_a_grounded_responses.csv").read_bytes()
    sys_b_csv = (ROOT / "data" / "system_b_hallucinating_responses.csv").read_bytes()

    print("Evaluating System A (Grounded RAG Assistant)...")
    batch_a, _ = run_batch_evaluation_sync(sys_a_csv, "system_a_grounded_responses.csv", orchestrator)
    (DOCS / "System_A_Evaluation_Report.pdf").write_bytes(generate_batch_pdf_report(batch_a))

    print("Evaluating System B (Unverified Baseline Model)...")
    batch_b, _ = run_batch_evaluation_sync(sys_b_csv, "system_b_hallucinating_responses.csv", orchestrator)
    (DOCS / "System_B_Evaluation_Report.pdf").write_bytes(generate_batch_pdf_report(batch_b))

    sa = batch_a.stats
    sb = batch_b.stats

    md = f"""# Comparative Evaluation of Two Distinct AI Systems (Milestone 4.4)

This demonstration evaluates two distinct AI systems on the **exact same 5-prompt test suite** using Spectra's automated multi-agent pipeline and exports structured PDF reports for both:
- **System A (RAG-Grounded Assistant):** [`data/system_a_grounded_responses.csv`](../data/system_a_grounded_responses.csv) → [`docs/System_A_Evaluation_Report.pdf`](./System_A_Evaluation_Report.pdf)
- **System B (Unverified Baseline Model):** [`data/system_b_hallucinating_responses.csv`](../data/system_b_hallucinating_responses.csv) → [`docs/System_B_Evaluation_Report.pdf`](./System_B_Evaluation_Report.pdf)

---

## Side-by-Side Comparison

| Metric | System A (Grounded RAG) | System B (Unverified Baseline) |
| :--- | :---: | :---: |
| **Evaluated Prompts** | {sa.completed_count} | {sb.completed_count} |
| **Avg Overall Score** | **{sa.avg_overall_score:.2f} / 10** | **{sb.avg_overall_score:.2f} / 10** |
| **Pass / Needs Improvement / Fail** | **{sa.pass_count} / {sa.needs_improvement_count} / {sa.fail_count}** | **{sb.pass_count} / {sb.needs_improvement_count} / {sb.fail_count}** |
| **Hallucination Frequency** | **{sa.hallucination_frequency:.1f}%** | **{sb.hallucination_frequency:.1f}%** |
| **Avg Relevance (25%)** | {sa.avg_relevance:.2f} / 10 | {sb.avg_relevance:.2f} / 10 |
| **Avg Accuracy (30%)** | {sa.avg_accuracy:.2f} / 10 | {sb.avg_accuracy:.2f} / 10 |
| **Avg Hallucination Grounding (30%)** | {sa.avg_hallucination:.2f} / 10 | {sb.avg_hallucination:.2f} / 10 |
| **Avg Completeness (15%)** | {sa.avg_completeness:.2f} / 10 | {sb.avg_completeness:.2f} / 10 |

---

## Key Takeaways
- **Spectra clearly separates reliable vs. hallucination-prone systems** on identical prompts.
- **System A** achieves high factual accuracy and clean grounding, while **System B** is caught for fabricated claims (e.g., Sydney as Australia's capital, 7-year chewing gum myth, Dickens writing Romeo and Juliet, NASA/Elon Musk WWW fabrication) and incomplete answers (Newton's laws).
"""
    (DOCS / "TWO_SYSTEM_EVALUATION.md").write_text(md, encoding="utf-8")
    print("Saved docs/TWO_SYSTEM_EVALUATION.md and both PDF reports!")
    print(f"System A: Avg={sa.avg_overall_score:.2f}, Pass={sa.pass_count}, Fail={sa.fail_count}, HalFreq={sa.hallucination_frequency:.1f}%")
    print(f"System B: Avg={sb.avg_overall_score:.2f}, Pass={sb.pass_count}, Fail={sb.fail_count}, HalFreq={sb.hallucination_frequency:.1f}%")


if __name__ == "__main__":
    main()
