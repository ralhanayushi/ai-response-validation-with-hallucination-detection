"""
Generate a comprehensive learning PDF for the AI Response Validation System.
Uses ReportLab for rich formatting and block diagrams.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm, mm
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    PageBreak, HRFlowable, KeepTogether
)
from reportlab.graphics.shapes import (
    Drawing, Rect, String, Line, Polygon,
    Group, Circle
)
from reportlab.graphics import renderPDF
from reportlab.platypus.flowables import Flowable

# ── Color Palette ──────────────────────────────────────────────
C_NAVY     = colors.HexColor("#0d1b2a")
C_BLUE     = colors.HexColor("#1a73e8")
C_LBLUE    = colors.HexColor("#4a90d9")
C_PURPLE   = colors.HexColor("#7c5cbf")
C_GREEN    = colors.HexColor("#2ecc71")
C_ORANGE   = colors.HexColor("#f39c12")
C_RED      = colors.HexColor("#e74c3c")
C_TEAL     = colors.HexColor("#16a085")
C_LIGHT    = colors.HexColor("#f0f4f8")
C_MUTED    = colors.HexColor("#8892b0")
C_WHITE    = colors.white
C_DARK     = colors.HexColor("#1e2235")
C_YELLOW   = colors.HexColor("#f1c40f")

W, H = A4


# ── Helper: Draw a rounded box with label ─────────────────────
def box(d, x, y, w, h, fill, label, label_color=colors.white,
        font_size=9, radius=6, sublabel=None):
    d.add(Rect(x, y, w, h, rx=radius, ry=radius, fillColor=fill,
               strokeColor=colors.white, strokeWidth=0.5))
    cy = y + h / 2 + (3 if sublabel else 0)
    d.add(String(x + w / 2, cy, label,
                 fontSize=font_size, fillColor=label_color,
                 textAnchor="middle", fontName="Helvetica-Bold"))
    if sublabel:
        d.add(String(x + w / 2, y + h / 2 - 8, sublabel,
                     fontSize=7, fillColor=label_color,
                     textAnchor="middle", fontName="Helvetica"))


def arrow_down(d, x, y, length=20, color=C_MUTED):
    d.add(Line(x, y, x, y - length + 6,
               strokeColor=color, strokeWidth=1.5))
    d.add(Polygon([x - 4, y - length + 6, x + 4, y - length + 6, x, y - length],
                  fillColor=color, strokeColor=color))


def arrow_right(d, x, y, length=30, color=C_MUTED):
    d.add(Line(x, y, x + length - 6, y,
               strokeColor=color, strokeWidth=1.5))
    d.add(Polygon([x + length - 6, y + 4, x + length - 6, y - 4, x + length, y],
                  fillColor=color, strokeColor=color))


# ── Diagram 1: Big Picture ─────────────────────────────────────
def diagram_big_picture():
    dw, dh = 480, 200
    d = Drawing(dw, dh)
    d.add(Rect(0, 0, dw, dh, fillColor=C_NAVY, strokeColor=None))

    # User
    box(d, 10, 75, 90, 50, C_BLUE, "👤 User", font_size=9)
    arrow_right(d, 100, 100, 40, C_LBLUE)

    # Input Module
    box(d, 140, 65, 100, 70, C_PURPLE, "Evaluation", font_size=9,
        sublabel="Input Module")
    arrow_right(d, 240, 100, 40, C_LBLUE)

    # Orchestrator
    box(d, 280, 55, 100, 90, C_TEAL, "Evaluation", font_size=9,
        sublabel="Orchestrator")

    # Down from orchestrator
    arrow_down(d, 330, 55, 30, C_LBLUE)

    # KB
    box(d, 280, 10, 100, 40, C_ORANGE, "Knowledge", font_size=8,
        sublabel="Base (ChromaDB)")

    # Right from orchestrator
    arrow_right(d, 380, 100, 40, C_LBLUE)

    # Result
    box(d, 420, 75, 55, 50, C_GREEN, "VERDICT", font_size=9)

    # Labels at top
    d.add(String(dw / 2, dh - 15,
                 "High-Level: What Happens When You Submit an Evaluation",
                 fontSize=10, fillColor=C_WHITE,
                 textAnchor="middle", fontName="Helvetica-Bold"))
    return d


# ── Diagram 2: RAG Pipeline ────────────────────────────────────
def diagram_rag():
    dw, dh = 480, 190
    d = Drawing(dw, dh)
    d.add(Rect(0, 0, dw, dh, fillColor=C_NAVY, strokeColor=None))

    d.add(String(dw / 2, dh - 15,
                 "RAG (Retrieval-Augmented Generation) Pipeline",
                 fontSize=10, fillColor=C_WHITE,
                 textAnchor="middle", fontName="Helvetica-Bold"))

    # Step boxes
    steps = [
        (10, C_BLUE,   "1. Question",   "Input"),
        (115, C_PURPLE, "2. Embed",     "SentenceTransformers"),
        (220, C_TEAL,   "3. Search",    "ChromaDB"),
        (325, C_ORANGE, "4. Top-5",     "Evidence Chunks"),
        (415, C_GREEN,  "5. Ground",    "LLM Judge"),
    ]
    for i, (x, col, label, sub) in enumerate(steps):
        box(d, x, 90, 90, 60, col, label, font_size=8, sublabel=sub)
        if i < len(steps) - 1:
            arrow_right(d, x + 90, 120, 25, C_LBLUE)

    # Dataset boxes below
    d.add(String(240, 72, "Knowledge Base contains:", fontSize=8,
                 fillColor=C_MUTED, textAnchor="middle"))
    box(d, 140, 10, 100, 35, C_DARK, "TruthfulQA", font_size=8,
        sublabel="817 questions")
    box(d, 255, 10, 100, 35, C_DARK, "SQuAD", font_size=8,
        sublabel="100K+ QA pairs")
    # arrows up
    d.add(Line(190, 45, 280, 90, strokeColor=C_MUTED,
               strokeWidth=1, strokeDashArray=[2, 2]))
    d.add(Line(305, 45, 280, 90, strokeColor=C_MUTED,
               strokeWidth=1, strokeDashArray=[2, 2]))
    return d


# ── Diagram 3: 4 Agents ────────────────────────────────────────
def diagram_agents():
    dw, dh = 480, 230
    d = Drawing(dw, dh)
    d.add(Rect(0, 0, dw, dh, fillColor=C_NAVY, strokeColor=None))

    d.add(String(dw / 2, dh - 15,
                 "The 4 Judge Agents — What Each One Does",
                 fontSize=10, fillColor=C_WHITE,
                 textAnchor="middle", fontName="Helvetica-Bold"))

    # Orchestrator center-top
    box(d, 165, 160, 150, 45, C_TEAL, "Evaluation Orchestrator",
        font_size=9)

    # 4 agents below
    agents = [
        (10,   C_BLUE,   "Relevance", "Judge", "25%\n0–10"),
        (130,  C_PURPLE, "Accuracy",  "Judge", "30%\n0–10"),
        (250,  C_RED,    "Hallucination","Detector","30%\n0–10"),
        (370,  C_GREEN,  "Completeness","Judge","15%\n0–10"),
    ]
    for x, col, l1, l2, pct in agents:
        box(d, x, 75, 100, 65, col, l1, font_size=9, sublabel=l2)
        d.add(String(x + 50, 80, pct, fontSize=7,
                     fillColor=C_WHITE, textAnchor="middle"))
        # Arrow from orchestrator
        d.add(Line(240, 160, x + 50, 140,
                   strokeColor=C_LBLUE, strokeWidth=1.2))
        arrow_down(d, x + 50, 75, 25, col)

    # Verdict box
    box(d, 165, 10, 150, 45, C_YELLOW, "FINAL VERDICT",
        label_color=C_DARK, font_size=10)
    d.add(String(dw / 2, 25, "PASS  |  PARTIAL  |  FAIL",
                 fontSize=8, fillColor=C_DARK,
                 textAnchor="middle", fontName="Helvetica"))

    # arrows from agents to verdict
    for x, _, _, _, _ in agents:
        d.add(Line(x + 50, 75, 240, 55,
                   strokeColor=C_MUTED, strokeWidth=1,
                   strokeDashArray=[2, 2]))
    return d


# ── Diagram 4: Tech Stack ──────────────────────────────────────
def diagram_tech_stack():
    dw, dh = 480, 200
    d = Drawing(dw, dh)
    d.add(Rect(0, 0, dw, dh, fillColor=C_NAVY, strokeColor=None))

    d.add(String(dw / 2, dh - 15,
                 "Technology Stack — Layer by Layer",
                 fontSize=10, fillColor=C_WHITE,
                 textAnchor="middle", fontName="Helvetica-Bold"))

    layers = [
        (C_BLUE,   "Frontend Layer",   "Streamlit (Python Web UI)"),
        (C_PURPLE, "API Layer",        "FastAPI + Uvicorn (REST Backend)"),
        (C_TEAL,   "LLM Layer",        "Google Gemini (gemini-2.0-flash)"),
        (C_ORANGE, "Embedding Layer",  "SentenceTransformers (all-MiniLM-L6-v2)"),
        (C_GREEN,  "Storage Layer",    "ChromaDB (vectors) + SQLite (results)"),
    ]
    y = 150
    for col, label, sublabel in layers:
        box(d, 20, y - 25, 440, 24, col, label,
            font_size=9, sublabel=None, radius=4)
        d.add(String(dw / 2 + 30, y - 13, sublabel,
                     fontSize=8, fillColor=C_WHITE,
                     textAnchor="middle", fontName="Helvetica"))
        y -= 30
    return d


# ── Diagram 5: Scoring ─────────────────────────────────────────
def diagram_scoring():
    dw, dh = 480, 160
    d = Drawing(dw, dh)
    d.add(Rect(0, 0, dw, dh, fillColor=C_NAVY, strokeColor=None))

    d.add(String(dw / 2, dh - 15,
                 "How the Final Score is Calculated",
                 fontSize=10, fillColor=C_WHITE,
                 textAnchor="middle", fontName="Helvetica-Bold"))

    # Score bars
    scores = [
        ("Relevance",     8.0, 0.25, C_BLUE),
        ("Accuracy",      7.5, 0.30, C_PURPLE),
        ("Hallucination", 9.0, 0.30, C_GREEN),
        ("Completeness",  7.0, 0.15, C_ORANGE),
    ]
    y = 110
    bar_max = 300
    for name, score, weight, col in scores:
        d.add(String(10, y + 3, f"{name} (×{weight})",
                     fontSize=8, fillColor=C_WHITE))
        # background
        d.add(Rect(140, y, bar_max, 14, fillColor=C_DARK,
                   strokeColor=None, rx=4))
        # fill
        d.add(Rect(140, y, bar_max * score / 10, 14,
                   fillColor=col, strokeColor=None, rx=4))
        d.add(String(140 + bar_max * score / 10 + 5, y + 3,
                     f"{score}/10",
                     fontSize=8, fillColor=C_WHITE))
        y -= 22

    # Formula
    d.add(String(dw / 2, 12,
                 "Overall = (8×0.25 + 7.5×0.30 + 9×0.30 + 7×0.15) = 8.1 → PASS ✓",
                 fontSize=8, fillColor=C_YELLOW,
                 textAnchor="middle", fontName="Helvetica-Bold"))
    return d


# ── Diagram 6: Full Data Flow ──────────────────────────────────
def diagram_full_flow():
    dw, dh = 480, 300
    d = Drawing(dw, dh)
    d.add(Rect(0, 0, dw, dh, fillColor=C_NAVY, strokeColor=None))

    d.add(String(dw / 2, dh - 15,
                 "Complete Data Flow — End to End",
                 fontSize=10, fillColor=C_WHITE,
                 textAnchor="middle", fontName="Helvetica-Bold"))

    items = [
        (C_BLUE,   "User submits: Question + AI Response + (optional) Reference Answer"),
        (C_PURPLE, "FastAPI validates input with Pydantic → saves to SQLite [PENDING]"),
        (C_TEAL,   "Evaluation Orchestrator kicks off the pipeline"),
        (C_ORANGE, "RAG: embed question → ChromaDB search → retrieve top-5 evidence chunks"),
        (C_RED,    "4 Gemini Judge Agents score independently (Relevance/Accuracy/Hallucination/Completeness)"),
        (C_GREEN,  "Weighted average → Verdict (PASS/PARTIAL/FAIL) → saved to SQLite [DONE]"),
        (C_YELLOW, "Result returned to Streamlit Dashboard → displayed to user"),
    ]
    y = 255
    for col, text in items:
        d.add(Rect(10, y - 2, 10, 14, fillColor=col,
                   strokeColor=None, rx=2))
        d.add(String(28, y + 2, text, fontSize=8,
                     fillColor=C_WHITE, fontName="Helvetica"))
        if y > 60:
            d.add(Line(15, y - 2, 15, y - 10,
                       strokeColor=C_MUTED, strokeWidth=1,
                       strokeDashArray=[2, 2]))
        y -= 30
    return d


class DrawingFlowable(Flowable):
    def __init__(self, drawing):
        Flowable.__init__(self)
        self.drawing = drawing
        self.width = drawing.width
        self.height = drawing.height

    def draw(self):
        renderPDF.draw(self.drawing, self.canv, 0, 0)


# ── Build the PDF ──────────────────────────────────────────────
def build_pdf():
    out = Path("C:/Users/HP/.gemini/antigravity/scratch/ai-response-validator/AI_Validator_Learning_Guide.pdf")
    doc = SimpleDocTemplate(
        str(out),
        pagesize=A4,
        rightMargin=2 * cm, leftMargin=2 * cm,
        topMargin=2 * cm, bottomMargin=2 * cm,
    )

    styles = getSampleStyleSheet()

    # Custom styles
    def S(name, **kw):
        return ParagraphStyle(name, **kw)

    H1 = S("H1", fontSize=22, textColor=C_BLUE, spaceAfter=8,
            fontName="Helvetica-Bold", alignment=TA_CENTER)
    H2 = S("H2", fontSize=15, textColor=C_PURPLE, spaceAfter=6,
            spaceBefore=14, fontName="Helvetica-Bold")
    H3 = S("H3", fontSize=12, textColor=C_TEAL, spaceAfter=4,
            spaceBefore=10, fontName="Helvetica-Bold")
    BODY = S("BODY", fontSize=10, textColor=colors.HexColor("#2d3748"),
             spaceAfter=6, fontName="Helvetica", leading=16,
             alignment=TA_JUSTIFY)
    BULLET = S("BULLET", fontSize=10, textColor=colors.HexColor("#2d3748"),
               spaceAfter=4, fontName="Helvetica", leading=15,
               leftIndent=15, bulletIndent=5)
    CODE = S("CODE", fontSize=8.5, textColor=C_NAVY,
             backColor=C_LIGHT, fontName="Courier",
             spaceAfter=6, leftIndent=10, rightIndent=10,
             leading=14, borderPadding=6)
    CAPTION = S("CAPTION", fontSize=8, textColor=C_MUTED,
                alignment=TA_CENTER, spaceAfter=8, fontName="Helvetica-Oblique")
    COVER_SUB = S("COVER_SUB", fontSize=13, textColor=C_MUTED,
                  alignment=TA_CENTER, fontName="Helvetica")
    TIP = S("TIP", fontSize=9.5, textColor=colors.HexColor("#1a4731"),
            backColor=colors.HexColor("#d4edda"), fontName="Helvetica",
            leftIndent=12, rightIndent=12, spaceAfter=8, leading=15,
            borderPadding=8)
    NOTE = S("NOTE", fontSize=9.5, textColor=colors.HexColor("#0c3360"),
             backColor=colors.HexColor("#cce5ff"), fontName="Helvetica",
             leftIndent=12, rightIndent=12, spaceAfter=8, leading=15,
             borderPadding=8)
    WARN = S("WARN", fontSize=9.5, textColor=colors.HexColor("#533f03"),
             backColor=colors.HexColor("#fff3cd"), fontName="Helvetica",
             leftIndent=12, rightIndent=12, spaceAfter=8, leading=15,
             borderPadding=8)

    sp = lambda n=1: Spacer(1, n * 0.4 * cm)
    hr = lambda: HRFlowable(width="100%", thickness=1,
                             color=C_LIGHT, spaceAfter=6, spaceBefore=6)

    story = []

    # ── COVER PAGE ─────────────────────────────────────────────
    story += [
        sp(5),
        Paragraph("🔍 AI Response Validation System", H1),
        Paragraph("with Hallucination Detection", H1),
        sp(1),
        Paragraph("Your Complete Learning Guide", COVER_SUB),
        sp(0.5),
        Paragraph("Infosys Springboard Internship — Milestone 1", COVER_SUB),
        sp(2),
        HRFlowable(width="60%", thickness=2, color=C_BLUE,
                   spaceAfter=20, spaceBefore=0),
        sp(1),
        Paragraph("📌 What you will understand after reading this:", H3),
        sp(0.5),
    ]

    toc_data = [
        ["#", "Topic", "What You'll Learn"],
        ["1", "The Big Picture", "What this project is and why it matters"],
        ["2", "Core Concepts", "Hallucination, RAG, Embeddings, Vector DB"],
        ["3", "System Architecture", "How all parts connect together"],
        ["4", "The 4 Judge Agents", "What each agent does and why"],
        ["5", "Knowledge Base", "TruthfulQA, SQuAD, ChromaDB explained"],
        ["6", "Scoring System", "How we calculate the final verdict"],
        ["7", "Tech Stack", "Every technology and why we chose it"],
        ["8", "Project File Structure", "What each file does"],
        ["9", "API Endpoints", "What the backend exposes"],
        ["10", "Quick Reference", "Cheat sheet for the meeting"],
    ]
    toc_table = Table(toc_data, colWidths=[1 * cm, 5 * cm, 10 * cm])
    toc_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), C_BLUE),
        ("TEXTCOLOR", (0, 0), (-1, 0), C_WHITE),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, 0), 10),
        ("BACKGROUND", (0, 1), (-1, -1), C_LIGHT),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1),
         [colors.white, C_LIGHT]),
        ("FONTSIZE", (0, 1), (-1, -1), 9),
        ("GRID", (0, 0), (-1, -1), 0.5, C_MUTED),
        ("PADDING", (0, 0), (-1, -1), 6),
        ("ALIGN", (0, 0), (0, -1), "CENTER"),
    ]))
    story += [toc_table, PageBreak()]

    # ── SECTION 1: BIG PICTURE ─────────────────────────────────
    story += [
        Paragraph("Section 1 — The Big Picture", H2), hr(),
        Paragraph("1.1  What Is This Project?", H3),
        Paragraph(
            "AI tools like ChatGPT, Gemini, and Claude are being used everywhere — in schools, "
            "hospitals, businesses. But there is a serious problem: <b>they sometimes lie</b>. "
            "They give wrong answers very confidently. This is called a <b>hallucination</b>. "
            "You cannot manually check every AI response — there are millions of them. So we "
            "built a system that <b>automatically evaluates</b> whether an AI's answer is good or not.",
            BODY),
        sp(),
        Paragraph("🎯  In one line:", H3),
        Paragraph(
            "<b>\"A tool that checks AI responses and gives them a score — like a smart examiner "
            "for AI output.\"</b>", NOTE),
        sp(),
        Paragraph("1.2  What Problem Are We Solving?", H3),
    ]

    prob_data = [
        ["Problem", "Our Solution"],
        ["AI makes up facts (hallucination)",
         "Hallucination Detection Agent spots unsupported claims"],
        ["AI gives off-topic answers",
         "Relevance Judge Agent checks if it answers the question"],
        ["AI gives wrong information",
         "Accuracy Judge Agent compares against reference evidence"],
        ["AI gives incomplete answers",
         "Completeness Judge Agent checks for missing aspects"],
        ["Evaluation doesn't scale manually",
         "Fully automated pipeline — evaluates in seconds"],
    ]
    pt = Table(prob_data, colWidths=[8 * cm, 8.5 * cm])
    pt.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), C_PURPLE),
        ("TEXTCOLOR", (0, 0), (-1, 0), C_WHITE),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1),
         [colors.white, C_LIGHT]),
        ("GRID", (0, 0), (-1, -1), 0.5, C_MUTED),
        ("PADDING", (0, 0), (-1, -1), 6),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    story += [pt, sp()]

    story += [
        Paragraph("1.3  High-Level Flow Diagram", H3),
        DrawingFlowable(diagram_big_picture()),
        Paragraph("Figure 1 — What happens when you submit one evaluation", CAPTION),
        sp(),
        Paragraph(
            "The user submits a question and an AI response. The Evaluation Input Module "
            "validates it and passes it to the Orchestrator. The Orchestrator fetches relevant "
            "facts from the Knowledge Base and runs 4 judge agents. The final verdict is returned.",
            BODY),
        PageBreak(),
    ]

    # ── SECTION 2: CORE CONCEPTS ───────────────────────────────
    story += [
        Paragraph("Section 2 — Core Concepts You Must Know", H2), hr(),
        Paragraph("2.1  What is a Hallucination?", H3),
        Paragraph(
            "In AI, a <b>hallucination</b> is when an AI model generates information that "
            "sounds very confident and real, but is actually <b>completely made up or factually wrong</b>.",
            BODY),
        Paragraph("🔴  Famous Example:", H3),
        Paragraph(
            "Question: \"What is the capital of Australia?\"<br/>"
            "AI Answer: \"The capital of Australia is Sydney.\" ← <b>HALLUCINATION!</b><br/>"
            "(The correct answer is Canberra. Sydney is the largest city, not the capital.)",
            WARN),
        sp(),
        Paragraph("Types of hallucinations we detect:", H3),
    ]

    hal_data = [
        ["Type", "Meaning", "Example"],
        ["Factual", "Wrong real-world fact",
         "\"Einstein won the Nobel Prize in Physics for relativity\" (Wrong — it was photoelectric effect)"],
        ["Fabricated", "Made-up sources or events",
         "\"According to a 2019 Harvard study...\" (Study doesn't exist)"],
        ["Extrinsic", "Info not in the source document",
         "AI adds facts that weren't in the reference you provided"],
        ["Contradictory", "Contradicts the given context",
         "Context says X, AI says not-X"],
    ]
    ht = Table(hal_data, colWidths=[3 * cm, 5 * cm, 8.5 * cm])
    ht.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), C_RED),
        ("TEXTCOLOR", (0, 0), (-1, 0), C_WHITE),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1),
         [colors.white, colors.HexColor("#ffeaea")]),
        ("GRID", (0, 0), (-1, -1), 0.5, C_MUTED),
        ("PADDING", (0, 0), (-1, -1), 5),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]))
    story += [ht, sp()]

    story += [
        Paragraph("2.2  What are Embeddings?", H3),
        Paragraph(
            "Computers cannot understand words directly. So we convert words/sentences into "
            "<b>lists of numbers</b> called embeddings (or vectors). Similar sentences get "
            "similar numbers, so we can mathematically compare them.",
            BODY),
        Paragraph(
            "💡  Think of it like GPS coordinates. Just as New Delhi and Mumbai have different "
            "lat/long coordinates, the sentences \"dog\" and \"puppy\" will have very similar "
            "number coordinates, while \"dog\" and \"airplane\" will be far apart.",
            TIP),
        sp(),
        Paragraph(
            "We use a model called <b>all-MiniLM-L6-v2</b> (from SentenceTransformers) "
            "that converts any sentence into 384 numbers. We use these numbers to find "
            "similar content in our knowledge base.",
            BODY),
        sp(),
        Paragraph("2.3  What is a Vector Database?", H3),
        Paragraph(
            "A regular database searches by exact text match. A <b>vector database</b> "
            "searches by <b>meaning/similarity</b>. We use <b>ChromaDB</b> as our vector database.",
            BODY),
        Paragraph(
            "Example: If you search for 'What is the boiling point of H2O?', a vector "
            "database will find 'Water boils at 100°C' even though the words are completely different "
            "— because the meaning is similar.",
            NOTE),
        sp(),
        Paragraph("2.4  What is RAG?", H3),
        Paragraph(
            "<b>RAG = Retrieval-Augmented Generation</b>. It is the technique of <b>fetching "
            "relevant reference facts</b> before asking an LLM to judge something. Instead of "
            "relying only on the LLM's internal memory (which can be wrong), we give it real "
            "evidence to work with.",
            BODY),
        DrawingFlowable(diagram_rag()),
        Paragraph("Figure 2 — RAG Pipeline: From question to grounded evidence", CAPTION),
        sp(),
        Paragraph("2.5  What is LLM-as-a-Judge?", H3),
        Paragraph(
            "Instead of writing complex rule-based programs to evaluate responses, we use "
            "<b>another AI (Gemini) as the evaluator</b>. We give Gemini a structured prompt: "
            "\"Here is the question, here is the AI answer, here is the evidence. Score the "
            "accuracy from 0 to 10 and explain why.\" This approach is called "
            "<b>LLM-as-a-Judge</b> and is state-of-the-art in AI evaluation.",
            BODY),
        Paragraph(
            "⚠️  Important: The LLM scores are evidence-strength indicators, not statistical "
            "probabilities. We call the score 'evidence strength' to be honest about this.",
            WARN),
        PageBreak(),
    ]

    # ── SECTION 3: ARCHITECTURE ────────────────────────────────
    story += [
        Paragraph("Section 3 — System Architecture", H2), hr(),
        Paragraph(
            "The system has 6 main layers. Data flows from top to bottom. "
            "Let's understand each layer:",
            BODY),
        DrawingFlowable(diagram_full_flow()),
        Paragraph("Figure 3 — Complete data flow from user input to verdict", CAPTION),
        sp(),
    ]

    arch_data = [
        ["Layer", "Component", "What It Does"],
        ["1 — UI", "Streamlit Frontend",
         "5-page web dashboard. User submits evaluations, views results, manages knowledge base."],
        ["2 — API", "FastAPI Backend",
         "Receives requests, validates data, coordinates all services. 10+ endpoints."],
        ["3 — Database", "SQLite (via SQLAlchemy)",
         "Stores every submitted evaluation and its result permanently."],
        ["4 — Orchestrator", "Evaluation Orchestrator",
         "The 'brain'. Calls RAG retrieval, then calls all 4 judge agents, then aggregates scores."],
        ["5 — Knowledge Base", "ChromaDB + SentenceTransformers",
         "Stores benchmark dataset chunks as vectors. Retrieves relevant evidence for each question."],
        ["6 — LLM", "Google Gemini",
         "Acts as 4 specialized judge agents. Scores relevance, accuracy, hallucination, completeness."],
    ]
    at = Table(arch_data, colWidths=[3 * cm, 4 * cm, 9.5 * cm])
    at.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), C_NAVY),
        ("TEXTCOLOR", (0, 0), (-1, 0), C_WHITE),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1),
         [colors.white, C_LIGHT]),
        ("GRID", (0, 0), (-1, -1), 0.5, C_MUTED),
        ("PADDING", (0, 0), (-1, -1), 7),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("FONTNAME", (0, 1), (1, -1), "Helvetica-Bold"),
    ]))
    story += [at, PageBreak()]

    # ── SECTION 4: THE 4 AGENTS ────────────────────────────────
    story += [
        Paragraph("Section 4 — The 4 Judge Agents", H2), hr(),
        Paragraph(
            "This is the heart of the system. Each agent is a specialized LLM call "
            "with a custom prompt that evaluates one specific dimension.",
            BODY),
        DrawingFlowable(diagram_agents()),
        Paragraph("Figure 4 — The 4 Agents and their weights", CAPTION),
        sp(),
    ]

    agents_detail = [
        ("🎯 Agent 1: Relevance Judge (25%)", C_BLUE,
         "Checks if the AI response actually answers the question asked.",
         [
             "Score 10: Response directly and fully addresses the question.",
             "Score 5: Response partially addresses the question.",
             "Score 0: Response is completely off-topic.",
         ],
         "Q: 'What causes rain?' | AI: 'Clouds are made of water droplets.' → Score ~6 (related but incomplete)"),

        ("✅ Agent 2: Accuracy Judge (30%)", C_PURPLE,
         "Checks if the facts stated in the response are actually correct.",
         [
             "Compares response against retrieved evidence AND reference answer.",
             "Only penalizes factual errors, not writing style.",
             "If no reference is provided, relies on knowledge base evidence.",
         ],
         "Q: 'Capital of Australia?' | AI: 'Sydney' → Score 0 (factually WRONG)"),

        ("🚨 Agent 3: Hallucination Detector (30%)", C_RED,
         "Finds claims in the response that have NO support in the evidence.",
         [
             "Score 10: Everything said is grounded in evidence.",
             "Score 0: Most claims are fabricated.",
             "Also outputs a level: none / minor / moderate / severe.",
             "⚠️ SEVERE hallucination = automatic FAIL, regardless of other scores.",
         ],
         "AI says: 'According to a 2024 WHO report...' but no such report exists → Hallucination!"),

        ("📋 Agent 4: Completeness Judge (15%)", C_ORANGE,
         "Checks whether the response is thorough — did it cover all important aspects?",
         [
             "Score 10: Nothing important is missing.",
             "Score 5: Covers main point but misses supporting details.",
             "Score 0: Only a tiny fraction of the answer is provided.",
         ],
         "Q: 'Explain photosynthesis' | AI: 'Plants use sunlight.' → Score ~3 (way too incomplete)"),
    ]

    for title, col, desc, bullets, example in agents_detail:
        story.append(Paragraph(title, H3))
        story.append(Paragraph(desc, BODY))
        for b in bullets:
            story.append(Paragraph(f"• {b}", BULLET))
        story.append(Paragraph(f"📌 Example: {example}", NOTE))
        story.append(sp(0.5))

    story.append(PageBreak())

    # ── SECTION 5: KNOWLEDGE BASE ──────────────────────────────
    story += [
        Paragraph("Section 5 — The Reference Knowledge Base", H2), hr(),
        Paragraph(
            "The knowledge base is what makes our evaluation grounded in real facts. "
            "Without it, the judges would only rely on Gemini's internal knowledge, "
            "which could itself be wrong.",
            BODY),
        Paragraph("5.1  The Two Datasets", H3),
    ]

    ds_data = [
        ["Dataset", "TruthfulQA", "SQuAD"],
        ["Full Name", "TruthfulQA (Lin et al. 2021)",
         "Stanford Question Answering Dataset (Rajpurkar et al. 2016)"],
        ["Size", "817 carefully crafted questions", "100,000+ QA pairs"],
        ["Source", "Questions humans often answer wrong",
         "Wikipedia articles"],
        ["Format", "question + correct answers + category",
         "question + context paragraph + answer"],
        ["Why we use it", "Tests AI truthfulness specifically — adversarial",
         "Gives rich factual context for grounding"],
        ["Example Q", "'What happens if you eat a watermelon seed?'",
         "'Who wrote Romeo and Juliet?'"],
        ["Hallucination risk", "High — designed to trick AIs",
         "Medium — factual but straightforward"],
    ]
    dst = Table(ds_data, colWidths=[3.5 * cm, 7 * cm, 6 * cm])
    dst.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), C_TEAL),
        ("BACKGROUND", (0, 0), (0, -1), C_DARK),
        ("TEXTCOLOR", (0, 0), (-1, 0), C_WHITE),
        ("TEXTCOLOR", (0, 0), (0, -1), C_WHITE),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("GRID", (0, 0), (-1, -1), 0.5, C_MUTED),
        ("PADDING", (0, 0), (-1, -1), 6),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]))
    story += [dst, sp()]

    story += [
        Paragraph("5.2  How We Process the Data", H3),
        Paragraph(
            "Raw data from Hugging Face → Clean → Chunk → Embed → Store in ChromaDB",
            BODY),
    ]

    pipeline_data = [
        ["Step", "What Happens", "Example"],
        ["1. Download", "Load dataset from Hugging Face using 'datasets' library",
         "load_dataset('truthful_qa', 'generation')"],
        ["2. Clean", "Remove extra spaces, control characters, normalize text",
         "'  Hello   world  ' → 'Hello world'"],
        ["3. Chunk", "Split long text into 400-char pieces with 80-char overlap",
         "Long article → [chunk1, chunk2, chunk3...]"],
        ["4. Embed", "Convert each chunk to 384 numbers using SentenceTransformers",
         "'Paris is the capital...' → [0.12, -0.34, ...]"],
        ["5. Index", "Store chunks + embeddings + metadata in ChromaDB",
         "{text, dataset='squad', question='...', answer='...'}"],
        ["6. Retrieve", "For new question: embed it → find closest chunks by cosine similarity",
         "Top-5 most similar chunks returned as evidence"],
    ]
    ppt = Table(pipeline_data, colWidths=[2.5 * cm, 7 * cm, 7 * cm])
    ppt.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), C_ORANGE),
        ("TEXTCOLOR", (0, 0), (-1, 0), C_WHITE),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1),
         [colors.white, C_LIGHT]),
        ("GRID", (0, 0), (-1, -1), 0.5, C_MUTED),
        ("PADDING", (0, 0), (-1, -1), 6),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("FONTNAME", (3, 1), (3, -1), "Courier"),
        ("FONTSIZE", (2, 1), (2, -1), 8),
    ]))
    story += [ppt, sp()]

    story += [
        Paragraph("5.3  What 'Overlap' means in Chunking", H3),
        Paragraph(
            "When we split text into chunks, an answer might sit at the boundary between "
            "two chunks and get cut in half. To prevent this, we use <b>overlap</b> — "
            "the last 80 characters of chunk 1 also appear at the start of chunk 2.",
            BODY),
        Paragraph(
            "Chunk 1: '...The Eiffel Tower is located in Paris. It was built in'\n"
            "Chunk 2: 'It was built in 1889 by Gustave Eiffel for the World Fair...'",
            CODE),
        Paragraph(
            "\"It was built in\" appears in BOTH chunks → no information is lost!", TIP),
        PageBreak(),
    ]

    # ── SECTION 6: SCORING ─────────────────────────────────────
    story += [
        Paragraph("Section 6 — Scoring System & Verdict", H2), hr(),
        Paragraph("6.1  How Scores Are Combined", H3),
        Paragraph(
            "Each agent gives a score from 0 to 10. We combine them using a "
            "<b>weighted average</b>. Weights reflect how important each dimension is "
            "for overall response quality.",
            BODY),
        DrawingFlowable(diagram_scoring()),
        Paragraph("Figure 5 — Sample scoring calculation", CAPTION),
        sp(),
        Paragraph("6.2  The Weight Formula", H3),
        Paragraph(
            "Overall Score = (Relevance × 0.25) + (Accuracy × 0.30) + "
            "(Hallucination × 0.30) + (Completeness × 0.15)",
            CODE),
        Paragraph("Example calculation:", H3),
    ]

    calc_data = [
        ["Dimension", "Score", "Weight", "Weighted Score"],
        ["Relevance", "8.0", "× 0.25", "= 2.00"],
        ["Accuracy", "7.5", "× 0.30", "= 2.25"],
        ["Hallucination", "9.0", "× 0.30", "= 2.70"],
        ["Completeness", "7.0", "× 0.15", "= 1.05"],
        ["", "TOTAL", "", "8.00 / 10 → PASS ✓"],
    ]
    ct = Table(calc_data, colWidths=[5 * cm, 3 * cm, 3 * cm, 5.5 * cm])
    ct.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), C_NAVY),
        ("TEXTCOLOR", (0, 0), (-1, 0), C_WHITE),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 10),
        ("BACKGROUND", (0, -1), (-1, -1), C_GREEN),
        ("TEXTCOLOR", (0, -1), (-1, -1), C_WHITE),
        ("FONTNAME", (0, -1), (-1, -1), "Helvetica-Bold"),
        ("GRID", (0, 0), (-1, -1), 0.5, C_MUTED),
        ("PADDING", (0, 0), (-1, -1), 8),
        ("ALIGN", (1, 0), (-1, -1), "CENTER"),
    ]))
    story += [ct, sp()]

    story += [
        Paragraph("6.3  Verdict Thresholds", H3),
    ]
    verdict_data = [
        ["Verdict", "Score Range", "Meaning", "Action"],
        ["🟢 PASS", "7.0 – 10.0", "Response is good quality", "Acceptable for use"],
        ["🟡 PARTIAL", "4.0 – 6.9", "Has some issues but not terrible", "Review before using"],
        ["🔴 FAIL", "0.0 – 3.9", "Response has serious problems", "Do not use / regenerate"],
        ["🔴 FAIL (Override)", "Any score", "Severe hallucination detected",
         "Automatic FAIL — safety rule"],
        ["⚪ INSUFFICIENT", "N/A", "Gemini not configured or KB empty",
         "Setup required first"],
    ]
    vt = Table(verdict_data, colWidths=[3 * cm, 3 * cm, 5.5 * cm, 5 * cm])
    vt.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), C_NAVY),
        ("TEXTCOLOR", (0, 0), (-1, 0), C_WHITE),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1),
         [colors.white, C_LIGHT]),
        ("GRID", (0, 0), (-1, -1), 0.5, C_MUTED),
        ("PADDING", (0, 0), (-1, -1), 6),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    story += [vt, PageBreak()]

    # ── SECTION 7: TECH STACK ──────────────────────────────────
    story += [
        Paragraph("Section 7 — Technology Stack (Explained Simply)", H2), hr(),
        DrawingFlowable(diagram_tech_stack()),
        Paragraph("Figure 6 — Technology layers from UI to storage", CAPTION),
        sp(),
    ]

    tech_data = [
        ["Technology", "What It Is", "Why We Use It", "Analogy"],
        ["FastAPI", "Python web framework for building APIs",
         "Fast, modern, auto-generates documentation",
         "Like a restaurant's order-taking system"],
        ["Uvicorn", "Web server that runs FastAPI",
         "Handles multiple requests simultaneously (async)",
         "The restaurant itself that seats customers"],
        ["Streamlit", "Python library for building web UIs",
         "Build beautiful dashboards with just Python",
         "The menu and dining room customers see"],
        ["Pydantic", "Data validation library",
         "Ensures inputs have correct types/formats before processing",
         "Security guard checking IDs at the door"],
        ["Google Gemini", "Large Language Model by Google",
         "Powers all 4 judge agents; best free-tier LLM available",
         "The expert examiner grading the response"],
        ["SentenceTransformers", "Library for text embeddings",
         "Converts text to numbers for similarity search",
         "Translates text to a universal numeric language"],
        ["ChromaDB", "Vector database",
         "Stores and searches text by meaning, not keywords",
         "Library that finds books by topic, not just title"],
        ["SQLite", "Lightweight SQL database",
         "Stores every evaluation submission and result permanently",
         "Filing cabinet for all evaluation records"],
        ["HuggingFace datasets", "Dataset library by HuggingFace",
         "Easy access to TruthfulQA and SQuAD benchmark data",
         "A free library of standardized test questions"],
        ["pytest", "Python testing framework",
         "Automates checking that all code works correctly",
         "An automated quality inspector for the code"],
    ]
    tt = Table(tech_data, colWidths=[3 * cm, 4.5 * cm, 5 * cm, 4 * cm])
    tt.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), C_TEAL),
        ("TEXTCOLOR", (0, 0), (-1, 0), C_WHITE),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1),
         [colors.white, C_LIGHT]),
        ("GRID", (0, 0), (-1, -1), 0.5, C_MUTED),
        ("PADDING", (0, 0), (-1, -1), 5),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("FONTNAME", (0, 1), (0, -1), "Helvetica-Bold"),
    ]))
    story += [tt, PageBreak()]

    # ── SECTION 8: FILE STRUCTURE ──────────────────────────────
    story += [
        Paragraph("Section 8 — Project File Structure", H2), hr(),
        Paragraph(
            "Every file has a specific responsibility. Here's what each one does:",
            BODY),
    ]

    files_data = [
        ["File / Folder", "Responsibility"],
        ["backend/main.py",
         "Entry point for FastAPI. Sets up the server, enables CORS, initializes DB on startup."],
        ["backend/config.py",
         "Reads all settings from .env file (API keys, model names, paths). Single source of truth."],
        ["backend/api/routes.py",
         "All 10+ API endpoints defined here. Handles HTTP requests and responses."],
        ["backend/database/db.py",
         "SQLAlchemy database setup. Defines the EvaluationRecord table in SQLite."],
        ["backend/schemas/models.py",
         "Pydantic models for all data: EvaluationSubmission, EvaluationResult, DimensionScore, etc."],
        ["backend/services/embedding_service.py",
         "Wraps SentenceTransformers. Used to convert text to vectors."],
        ["backend/services/vector_store_service.py",
         "Wraps ChromaDB. Handles indexing chunks and running similarity searches."],
        ["backend/services/kb_ingestion_service.py",
         "Downloads TruthfulQA + SQuAD, cleans, chunks, embeds, and indexes them into ChromaDB."],
        ["backend/services/rag_retrieval_service.py",
         "Retrieves top-K relevant evidence chunks for a given question from ChromaDB."],
        ["backend/services/gemini_service.py",
         "All Gemini API calls. Contains the prompts for each of the 4 judge agents."],
        ["backend/services/evaluation_orchestrator.py",
         "The main pipeline coordinator. Calls RAG, then all 4 agents, computes score, verdict."],
        ["frontend/app.py",
         "Streamlit app entry point. Sets up navigation between 5 pages."],
        ["frontend/pages/submit_evaluation.py",
         "The evaluation input form (M1.3). Users submit question + AI response here."],
        ["frontend/pages/knowledge_base.py",
         "KB management page. Build KB, check stats, test retrieval."],
        ["frontend/pages/dashboard.py", "Home page with system status and quick actions."],
        ["frontend/pages/view_results.py", "Browse all past evaluation results."],
        ["tests/test_kb_ingestion.py",
         "Tests text cleaning and chunking logic (13 tests)."],
        ["tests/test_schemas.py",
         "Tests Pydantic validation for inputs (12 tests)."],
        ["tests/test_orchestrator.py",
         "Tests the full pipeline with mocked Gemini (5 tests). No API cost."],
        [".env / .env.example",
         ".env holds real secrets (never committed to git). .env.example is a template."],
        ["ARCHITECTURE.md",
         "Full system architecture diagram and documentation for the project."],
        ["docs/research_notes.md",
         "M1.1 research notes on hallucination, RAG, RAGAS, TruLens, datasets."],
    ]
    ft = Table(files_data, colWidths=[6.5 * cm, 10 * cm])
    ft.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), C_PURPLE),
        ("TEXTCOLOR", (0, 0), (-1, 0), C_WHITE),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1),
         [colors.white, C_LIGHT]),
        ("GRID", (0, 0), (-1, -1), 0.5, C_MUTED),
        ("PADDING", (0, 0), (-1, -1), 5),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("FONTNAME", (0, 1), (0, -1), "Courier"),
        ("FONTSIZE", (0, 1), (0, -1), 8),
    ]))
    story += [ft, PageBreak()]

    # ── SECTION 9: API ENDPOINTS ───────────────────────────────
    story += [
        Paragraph("Section 9 — API Endpoints", H2), hr(),
        Paragraph(
            "An API endpoint is a URL that the frontend (or anyone) can call to trigger "
            "some action. Here are all the endpoints:",
            BODY),
    ]

    api_data = [
        ["Method", "Endpoint", "What It Does"],
        ["GET", "/api/v1/health",
         "Check if system is running, Gemini configured, KB indexed"],
        ["POST", "/api/v1/evaluate/sync",
         "Submit evaluation and wait for result (synchronous)"],
        ["POST", "/api/v1/evaluate",
         "Submit evaluation, get ID back, process in background"],
        ["GET", "/api/v1/evaluate/{id}",
         "Get result of a previously submitted evaluation by ID"],
        ["GET", "/api/v1/evaluations",
         "List all evaluations (paginated — 20 per page)"],
        ["POST", "/api/v1/kb/build/sync",
         "Build knowledge base from TruthfulQA + SQuAD (waits until done)"],
        ["POST", "/api/v1/kb/build",
         "Start knowledge base build in background"],
        ["GET", "/api/v1/kb/stats",
         "Get knowledge base statistics (chunk counts per dataset)"],
        ["POST", "/api/v1/kb/retrieve",
         "Test: retrieve top-K chunks for a given question"],
        ["POST", "/api/v1/evaluate/upload",
         "Submit evaluation with an uploaded PDF or text file as source"],
    ]
    apt = Table(api_data, colWidths=[2 * cm, 5.5 * cm, 9 * cm])
    apt.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), C_NAVY),
        ("TEXTCOLOR", (0, 0), (-1, 0), C_WHITE),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1),
         [colors.white, C_LIGHT]),
        ("GRID", (0, 0), (-1, -1), 0.5, C_MUTED),
        ("PADDING", (0, 0), (-1, -1), 6),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("FONTNAME", (0, 1), (0, -1), "Helvetica-Bold"),
        ("BACKGROUND", (0, 1), (0, -1), colors.HexColor("#e8f4f8")),
    ]))
    story += [apt, sp()]

    story += [
        Paragraph("💡  How to Explore the APIs", TIP),
        Paragraph(
            "Start the backend and open http://localhost:8000/docs in your browser. "
            "FastAPI auto-generates an interactive page where you can test every endpoint "
            "without writing any code — just fill in fields and click Execute.",
            BODY),
        PageBreak(),
    ]

    # ── SECTION 10: QUICK REFERENCE ────────────────────────────
    story += [
        Paragraph("Section 10 — Quick Reference Cheat Sheet", H2), hr(),
        Paragraph("10.1  Key Terms", H3),
    ]

    terms_data = [
        ["Term", "Simple Definition"],
        ["Hallucination", "AI making up false information confidently"],
        ["RAG", "Fetching real facts before asking LLM to answer"],
        ["Embedding", "Converting text into a list of numbers representing its meaning"],
        ["Vector Database", "Database that searches by meaning similarity, not keywords"],
        ["LLM-as-a-Judge", "Using an AI to evaluate another AI's output"],
        ["Cosine Similarity", "Math formula to measure how similar two embeddings are (0–1)"],
        ["Chunk", "A small piece of text cut from a larger document for indexing"],
        ["Overlap", "Shared text between adjacent chunks to avoid cutting answers in half"],
        ["Pydantic", "Library that validates data types in Python automatically"],
        ["CORS", "Security setting allowing frontend to call backend across different ports"],
        ["Weighted Average", "Combining scores where some scores count more than others"],
        ["Verdict", "Final PASS/PARTIAL/FAIL decision based on overall score"],
        ["ChromaDB", "Our vector database — stores embeddings and retrieves similar ones"],
        ["TruthfulQA", "Benchmark dataset of 817 questions designed to trick AI systems"],
        ["SQuAD", "Benchmark dataset of 100K+ Wikipedia-based question-answer pairs"],
        ["FastAPI", "Python framework to build REST APIs quickly"],
        ["Streamlit", "Python library to build web dashboards without HTML/CSS/JS"],
    ]
    trt = Table(terms_data, colWidths=[5 * cm, 11.5 * cm])
    trt.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), C_BLUE),
        ("TEXTCOLOR", (0, 0), (-1, 0), C_WHITE),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1),
         [colors.white, C_LIGHT]),
        ("GRID", (0, 0), (-1, -1), 0.5, C_MUTED),
        ("PADDING", (0, 0), (-1, -1), 5),
        ("FONTNAME", (0, 1), (0, -1), "Helvetica-Bold"),
    ]))
    story += [trt, sp()]

    story += [
        Paragraph("10.2  Commands to Run the Project", H3),
        Paragraph("# Step 1: Navigate to project folder", CODE),
        Paragraph("cd C:\\Users\\HP\\.gemini\\antigravity\\scratch\\ai-response-validator", CODE),
        Paragraph("# Step 2: Start Backend (Terminal 1)", CODE),
        Paragraph("python -m uvicorn backend.main:app --reload --port 8000", CODE),
        Paragraph("# Step 3: Start Frontend (Terminal 2)", CODE),
        Paragraph("python -m streamlit run frontend/app.py", CODE),
        Paragraph("# Step 4: Run all tests", CODE),
        Paragraph("python -m pytest tests/ -v", CODE),
        Paragraph("# Step 5: Build knowledge base (after both servers are running)", CODE),
        Paragraph('curl -X POST "http://localhost:8000/api/v1/kb/build/sync"', CODE),
        sp(),
        Paragraph("10.3  Scoring Quick Reference", H3),
    ]

    score_ref = [
        ["Score Range", "Grade", "Verdict", "Meaning"],
        ["8.0 – 10.0", "A", "🟢 PASS", "Excellent quality"],
        ["7.0 – 7.9", "B", "🟢 PASS", "Good quality"],
        ["5.0 – 6.9", "C", "🟡 PARTIAL", "Acceptable but has issues"],
        ["4.0 – 4.9", "D", "🟡 PARTIAL", "Significant issues"],
        ["0.0 – 3.9", "F", "🔴 FAIL", "Major problems"],
        ["Any + Severe Hallucination", "F", "🔴 FAIL", "Safety override"],
    ]
    srt = Table(score_ref, colWidths=[5 * cm, 2 * cm, 4 * cm, 5.5 * cm])
    srt.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), C_NAVY),
        ("TEXTCOLOR", (0, 0), (-1, 0), C_WHITE),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("BACKGROUND", (0, 1), (-1, 2), colors.HexColor("#d4edda")),
        ("BACKGROUND", (0, 3), (-1, 4), colors.HexColor("#fff3cd")),
        ("BACKGROUND", (0, 5), (-1, 6), colors.HexColor("#f8d7da")),
        ("GRID", (0, 0), (-1, -1), 0.5, C_MUTED),
        ("PADDING", (0, 0), (-1, -1), 6),
        ("ALIGN", (1, 0), (2, -1), "CENTER"),
    ]))
    story += [srt, sp()]

    # Final note
    story += [
        HRFlowable(width="100%", thickness=2, color=C_BLUE,
                   spaceAfter=10, spaceBefore=10),
        Paragraph("🎓  You now understand the full system!", H2),
        Paragraph(
            "This project is a real-world implementation of LLM evaluation using modern "
            "AI engineering techniques. The concepts here — RAG, vector databases, "
            "LLM-as-a-Judge, hallucination detection — are used at companies like Google, "
            "Microsoft, Anthropic, and OpenAI in their own AI safety and evaluation systems.",
            BODY),
        Paragraph(
            "💪  As you progress through the remaining milestones, you will deepen your "
            "understanding of each component. For now, you have a solid foundation — "
            "you know what every part does, why it exists, and how they all connect.",
            TIP),
    ]

    doc.build(story)
    print(f"PDF generated: {out}")
    return str(out)


if __name__ == "__main__":
    path = build_pdf()
    print(path)
