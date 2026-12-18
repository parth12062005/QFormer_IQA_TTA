#!/usr/bin/env python3
"""
compile_coursework_textbook_pdf.py
Compiles the 10-Module Zero-to-Mastery Coursework & Lab Textbook (co-authored by Agent 1, Agent 2, Agent 3)
plus all 5 high-resolution figures into a publication-grade, typeset PDF textbook:
  - /home/ovais/QFormer_IQA_TTA/Gating_Masterclass_Coursework_3Agent_Textbook.pdf
  - /home/ovais/.gemini/antigravity-cli/brain/3dea6cca-cb22-492a-9f6c-5511b59e5b43/Gating_Masterclass_Coursework_3Agent_Textbook.pdf
Also embeds all 5 figures into the Markdown textbook artifact.
Runs 100% inside the standard sandbox using /usr/bin/python3 + ReportLab.
"""
import os
import re
import html
import shutil
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, KeepTogether, PageBreak, HRFlowable
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT, TA_RIGHT
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

BASE_DIR = "/home/ovais/QFormer_IQA_TTA/scratch/strong_gate_bs16_results"
BRAIN_DIR = "/home/ovais/.gemini/antigravity-cli/brain/3dea6cca-cb22-492a-9f6c-5511b59e5b43"
WS_MD = "/home/ovais/QFormer_IQA_TTA/scratch/Gating_Masterclass_Coursework_3Agent_Textbook.md"
BRAIN_MD = os.path.join(BRAIN_DIR, "Gating_Masterclass_Coursework_3Agent_Textbook.md")
WS_PDF = "/home/ovais/QFormer_IQA_TTA/Gating_Masterclass_Coursework_3Agent_Textbook.pdf"
BRAIN_PDF = os.path.join(BRAIN_DIR, "Gating_Masterclass_Coursework_3Agent_Textbook.pdf")

# Register DejaVu TTF fonts so all Unicode math symbols (Δ, τ, σ, κ, ρ, α, β, ε, ∈, ≤, ≥, →, ≈, ⊥) render crisply!
pdfmetrics.registerFont(TTFont("DejaVuSans", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"))
pdfmetrics.registerFont(TTFont("DejaVuSans-Bold", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"))
pdfmetrics.registerFont(TTFont("DejaVuSans-Oblique", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Oblique.ttf"))
pdfmetrics.registerFont(TTFont("DejaVuSans-BoldOblique", "/usr/share/fonts/truetype/dejavu/DejaVuSans-BoldOblique.ttf"))
pdfmetrics.registerFont(TTFont("DejaVuMono", "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"))
pdfmetrics.registerFont(TTFont("DejaVuMono-Bold", "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"))
pdfmetrics.registerFontFamily(
    "DejaVuSans",
    normal="DejaVuSans",
    bold="DejaVuSans-Bold",
    italic="DejaVuSans-Oblique",
    boldItalic="DejaVuSans-BoldOblique",
)

class TextbookCanvas(canvas.Canvas):
    def __init__(self, *args, **kwargs):
        super(TextbookCanvas, self).__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_page_decorations(num_pages)
            super(TextbookCanvas, self).showPage()
        super(TextbookCanvas, self).save()

    def draw_page_decorations(self, page_count):
        self.saveState()
        if self._pageNumber == 1:
            # Top dark navy accent bar on cover page
            self.setFillColor(colors.HexColor("#162A4E"))
            self.rect(0, A4[1] - 28, A4[0], 28, fill=1, stroke=0)
            self.setFillColor(colors.HexColor("#1E6B45"))
            self.rect(0, 0, A4[0], 18, fill=1, stroke=0)
        else:
            self.setFont("DejaVuSans-Bold", 7.5)
            self.setFillColor(colors.HexColor("#162A4E"))
            self.drawString(42, A4[1] - 32, "ZERO-TO-MASTERY COURSEWORK TEXTBOOK: C3-SG GATING (BS=16)")
            self.setFont("DejaVuSans", 7.5)
            self.setFillColor(colors.HexColor("#556070"))
            self.drawRightString(A4[0] - 42, A4[1] - 32, "3-Agent Gate Council (Agent 1 • Agent 2 • Agent 3)")
            self.setStrokeColor(colors.HexColor("#CBD5E1"))
            self.setLineWidth(0.75)
            self.line(42, A4[1] - 38, A4[0] - 42, A4[1] - 38)

            # Footer
            self.setStrokeColor(colors.HexColor("#CBD5E1"))
            self.line(42, 40, A4[0] - 42, 40)
            self.setFont("DejaVuSans", 8)
            self.setFillColor(colors.HexColor("#556070"))
            self.drawString(42, 27, "QFormer_IQA_TTA • Audited Disjoint Splits (A n B = empty) • Zero Oracle Leakage (AST Verified)")
            self.setFont("DejaVuSans-Bold", 8)
            self.setFillColor(colors.HexColor("#162A4E"))
            self.drawRightString(A4[0] - 42, 27, f"Page {self._pageNumber} of {page_count}")
        self.restoreState()


LATEX_MAP = [
    (r"\triangleq", " = "),
    (r"\equiv", " == "),
    (r"\approx", " ≈ "),
    (r"\neq", " != "),
    (r"\le", " ≤ "),
    (r"\leq", " ≤ "),
    (r"\ge", " ≥ "),
    (r"\geq", " ≥ "),
    (r"\times", " × "),
    (r"\cdot", " · "),
    (r"\pm", " ± "),
    (r"\to", " → "),
    (r"\rightarrow", " → "),
    (r"\implies", " => "),
    (r"\iff", " <=> "),
    (r"\in", " ∈ "),
    (r"\notin", " ∉ "),
    (r"\subset", " ⊂ "),
    (r"\cup", " U "),
    (r"\cap", " ∩ "),
    (r"\emptyset", "∅"),
    (r"\infty", "∞"),
    (r"\forall", "∀"),
    (r"\perp", "⊥"),
    (r"\Delta", "Δ"),
    (r"\delta", "δ"),
    (r"\tau", "τ"),
    (r"\sigma", "σ"),
    (r"\mu", "μ"),
    (r"\kappa", "κ"),
    (r"\rho", "ρ"),
    (r"\alpha", "α"),
    (r"\beta", "β"),
    (r"\gamma", "γ"),
    (r"\lambda", "λ"),
    (r"\eta", "η"),
    (r"\varepsilon", "ε"),
    (r"\epsilon", "ε"),
    (r"\sum", "Σ"),
    (r"\prod", "Π"),
    (r"\sqrt", "sqrt"),
    (r"\mathbb{I}", "I"),
    (r"\mathbb{R}", "R"),
    (r"\mathbb{E}", "E"),
    (r"\mathbb{P}", "P"),
    (r"\mathcal{L}", "L"),
    (r"\mathcal{H}", "H"),
    (r"\mathcal{A}", "A"),
    (r"\mathcal{D}", "D"),
    (r"\mathcal{T}", "T"),
    (r"\mathbf{Q}", "Q"),
    (r"\mathbf{q}", "q"),
    (r"\mathbf{z}", "z"),
    (r"\mathbf{g}", "g"),
    (r"\mathbf{w}", "w"),
    (r"\mathbf{h}", "h"),
    (r"\Biggl[", "["),
    (r"\Biggr]", "]"),
    (r"\Bigl(", "("),
    (r"\Bigr)", ")"),
    (r"\bigl(", "("),
    (r"\bigr)", ")"),
    (r"\bigl[", "["),
    (r"\bigr]", "]"),
    (r"\left(", "("),
    (r"\right)", ")"),
    (r"\left[", "["),
    (r"\right]", "]"),
    (r"\left|", "|"),
    (r"\right|", "|"),
    (r"\!", ""),
    (r"\,", " "),
    (r"\;", " "),
    (r"\quad", "  "),
    (r"\qquad", "    "),
]

def clean_latex_str(s):
    # Replace \text{...}, \mathrm{...}, \mathbf{...}, \hat{...}, \bar{...}, \tilde{...}
    s = re.sub(r"\\(?:text|mathrm|operatorname|mathbf)\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"\\hat\{([^{}]*)\}", r"\1_hat", s)
    s = re.sub(r"\\bar\{([^{}]*)\}", r"\1_bar", s)
    s = re.sub(r"\\tilde\{([^{}]*)\}", r"\1_tilde", s)
    s = re.sub(r"\\frac\{([^{}]*)\}\{([^{}]*)\}", r"(\1)/(\2)", s)
    for k, v in LATEX_MAP:
        s = s.replace(k, v)
    s = s.replace("{", "").replace("}", "")
    s = s.replace("\\", "")
    return s

def format_inline_md(text):
    # First handle inline math $...$
    def repl_math(m):
        inner = clean_latex_str(m.group(1))
        return f"<i>{html.escape(inner)}</i>"

    # Protect code spans `...`
    code_spans = []
    def save_code(m):
        idx = len(code_spans)
        code_spans.append(f'<font name="DejaVuMono" size="8.5" color="#0F3D6E">{html.escape(m.group(1))}</font>')
        return f"@@CODE{idx}@@"

    text = re.sub(r"`([^`]+)`", save_code, text)
    text = re.sub(r"\$([^\$]+)\$", repl_math, text)

    # Escape remaining HTML except our tags
    # Convert markdown links [label](url) -> label
    text = re.sub(r"\[([^\]]+)\]\([^\)]+\)", r"\1", text)

    # Temporarily protect <i>...</i> from math
    math_spans = []
    def save_math(m):
        idx = len(math_spans)
        math_spans.append(f'<font name="DejaVuSans-Oblique" color="#1B365D">{m.group(1)}</font>')
        return f"@@MATH{idx}@@"
    text = re.sub(r"<i>(.*?)</i>", save_math, text)

    text = html.escape(text)
    # Bold **...**
    text = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", text)
    # Italic *...*
    text = re.sub(r"\*([^*]+)\*", r"<i>\1</i>", text)

    for idx, val in enumerate(math_spans):
        text = text.replace(f"@@MATH{idx}@@", val)
    for idx, val in enumerate(code_spans):
        text = text.replace(f"@@CODE{idx}@@", val)

    return text


def embed_figures_into_markdown():
    with open(WS_MD, "r") as f:
        md = f.read()

    fig_Insertions = [
        (
            "## MODULE 2: The Crime Scene",
            f"![Coursework Figure 2: Lab Micro-Experiment 4 (Batch-Size Slicing) & Lab Micro-Experiment 2 (Step Trajectories)]({BRAIN_DIR}/coursework_fig2_slicing_and_trajectories.png)\n\n## MODULE 2: The Crime Scene",
        ),
        (
            "## MODULE 4: How to Tell In-Distribution",
            f"![Coursework Figure 1: Unlabeled OOD Detection — 1D Energy Overlap vs. 2D Hyperbolic Gate D_S(x)]({BRAIN_DIR}/coursework_fig1_2d_hyperbolic_gate.png)\n\n## MODULE 4: How to Tell In-Distribution",
        ),
        (
            "## MODULE 6: Why Standard Convex Blending",
            f"![Coursework Figure 3: Lab Micro-Experiment 3 (Teacher Scale Compression) & Whitened Gram-Schmidt / Gauss-Markov Gain]({BRAIN_DIR}/coursework_fig3_affine_cliff_and_gram_schmidt.png)\n\n## MODULE 6: Why Standard Convex Blending",
        ),
        (
            "## MODULE 9:",
            f"![Coursework Figure 4: 10-Rung Component Peel-Away Ablation Ladder & Held-Out Split B-600 / B-200 Results]({BRAIN_DIR}/coursework_fig4_ablation_ladder_and_b600.png)\n\n![Coursework Figure 5: Held-Out AGIQA-20K Intra-Generator SRCC & Full HPDv2 Pairwise Safety]({BRAIN_DIR}/coursework_fig5_intragen_and_hpdv2.png)\n\n## MODULE 9:",
        ),
    ]
    for target, repl in fig_Insertions:
        if os.path.basename(repl.split(")")[0]) not in md and target in md:
            md = md.replace(target, repl, 1)

    with open(WS_MD, "w") as f:
        f.write(md)
    shutil.copyfile(WS_MD, BRAIN_MD)
    print("Embedded all 5 high-resolution figures into Markdown textbook!")
    return md


def build_pdf_from_markdown(md_text):
    doc = SimpleDocTemplate(
        WS_PDF,
        pagesize=A4,
        leftMargin=40,
        rightMargin=40,
        topMargin=50,
        bottomMargin=50,
        title="Zero-to-Mastery Coursework & Lab Textbook: Test-Time Adaptation Gating (C3-SG, BS=16)",
        author="3-Agent Gate Council (Agent 1, Agent 2, Agent 3)",
    )

    st_part = ParagraphStyle(
        "PartHeader",
        fontName="DejaVuSans-Bold",
        fontSize=15,
        leading=20,
        textColor=colors.white,
        backColor=colors.HexColor("#162A4E"),
        borderPadding=(8, 10, 8, 10),
        spaceBefore=14,
        spaceAfter=10,
    )
    st_mod = ParagraphStyle(
        "ModuleHeader",
        fontName="DejaVuSans-Bold",
        fontSize=13,
        leading=17,
        textColor=colors.HexColor("#162A4E"),
        backColor=colors.HexColor("#EBF2FA"),
        borderPadding=(6, 8, 6, 8),
        spaceBefore=12,
        spaceAfter=8,
    )
    st_h3 = ParagraphStyle(
        "H3Header",
        fontName="DejaVuSans-Bold",
        fontSize=10.5,
        leading=14,
        textColor=colors.HexColor("#1B4332"),
        spaceBefore=9,
        spaceAfter=4,
    )
    st_h4 = ParagraphStyle(
        "H4Header",
        fontName="DejaVuSans-BoldOblique",
        fontSize=9.8,
        leading=13,
        textColor=colors.HexColor("#2B4C7E"),
        spaceBefore=6,
        spaceAfter=3,
    )
    st_body = ParagraphStyle(
        "Body",
        fontName="DejaVuSans",
        fontSize=9.0,
        leading=13.2,
        textColor=colors.HexColor("#1E293B"),
        alignment=TA_JUSTIFY,
        spaceAfter=5,
    )
    st_bullet = ParagraphStyle(
        "Bullet",
        fontName="DejaVuSans",
        fontSize=8.8,
        leading=12.8,
        leftIndent=14,
        firstLineIndent=-8,
        textColor=colors.HexColor("#1E293B"),
        spaceAfter=3.5,
    )
    st_eq = ParagraphStyle(
        "EquationBox",
        fontName="DejaVuMono-Bold",
        fontSize=8.5,
        leading=12.5,
        textColor=colors.HexColor("#0F294A"),
        backColor=colors.HexColor("#F1F5F9"),
        borderPadding=(5, 8, 5, 8),
        alignment=TA_CENTER,
        spaceBefore=5,
        spaceAfter=6,
    )
    st_code = ParagraphStyle(
        "CodeBlock",
        fontName="DejaVuMono",
        fontSize=7.4,
        leading=10.0,
        textColor=colors.HexColor("#0F172A"),
        backColor=colors.HexColor("#F8FAFC"),
        borderPadding=(5, 6, 5, 6),
        spaceBefore=4,
        spaceAfter=6,
    )
    st_quote = ParagraphStyle(
        "QuoteBox",
        fontName="DejaVuSans",
        fontSize=8.6,
        leading=12.5,
        textColor=colors.HexColor("#1E293B"),
        backColor=colors.HexColor("#F0FDF4"),
        borderPadding=(6, 8, 6, 8),
        leftIndent=6,
        rightIndent=6,
        spaceBefore=5,
        spaceAfter=6,
    )
    st_th = ParagraphStyle(
        "TableHead",
        fontName="DejaVuSans-Bold",
        fontSize=7.4,
        leading=9.5,
        textColor=colors.white,
        alignment=TA_CENTER,
    )
    st_td = ParagraphStyle(
        "TableCell",
        fontName="DejaVuSans",
        fontSize=7.2,
        leading=9.2,
        textColor=colors.HexColor("#1E293B"),
        alignment=TA_LEFT,
    )

    story = []

    # ==================== COVER PAGE ====================
    story.append(Spacer(1, 2))
    cover_title = ParagraphStyle(
        "CoverTitle",
        fontName="DejaVuSans-Bold",
        fontSize=19.5,
        leading=24.5,
        textColor=colors.HexColor("#162A4E"),
        alignment=TA_LEFT,
        spaceAfter=6,
    )
    cover_sub = ParagraphStyle(
        "CoverSub",
        fontName="DejaVuSans",
        fontSize=10.5,
        leading=14.5,
        textColor=colors.HexColor("#334155"),
        alignment=TA_LEFT,
        spaceAfter=8,
    )
    story.append(Paragraph("ZERO-TO-MASTERY GRADUATE COURSEWORK & LAB TEXTBOOK", ParagraphStyle("Kicker", fontName="DejaVuSans-Bold", fontSize=10, leading=13, textColor=colors.HexColor("#1E6B45"), spaceAfter=6)))
    story.append(Paragraph("How Test-Time Adaptation Gating Actually Works:<br/>From First Principles & Forensic Audits to the Co-Signed Zero-Oracle <font color='#1E6B45'>C3-SG</font> Architecture (<font name='DejaVuMono-Bold' size='16'>batch_size = 16</font>)", cover_title))
    story.append(Paragraph("A Complete 10-Module Self-Contained Textbook with Live Side-by-Side 3-Agent Classroom Discussions, 4 Empirical Lab Micro-Experiments, a 10-Rung Component Peel-Away Ablation Ladder, and Pocket-Calculator Worked Traces", cover_sub))
    story.append(HRFlowable(width="100%", thickness=2, color=colors.HexColor("#162A4E"), spaceBefore=4, spaceAfter=12))

    # Co-Authors Card on Cover Page
    authors_data = [
        [Paragraph("<b>Council Co-Author</b>", st_th), Paragraph("<b>Conversation ID</b>", st_th), Paragraph("<b>Coursework Modules Authored & Signed Scope</b>", st_th)],
        [Paragraph("<b>Professor / Agent 1</b><br/><i>Code, Oracle-Leakage & Batch-16 Auditor</i>", st_td), Paragraph("<font name='DejaVuMono' size='7'>77d2e3b2-e881-4be0-9c07-1172b3b265db</font>", st_td), Paragraph("<b>Part I (Modules 1, 2 & 3)</b>: NR-IQA & Q-Former fundamentals, forensic audit of legacy <i>ds_name</i> oracles & B=64 fake skipping, Lab Exp 4 (BS=16 physical active slicing), and DiffTraj + Step-0 bias-cancelled live cosine.", st_td)],
        [Paragraph("<b>Professor / Agent 2</b><br/><i>Domain-Agnostic Dual-Trust & Router Theorist</i>", st_td), Paragraph("<font name='DejaVuMono' size='7'>e977bf31-b6f5-41bd-84e9-7a4fbf66c19a</font>", st_td), Paragraph("<b>Part II (Modules 4, 5 & 6)</b>: Unlabeled OOD detection, Lab Exp 1 & 2 (why 1D tau*=0.1025 chokes 8.1% Q-Eval vs 2D Hyperbolic Gate D_S(x)), teacher autopsy (y_bert_w poisoning), and Whitened Gram-Schmidt orthogonal innovation.", st_td)],
        [Paragraph("<b>Professor / Agent 3</b><br/><i>Scale-Alignment, Gauss-Markov & Skeptic Verifier</i>", st_td), Paragraph("<font name='DejaVuMono' size='7'>c1912361-2690-4bc6-afa6-72ec025b6c9e</font>", st_td), Paragraph("<b>Part III (Modules 7, 8, 9 & 10)</b>: Affine ranking cliff & Lab Exp 3 (teacher scale compression), Causal BS=16 PCHA-GS, Closed-Form Gauss-Markov Gain (+0.0094 SRCC), 10-step ablation ladder, and Pocket-Calculator Final Exam.", st_td)],
    ]
    t_auth = Table(authors_data, colWidths=[135, 130, 250])
    t_auth.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#162A4E")),
        ("BACKGROUND", (0, 1), (-1, 1), colors.HexColor("#F8FAFC")),
        ("BACKGROUND", (0, 2), (-1, 2), colors.HexColor("#EFF6FF")),
        ("BACKGROUND", (0, 3), (-1, 3), colors.HexColor("#F0FDF4")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(t_auth)
    story.append(Spacer(1, 10))

    # Embed Figure 1 right on the Cover Page!
    fig1_path = os.path.join(BASE_DIR, "coursework_fig1_2d_hyperbolic_gate.png")
    if os.path.exists(fig1_path):
        story.append(Image(fig1_path, width=320, height=163))
        story.append(Spacer(1, 4))

    # Executive Results Snapshot Table on Cover Page
    snap_data = [
        [Paragraph("<b>Held-Out Benchmark Split (BS=16, Zero Oracle)</b>", st_th), Paragraph("<b>Zero-Shot (B0)</b>", st_th), Paragraph("<b>Honest Blind Blend (B1b)</b>", st_th), Paragraph("<b>Prior 1D Gate (tau*=0.1025)</b>", st_th), Paragraph("<b>C3-SG Fast (T=15, Save 55%)</b>", st_th), Paragraph("<b>C3-SG Full (T=25)</b>", st_th)],
        [Paragraph("<b>Held-Out Split B-200</b> (800 Unseen, Macro SRCC/PLCC)", st_td), Paragraph("0.6072 / 0.6164", st_td), Paragraph("0.6260 / 0.6345", st_td), Paragraph("0.6300 / 0.6344", st_td), Paragraph("<b>0.6448 / 0.6516</b>", st_td), Paragraph("<b>0.6462 / 0.6510</b>", st_td)],
        [Paragraph("<b>Held-Out Split B-600</b> (2,400 Unseen, Macro SRCC/PLCC)", st_td), Paragraph("0.6292 / 0.6410", st_td), Paragraph("0.6488 / 0.6588", st_td), Paragraph("0.6509 / 0.6588", st_td), Paragraph("<b>0.6566 / 0.6672</b>", st_td), Paragraph("<b>0.6577 / 0.6670</b>", st_td)],
        [Paragraph("<b>AGIQA-20K Intra-Generator</b> (6 Generators Mean SRCC)", st_td), Paragraph("0.5679", st_td), Paragraph("0.5844", st_td), Paragraph("0.5829", st_td), Paragraph("<b>0.5874 / 0.5901</b>", st_td), Paragraph("<b>0.5858</b>", st_td)],
        [Paragraph("<b>Full Held-Out HPDv2</b> (3,539 Imgs, 7,725 Pairs, Acc)", st_td), Paragraph("77.68% (0 flips)", st_td), Paragraph("77.14% (-42 pairs)", st_td), Paragraph("77.57% (-9 pairs)", st_td), Paragraph("<b>77.73% (+4 net) / 77.72% (0 Danger, 87.6% saved)</b>", st_td), Paragraph("—", st_td)],
    ]
    t_snap = Table(snap_data, colWidths=[165, 65, 70, 70, 80, 65])
    t_snap.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E6B45")),
        ("BACKGROUND", (0, 1), (-1, -1), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    story.append(t_snap)
    story.append(Spacer(1, 10))

    # ==================== PARSE MARKDOWN INTO FLOWABLES ====================
    lines = md_text.splitlines()
    i = 0
    n = len(lines)
    in_code = False
    code_lang = ""
    code_buf = []

    while i < n:
        line = lines[i]
        stripped = line.strip()

        # Code block handling
        if stripped.startswith("```"):
            if not in_code:
                in_code = True
                code_lang = stripped[3:].strip().lower()
                code_buf = []
            else:
                in_code = False
                if code_lang != "mermaid" and code_buf:
                    raw_code = "\n".join(code_buf)
                    escaped_code = html.escape(raw_code).replace(" ", "&nbsp;").replace("\n", "<br/>")
                    story.append(Paragraph(escaped_code, st_code))
            i += 1
            continue

        if in_code:
            code_buf.append(line)
            i += 1
            continue

        # Display math $$ ... $$
        if stripped.startswith("$$"):
            eq_lines = []
            if stripped.endswith("$$") and len(stripped) > 4:
                eq_lines.append(stripped[2:-2])
                i += 1
            else:
                eq_lines.append(stripped[2:])
                i += 1
                while i < n and not lines[i].strip().endswith("$$"):
                    eq_lines.append(lines[i].strip())
                    i += 1
                if i < n:
                    eq_lines.append(lines[i].strip()[:-2])
                    i += 1
            eq_clean = clean_latex_str(" ".join(eq_lines).strip())
            story.append(Paragraph(html.escape(eq_clean), st_eq))
            continue

        # Image ![alt](path)
        if stripped.startswith("![") and "](" in stripped and stripped.endswith(")"):
            img_path = stripped.split("](")[1][:-1].strip()
            caption = stripped.split("![")[1].split("](")[0].strip()
            if os.path.exists(img_path):
                story.append(Spacer(1, 6))
                story.append(Image(img_path, width=515, height=262))
                story.append(Paragraph(f"<i>{html.escape(caption)}</i>", ParagraphStyle("Cap", fontName="DejaVuSans-Oblique", fontSize=8.0, leading=10.5, textColor=colors.HexColor("#475569"), alignment=TA_CENTER, spaceAfter=8)))
            i += 1
            continue

        # Markdown Table
        if stripped.startswith("|") and stripped.endswith("|"):
            tbl_lines = []
            while i < n and lines[i].strip().startswith("|") and lines[i].strip().endswith("|"):
                tbl_lines.append(lines[i].strip())
                i += 1
            rows = []
            for r_idx, tl in enumerate(tbl_lines):
                cells = [c.strip() for c in tl.strip("|").split("|")]
                # Skip separator row | :--- | :---: |
                if all(set(c).issubset(set(":- ")) and len(c) > 0 for c in cells):
                    continue
                is_header = (len(rows) == 0)
                row_flow = [
                    Paragraph(format_inline_md(c), st_th if is_header else st_td)
                    for c in cells
                ]
                rows.append(row_flow)
            if rows:
                ncols = max(len(r) for r in rows)
                for r in rows:
                    while len(r) < ncols:
                        r.append(Paragraph("", st_td))
                total_w = 515.0
                if ncols >= 6:
                    w0 = 135.0
                    rem = (total_w - w0) / (ncols - 1)
                    col_w = [w0] + [rem] * (ncols - 1)
                elif ncols == 5:
                    col_w = [145.0, 92.5, 92.5, 92.5, 92.5]
                elif ncols == 4:
                    col_w = [155.0, 120.0, 120.0, 120.0]
                else:
                    col_w = [total_w / ncols] * ncols
                t = Table(rows, colWidths=col_w, repeatRows=1)
                ts = [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#162A4E")),
                    ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("TOPPADDING", (0, 0), (-1, -1), 3.5),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
                    ("LEFTPADDING", (0, 0), (-1, -1), 4),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                ]
                for r_i in range(1, len(rows)):
                    bg = colors.HexColor("#F8FAFC") if r_i % 2 == 1 else colors.white
                    ts.append(("BACKGROUND", (0, r_i), (-1, r_i), bg))
                t.setStyle(TableStyle(ts))
                story.append(Spacer(1, 4))
                story.append(t)
                story.append(Spacer(1, 6))
            continue

        # Blockquote > ... (Classroom Discussions & Alerts)
        if stripped.startswith(">"):
            q_lines = []
            while i < n and lines[i].strip().startswith(">"):
                q_s = lines[i].strip()[1:].strip()
                if q_s.startswith("[!"):
                    q_s = re.sub(r"^\[![A-Z]+\]\s*", "", q_s)
                if q_s:
                    q_lines.append(format_inline_md(q_s))
                else:
                    q_lines.append("<br/>")
                i += 1
            if q_lines:
                joined_q = "<br/>".join(q_lines)
                story.append(Paragraph(joined_q, st_quote))
            continue

        # Horizontal rule
        if stripped in ("---", "***", "___"):
            story.append(HRFlowable(width="100%", thickness=0.6, color=colors.HexColor("#CBD5E1"), spaceBefore=4, spaceAfter=6))
            i += 1
            continue

        # Headings
        if stripped.startswith("# "):
            txt = format_inline_md(stripped[2:].strip()).replace('color="#0F3D6E"', 'color="#86EFAC"').replace('size="8.5"', 'size="13"')
            if "Zero-to-Mastery Coursework" not in stripped:
                if "PART I:" not in stripped:
                    story.append(PageBreak())
                story.append(Paragraph(txt, st_part))
            i += 1
            continue
        if stripped.startswith("## Quick Visual Map"):
            i += 1
            continue
        if stripped.startswith("## "):
            txt = format_inline_md(stripped[3:].strip())
            story.append(Paragraph(txt, st_mod))
            i += 1
            continue
        if stripped.startswith("### "):
            txt = format_inline_md(stripped[4:].strip())
            story.append(Paragraph(txt, st_h3))
            i += 1
            continue
        if stripped.startswith("#### "):
            txt = format_inline_md(stripped[5:].strip())
            story.append(Paragraph(txt, st_h4))
            i += 1
            continue

        # Bullet / numbered list
        if re.match(r"^(\-|\*|\d+\.)\s+", stripped):
            m = re.match(r"^(\-|\*|\d+\.)\s+(.*)$", stripped)
            marker = "•" if m.group(1) in ("-", "*") else m.group(1)
            body_txt = format_inline_md(m.group(2))
            story.append(Paragraph(f"<b>{marker}</b> {body_txt}", st_bullet))
            i += 1
            continue

        if not stripped:
            i += 1
            continue

        # Standard paragraph
        story.append(Paragraph(format_inline_md(stripped), st_body))
        i += 1

    doc.build(story, canvasmaker=TextbookCanvas)
    shutil.copyfile(WS_PDF, BRAIN_PDF)
    print(f"Compiled PDF textbook successfully -> {WS_PDF} ({os.path.getsize(WS_PDF)} bytes)")
    print(f"Copied PDF textbook to artifact dir -> {BRAIN_PDF}")


if __name__ == "__main__":
    md_with_figs = embed_figures_into_markdown()
    build_pdf_from_markdown(md_with_figs)
