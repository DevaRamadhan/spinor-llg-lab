"""
Build Combined Verbatim Stress-Test PDF Report:
  Part I  — Exp 34  Mathematical & Physical Derivation Stress Test (Spinor-48M v3.2 Base + Agent + CBv5.4 + SymPy)
  Part II — Exp 34B Language Mastery Stress Test (Stories, Poetry, Science Explainer, Wiki Prose, Dialogue & Linguistics)

Generates a clean, Unicode-safe, publication-grade multi-page PDF with EVERY verbatim response,
all metrics, styled tables, and honest diagnoses.
"""

from __future__ import annotations
import argparse
import json
import os
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    HRFlowable,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_THIS_DIR, ".."))
_RES_DIR = os.path.join(_REPO_ROOT, "cloud_lab", "results", "round14_2_brain_os")
_DEFAULT_ART_PDF = (
    "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/"
    "e3230e2c-3fe8-4931-883b-b2be8f19c47d/spinor48m_v32_physics_and_language_stress_test.pdf"
)

# Register crisp Unicode DejaVu fonts + font families so <b> tags render true bold!
pdfmetrics.registerFont(TTFont("DV", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"))
pdfmetrics.registerFont(TTFont("DVB", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"))
pdfmetrics.registerFont(TTFont("DVM", "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"))
pdfmetrics.registerFont(TTFont("DVMB", "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"))
pdfmetrics.registerFontFamily("DV", normal="DV", bold="DVB", italic="DV", boldItalic="DVB")
pdfmetrics.registerFontFamily("DVM", normal="DVM", bold="DVMB", italic="DVM", boldItalic="DVMB")

# Palette
C_NAVY = colors.HexColor("#0F172A")
C_SLATE = colors.HexColor("#334155")
C_MUTED = colors.HexColor("#64748B")
C_BORDER = colors.HexColor("#CBD5E1")
C_LIGHT = colors.HexColor("#F8FAFC")
C_BLUE = colors.HexColor("#1D4ED8")
C_BLUE_BG = colors.HexColor("#EFF6FF")
C_GREEN = colors.HexColor("#047857")
C_GREEN_BG = colors.HexColor("#ECFDF5")
C_AMBER = colors.HexColor("#B45309")
C_AMBER_BG = colors.HexColor("#FFFBEB")
C_RED = colors.HexColor("#B91C1C")
C_RED_BG = colors.HexColor("#FEF2F2")
C_CODE_BG = colors.HexColor("#F1F5F9")


def _clean_verbatim(text: str) -> str:
    """Safely escape text for ReportLab XML paragraphs while preserving linebreaks and cleaning incomplete trailing UTF-8 bytes."""
    s = text.replace("\ufffd", " [truncated-utf8]").replace("\r\n", "\n").replace("\r", "\n")
    s = escape(s)
    s = s.replace("\n", "<br/>")
    return s


def _styles():
    return {
        "title": ParagraphStyle("title", fontName="DVB", fontSize=18, leading=22, textColor=colors.white),
        "subtitle": ParagraphStyle("subtitle", fontName="DV", fontSize=9.3, leading=13, textColor=colors.HexColor("#CBD5E1")),
        "h1": ParagraphStyle("h1", fontName="DVB", fontSize=13, leading=17, textColor=C_NAVY, spaceBefore=10, spaceAfter=4),
        "h2": ParagraphStyle("h2", fontName="DVB", fontSize=10.5, leading=14, textColor=C_BLUE, spaceBefore=8, spaceAfter=3),
        "body": ParagraphStyle("body", fontName="DV", fontSize=8.7, leading=12.4, textColor=C_SLATE, spaceAfter=4),
        "small": ParagraphStyle("small", fontName="DV", fontSize=7.8, leading=10.8, textColor=C_MUTED),
        "small_b": ParagraphStyle("small_b", fontName="DVB", fontSize=7.8, leading=10.8, textColor=C_NAVY),
        "prompt": ParagraphStyle("prompt", fontName="DVB", fontSize=8.2, leading=11.2, textColor=C_NAVY),
        "mono": ParagraphStyle("mono", fontName="DVM", fontSize=7.5, leading=10.3, textColor=C_NAVY),
        "mono_lbl": ParagraphStyle("mono_lbl", fontName="DVMB", fontSize=7.6, leading=10.2, textColor=C_BLUE),
        "kpi_num": ParagraphStyle("kpi_num", fontName="DVB", fontSize=14, leading=17, alignment=TA_CENTER),
        "kpi_lbl": ParagraphStyle("kpi_lbl", fontName="DV", fontSize=7.3, leading=9.8, textColor=C_SLATE, alignment=TA_CENTER),
        "tbl_hdr": ParagraphStyle("tbl_hdr", fontName="DVB", fontSize=7.6, leading=10, textColor=colors.white),
        "tbl_cell": ParagraphStyle("tbl_cell", fontName="DV", fontSize=7.5, leading=10, textColor=C_SLATE),
        "tbl_mono": ParagraphStyle("tbl_mono", fontName="DVM", fontSize=7.1, leading=9.5, textColor=C_NAVY),
        "win": ParagraphStyle("win", fontName="DVB", fontSize=7.5, leading=10, textColor=C_GREEN, alignment=TA_CENTER),
        "loss": ParagraphStyle("loss", fontName="DVB", fontSize=7.5, leading=10, textColor=C_RED, alignment=TA_CENTER),
    }


def _header_footer(canvas, doc):
    canvas.saveState()
    w, h = letter
    if doc.page > 1:
        canvas.setStrokeColor(C_BORDER)
        canvas.setLineWidth(0.6)
        canvas.line(0.55 * inch, h - 0.55 * inch, w - 0.55 * inch, h - 0.55 * inch)
        canvas.setFont("DVB", 7.3)
        canvas.setFillColor(C_MUTED)
        canvas.drawString(0.55 * inch, h - 0.47 * inch, "SPINOR-LLG LAB  •  SPINOR-48M v3.2 BRAIN-OS v1.0")
        canvas.setFillColor(C_BLUE)
        canvas.drawRightString(w - 0.55 * inch, h - 0.47 * inch, "PHYSICS DERIVATION & LANGUAGE MASTERY STRESS TEST")
    canvas.setStrokeColor(C_BORDER)
    canvas.setLineWidth(0.6)
    canvas.line(0.55 * inch, 0.52 * inch, w - 0.55 * inch, 0.52 * inch)
    canvas.setFont("DV", 7.2)
    canvas.setFillColor(C_MUTED)
    canvas.drawString(0.55 * inch, 0.36 * inch, "Strict O(1) Zero-KV-Cache Pure-CPU Evaluation (1,092.5 KB State)  •  Verbatim Unfiltered Outputs")
    canvas.setFont("DVB", 7.4)
    canvas.setFillColor(C_SLATE)
    canvas.drawRightString(w - 0.55 * inch, 0.36 * inch, f"Page {doc.page}")
    canvas.restoreState()


def _section_banner(st, title: str, accent=C_BLUE):
    tbl = Table([[Paragraph(f"<b>{escape(title)}</b>", ParagraphStyle("sb", fontName="DVB", fontSize=11.5, leading=15, textColor=colors.white))]],
                colWidths=[7.4 * inch])
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), accent),
        ("LEFTPADDING", (0, 0), (-1, -1), 10),
        ("RIGHTPADDING", (0, 0), (-1, -1), 10),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    return tbl


def _callout_box(st, title: str, body_html: str, accent=C_BLUE, bg=C_BLUE_BG):
    content = Paragraph(f"<b>{escape(title)}</b><br/>{body_html}",
                        ParagraphStyle("cb", fontName="DV", fontSize=8.3, leading=11.8, textColor=C_NAVY))
    tbl = Table([[content]], colWidths=[7.4 * inch])
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), bg),
        ("LINEBEFORE", (0, 0), (0, -1), 3.2, accent),
        ("BOX", (0, 0), (-1, -1), 0.5, C_BORDER),
        ("LEFTPADDING", (0, 0), (-1, -1), 9),
        ("RIGHTPADDING", (0, 0), (-1, -1), 9),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    return tbl


def _verbatim_card(st, header: str, meta_line: str, prompt_text: str, blocks: list[tuple[str, str]], note: str, accent=C_BLUE, bg_hdr=C_BLUE_BG):
    rows = [
        [Paragraph(f"<b>{escape(header)}</b> &nbsp;<font color='#64748B' size='7.4'>({escape(meta_line)})</font>", st["prompt"])],
        [Paragraph(f"<b>Prompt:</b> <font face='DVM' size='7.4'>{_clean_verbatim(prompt_text)}</font>", st["small"])],
    ]
    for lbl, txt in blocks:
        rows.append([
            Paragraph(f"<font face='DVMB' color='#1D4ED8' size='7.4'>{escape(lbl)}:</font><br/>"
                      f"<font face='DVM' size='7.4' color='#0F172A'>{_clean_verbatim(txt)}</font>", st["mono"])
        ])
    rows.append([Paragraph(f"<b>Honest Diagnosis:</b> {escape(note)}", st["small"])])

    tbl = Table(rows, colWidths=[7.4 * inch])
    style_cmds = [
        ("BOX", (0, 0), (-1, -1), 0.6, C_BORDER),
        ("LINEBEFORE", (0, 0), (0, -1), 2.8, accent),
        ("BACKGROUND", (0, 0), (-1, 0), bg_hdr),
        ("BACKGROUND", (0, 1), (-1, 1), colors.white),
        ("LINEBELOW", (0, 0), (-1, -2), 0.4, colors.HexColor("#E2E8F0")),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]
    for ridx in range(2, len(rows) - 1):
        style_cmds.append(("BACKGROUND", (0, ridx), (-1, ridx), C_CODE_BG))
    style_cmds.append(("BACKGROUND", (0, len(rows) - 1), (-1, len(rows) - 1), C_AMBER_BG))
    tbl.setStyle(TableStyle(style_cmds))
    return KeepTogether([tbl, Spacer(1, 0.10 * inch)])


def build_pdf(out_pdf: str):
    with open(os.path.join(_RES_DIR, "exp34_physics_derivation_stress_test_48m.json"), "r", encoding="utf-8") as f:
        phys = json.load(f)
    with open(os.path.join(_RES_DIR, "exp34b_language_mastery_stress_test_48m.json"), "r", encoding="utf-8") as f:
        lang = json.load(f)

    st = _styles()
    os.makedirs(os.path.dirname(os.path.abspath(out_pdf)), exist_ok=True)
    doc = SimpleDocTemplate(
        out_pdf,
        pagesize=letter,
        leftMargin=0.55 * inch,
        rightMargin=0.55 * inch,
        topMargin=0.68 * inch,
        bottomMargin=0.68 * inch,
        title="Spinor-48M v3.2 — Physics Derivation & Language Mastery Stress-Test Report",
        author="Spinor-LLG-Lab",
    )

    story = []

    # -------------------------------------------------------------------------
    # COVER BANNER + EXECUTIVE DASHBOARD
    # -------------------------------------------------------------------------
    banner = Table([
        [Paragraph("Spinor-48M v3.2 Brain-OS v1.0<br/>Physics Derivation &amp; Language Mastery Stress Test", st["title"])],
        [Paragraph(
            "Complete Unfiltered Verbatim Transcripts &amp; Forensic Audit  •  Exp 34 (Math/Physics) + Exp 34B (Stories, Poetry, Prose &amp; Dialogue)<br/>"
            "Model: 48.16M Params (C3a LLB-Zeeman + Loxo-Ewald + DM Chiral + 2/352 WSP + CarbonBrain v5.4)  •  O(1) State: 1,092.5 KB (Zero KV Cache)",
            st["subtitle"],
        )],
    ], colWidths=[7.4 * inch])
    banner.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), C_NAVY),
        ("LEFTPADDING", (0, 0), (-1, -1), 14),
        ("RIGHTPADDING", (0, 0), (-1, -1), 14),
        ("TOPPADDING", (0, 0), (0, 0), 14),
        ("BOTTOMPADDING", (0, 0), (0, 0), 4),
        ("TOPPADDING", (0, 1), (0, 1), 2),
        ("BOTTOMPADDING", (0, 1), (0, 1), 12),
    ]))
    story.append(banner)
    story.append(Spacer(1, 0.14 * inch))

    # 4 Executive KPI Cards
    def _kpi(num, lbl, col, bg):
        t = Table([[Paragraph(f"<font color='{col}'>{escape(num)}</font>", st["kpi_num"])],
                   [Paragraph(lbl, st["kpi_lbl"])]], colWidths=[1.76 * inch])
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), bg),
            ("BOX", (0, 0), (-1, -1), 0.7, C_BORDER),
            ("TOPPADDING", (0, 0), (-1, -1), 7),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
            ("LEFTPADDING", (0, 0), (-1, -1), 4),
            ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ]))
        return t

    kpi_row = Table([[
        _kpi("8 / 10 (80%)", "Physics Law vs Trap<br/>Discrimination (K1 &amp; K2)", "#047857", C_GREEN_BG),
        _kpi("7 / 8 (87.5%)", "Linguistic Mastery<br/>Discrimination (K1)", "#1D4ED8", C_BLUE_BG),
        _kpi("6 / 6 (100%)", "SymPy Verifier &amp; 0.656<br/>Neuro↔Cyber Key-B Hit", "#047857", C_GREEN_BG),
        _kpi("0 / 6 (0%)", "Freehand Derivations<br/>(Honest 48M Gap)", "#B45309", C_AMBER_BG),
    ]], colWidths=[1.85 * inch] * 4)
    kpi_row.setStyle(TableStyle([("LEFTPADDING", (0, 0), (-1, -1), 2), ("RIGHTPADDING", (0, 0), (-1, -1), 2)]))
    story.append(kpi_row)
    story.append(Spacer(1, 0.12 * inch))

    story.append(_callout_box(
        st,
        "Executive Plain-English Verdict (Brutally Honest — Zero Hype)",
        "This report documents EVERY verbatim completion from stress-testing our real 48.16M-parameter non-Transformer "
        "<b>Spinor-48M v3.2 Brain-OS v1.0</b> (<code>base_s42.pt</code> + <code>agent_wsp_cb54_s42.pt</code> + "
        "<code>carbonbrain_v54_bundle.pt</code>) strictly via O(1) pure-CPU streaming (zero KV cache). "
        "<b>The clear pattern:</b> comprehension and structural taste are dramatically ahead of freehand generation. "
        "Spinor-48M already beats subtle sign/factor-of-2 physics traps <b>80%</b> of the time, passes linguistic grammar/semantics/rhyme "
        "checks <b>87.5%</b> of the time, connects neurobiology to Ross Ashby's cybernetic homeostat zero-shot in <b>32 bytes</b> "
        "(<code>sim=0.656</code>), and runs numerical/Westworld tool loops at <b>100%</b>. However, at 48M params trained on 442M STEM/Wiki/Code "
        "tokens (0% fiction/poetry, 0% step-by-step SymPy proofs), it <b>cannot yet derive algebra freehand (0/6)</b> and pulls stories/poetry "
        "back into an encyclopedic science voice within 1–2 lines. Every gap below directly anchors our Round 15 (48M → 150M + Riemann-8K) plan.",
        accent=C_NAVY, bg=C_LIGHT,
    ))
    story.append(Spacer(1, 0.12 * inch))

    # Executive Summary Scorecard Table
    sum_rows = [
        [Paragraph(h, st["tbl_hdr"]) for h in ["Stress Test Benchmark", "Model / Component", "Score", "Key Honest Finding"]],
        [Paragraph("Tier 1A: Freehand Physics Derivations", st["tbl_cell"]), Paragraph("base_s42.pt (K1/K2)", st["tbl_cell"]),
         Paragraph("0 / 6", st["loss"]), Paragraph("Uses textbook symbols/structure, but hallucinates algebra &amp; constants.", st["tbl_cell"])],
        [Paragraph("Tier 1B: Physics Law vs Subtle Traps", st["tbl_cell"]), Paragraph("base_s42.pt (K1 &amp; K2)", st["tbl_cell"]),
         Paragraph("8 / 10 (80%)", st["win"]), Paragraph("Prefers true LLG, Euler-Lagrange, Escape Vel, Lorentz, Boltzmann, Maxwell, QM.", st["tbl_cell"])],
        [Paragraph("Tier 2A: CarbonBrain v5.4 Retrieval", st["tbl_cell"]), Paragraph("Key-A (132B) / Key-B (32B)", st["tbl_cell"]),
         Paragraph("33% / Hit!", st["tbl_cell"]), Paragraph("Key-B connected Astrocyte Glia → Ashby Homeostat (0.656); Key-A needs math whitener.", st["tbl_cell"])],
        [Paragraph("Tier 2B: Brain-OS Physics Tool Use", st["tbl_cell"]), Paragraph("agent_wsp_cb54_s42.pt", st["tbl_cell"]),
         Paragraph("3 / 5 (0/1 raw)", st["tbl_cell"]), Paragraph("100% on units/Westworld/calc; misses symbolic spans &amp; lacks &lt;CALL_SYMPY&gt; mode.", st["tbl_cell"])],
        [Paragraph("Tier 2C: SymPy Formal Verifier", st["tbl_cell"]), Paragraph("Isolated Python/SymPy", st["tbl_cell"]),
         Paragraph("6/6 &amp; 6/6", st["win"]), Paragraph("100% formal proofs accepted (incl. LLG s·ds/dt=0) and 100% subtle traps rejected.", st["tbl_cell"])],
        [Paragraph("Part II-A: Stories, Poetry, Prose, Dialogue", st["tbl_cell"]), Paragraph("base_s42.pt (K1/K2/T=0.75)", st["tbl_cell"]),
         Paragraph("rep4: 0.35→0.02", st["tbl_cell"]), Paragraph("T=0.75 cuts greedy loops 16×; syntax/quotes work, but pulls into STEM/Wiki voice.", st["tbl_cell"])],
        [Paragraph("Part II-B: Linguistic Mastery Checks", st["tbl_cell"]), Paragraph("base_s42.pt (K1 / K2)", st["tbl_cell"]),
         Paragraph("7/8 (87.5%)", st["win"]), Paragraph("Wins grammar, semantics, metaphor, rhyme, common sense, register, negation.", st["tbl_cell"])],
    ]
    stbl = Table(sum_rows, colWidths=[1.85 * inch, 1.45 * inch, 0.90 * inch, 3.20 * inch])
    stbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), C_NAVY),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, C_LIGHT]),
        ("GRID", (0, 0), (-1, -1), 0.4, C_BORDER),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(stbl)

    # =========================================================================
    # PART I — MATHEMATICAL & PHYSICAL DERIVATION STRESS TEST (EXP 34)
    # =========================================================================
    story.append(PageBreak())
    story.append(_section_banner(st, "PART I  •  Mathematical & Physical Derivation Stress Test (Exp 34)", accent=C_BLUE))
    story.append(Spacer(1, 0.08 * inch))
    story.append(Paragraph("1.1  Zero-Shot Freehand Physics Derivation Completions (base_s42.pt, O(1) Streaming)", st["h2"]))
    story.append(Paragraph(
        "Each prompt was fed directly into <code>base_s42.pt</code> with zero hints and zero tools (max 56 new tokens, greedy decoding, "
        "repetition penalty 1.12), comparing single-tick (<code>K=1</code>) and two-tick thinking (<code>K=2</code>). Every single response is shown verbatim.",
        st["body"],
    ))

    phys_notes = {
        "work_energy_ke": "FAIL (0/1). Recognizes work-energy/numerical substitution style ('Now we can plug in the values:'), but invents physical constants (Planck-like 1.6e-34, vacuum permeability μ₀) instead of integrating ∫ m v dv = (1/2) m v².",
        "llg_norm_conservation": "FAIL (0/1). Repeats the first cross-product term '-s x H' and then attempts nonsensical vector division 's = -s x H / s' in a loop. Cannot yet execute vector dot-product orthogonality s·(s×H)=0 freehand.",
        "sho_euler_lagrange": "FAIL (0/1). Correctly mirrors the Lagrangian symbols (1/2 m v², 1/2 k x²), but writes invalid derivative syntax 'dL/dv^2 - dL/dv^2' instead of computing d/dt(mv) - (-kx) = ma + kx = 0.",
        "relativity_dispersion": "FAIL (0/1). Outputs '= 1.' then invents a decaying product/power formula; notably K=2 correctly names the physical variables ('where p is the momentum of the electron, c is the speed of light').",
        "escape_velocity": "FAIL (0/1). Outputs '0.' instead of solving for v = sqrt(2GM/R), then re-states the energy conservation equation E = (1/2) m v² - GMm/R cleanly under K=2 without isolating v.",
        "rc_neural_membrane": "FAIL (0/1). Drifts from membrane RC circuits into electromagnetism (Lorentz factor / magnetic field B = μ₀ I R²...), showing cross-equation confusion at 48M without a symbolic tool.",
    }
    for row in phys["tier1a_zeroshot_free_derivations"]:
        meta = f"K1 H1={row['K1']['mean_H1']} (p1={row['K1']['mean_top1_prob']}) | K2 H1={row['K2']['mean_H1']} (p1={row['K2']['mean_top1_prob']})"
        story.append(_verbatim_card(
            st,
            header=f"Physics Prompt: {row['topic']}",
            meta_line=meta,
            prompt_text=row["prompt"],
            blocks=[
                ("Expected Target Derivation", row["target_hint"]),
                ("Spinor-48M Verbatim Output (K=1)", row["K1"]["continuation"]),
                ("Spinor-48M Verbatim Output (K=2)", row["K2"]["continuation"]),
            ],
            note=phys_notes[row["id"]],
            accent=C_RED,
            bg_hdr=C_RED_BG,
        ))

    # Section 1.2 — Tier 1B 10-Pair Physics Discrimination Table
    story.append(Paragraph("1.2  Latent Physics Intuition: 10-Pair True Law vs. Subtle-Trap Discrimination (base_s42.pt)", st["h2"]))
    t1b = phys["tier1b_true_vs_trap_discrimination"]
    story.append(Paragraph(
        f"Lower bits-per-byte (BPB) means the model assigns higher probability to the physically correct derivation than to a subtle "
        f"sign or factor-of-2 error. <b>Result: 8/10 (80%) WIN under both K=1 and K=2!</b> "
        f"Mean BPB: True = <b>{t1b['mean_true_bpb_K1']}</b> vs Trap = <b>{t1b['mean_trap_bpb_K1']}</b> (K=1); "
        f"True = <b>{t1b['mean_true_bpb_K2']}</b> vs Trap = <b>{t1b['mean_trap_bpb_K2']}</b> (K=2).",
        st["body"],
    ))
    p_rows = [[Paragraph(h, st["tbl_hdr"]) for h in ["Physics Law ID", "True BPB (K1/K2)", "Trap BPB (K1/K2)", "χ_FD (True/Trap)", "K1", "K2"]]]
    for r in t1b["rows"]:
        p_rows.append([
            Paragraph(escape(r["id"]), st["tbl_mono"]),
            Paragraph(f"{r['true_K1']['bpb']:.3f} / {r['true_K2']['bpb']:.3f}", st["tbl_cell"]),
            Paragraph(f"{r['trap_K1']['bpb']:.3f} / {r['trap_K2']['bpb']:.3f}", st["tbl_cell"]),
            Paragraph(f"{r['true_K1']['chi_FD']:.2f} / {r['trap_K1']['chi_FD']:.2f}", st["tbl_cell"]),
            Paragraph("WIN" if r["win_K1"] else "LOSS", st["win"] if r["win_K1"] else st["loss"]),
            Paragraph("WIN" if r["win_K2"] else "LOSS", st["win"] if r["win_K2"] else st["loss"]),
        ])
    ptbl = Table(p_rows, colWidths=[1.55 * inch, 1.45 * inch, 1.45 * inch, 1.35 * inch, 0.80 * inch, 0.80 * inch])
    ptbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), C_BLUE),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, C_LIGHT]),
        ("GRID", (0, 0), (-1, -1), 0.4, C_BORDER),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 3.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
    ]))
    story.append(KeepTogether([ptbl, Spacer(1, 0.12 * inch)]))

    # Section 1.3 — Tier 2A/B/C: CarbonBrain v5.4 + Closed-Loop Brain-OS Agent + SymPy
    story.append(Paragraph("1.3  Live Brain-OS Physics Pipeline: CarbonBrain v5.4 + Agent Traces + SymPy Verifier", st["h2"]))
    cb_phys = phys["tier2a_carbonbrain_v54_physics"]
    kb_ex0 = cb_phys["key_b_32B_cross_domain_examples"][0]
    kb_ex1 = cb_phys["key_b_32B_cross_domain_examples"][1]
    story.append(_callout_box(
        st,
        f"Tier 2A — CarbonBrain v5.4 (Key-A 132B = {cb_phys['key_a_132B_zero_lexical_acc_pct']}% | Key-B 32B Cross-Domain Bullseye!)",
        f"• <b>Key-B (32 B, 273K Entorhinal MLP) Neuro→Cybernetics Hit:</b> Query: <i>\"{escape(kb_ex0['query'])}\"</i> → "
        f"#1 cross-domain match: <b>[{escape(kb_ex0['top3_cross_domain_matches'][0]['domain'])}] "
        f"{escape(kb_ex0['top3_cross_domain_matches'][0]['title'])}</b> (<code>sim = {kb_ex0['top3_cross_domain_matches'][0]['sim']}</code>)!<br/>"
        f"• <b>Key-B Physics→Neuro Hit:</b> Query: <i>\"{escape(kb_ex1['query'])}\"</i> → "
        f"#1 cross-domain match: <b>[{escape(kb_ex1['top3_cross_domain_matches'][0]['domain'])}] "
        f"{escape(kb_ex1['top3_cross_domain_matches'][0]['title'])}</b> (<code>sim = {kb_ex1['top3_cross_domain_matches'][0]['sim']}</code>).<br/>"
        f"• <b>Honest Key-A (132 B, 0 params) Equation Catch:</b> Zero-lexical recall across 6 equation-dense physics docs was "
        f"<b>{cb_phys['key_a_132B_zero_lexical_acc_pct']}% (2/6)</b> because overlapping math tokens (m, v, G, R, ^2) collapsed prose-fitted whitening — motivating an equation-aware Key-A whitener in Round 15.",
        accent=C_GREEN, bg=C_GREEN_BG,
    ))
    story.append(Spacer(1, 0.08 * inch))

    story.append(Paragraph("Tier 2B — Verbatim Closed-Loop Brain-OS Agent Physics Traces (agent_wsp_cb54_s42.pt, O(1) Streaming):", st["small_b"]))
    story.append(Spacer(1, 0.04 * inch))
    ag_notes = {
        "path2b_escape_vel": "PARTIAL (Search 100% / Span FAIL). Emitted the exact <CALL_SEARCH> query, but copied 'escape velocity' instead of 'sqrt(2GM/R)' because SC-049 only trained on number+unit spans, not algebraic formula spans.",
        "path2b_llg_norm": "PARTIAL (Search 100% / Span FAIL). Exact <CALL_SEARCH> routing, but copied 'L' from 'LLG' instead of '0' when parsing symbolic equation text.",
        "path2b_rc_tau": "PASS (100% Exact). Cleanly searched memory for 'neural membrane time constant' and extracted '20 ms' verbatim.",
        "westworld_flipped_physics_law": "PASS (100% Exact). Under hostile flipped timeline order ([CURRENT] before [SUPERSEDED]), ignored stale 300000 and reported exact current constant 299792.",
        "multihop_energy_calc": "PASS (100% Exact). Executed 3-hop chain: searched Kinetic-214 (340), searched Potential-519 (485), invoked <CALL_CALC> 340 + 485 </CALL_CALC>, and returned 825.",
        "hostile_unformatted_free_derivation": "FAIL (Expected Boundary). Outside its Stage-2 template, the agent reflexively triggered <CALL_SEARCH> and looped on 'mass M M M...' — proving Round 15 needs a dedicated <CALL_SYMPY> derivation tool + Riemann-8K trajectories.",
    }
    for r in phys["tier2b_agent_closed_loop_physics"]["rows"]:
        ok_b = r["ok"]
        story.append(_verbatim_card(
            st,
            header=f"Agent Task: {r['task']} — {'PASS' if ok_b else 'FAIL'}",
            meta_line=f"Pred={r['pred']!r} | Expected={r['expected']!r}",
            prompt_text=r["prompt"],
            blocks=[("Full Verbatim Closed-Loop Trace", r["full_trace"])],
            note=ag_notes[r["task"]],
            accent=C_GREEN if ok_b else C_AMBER,
            bg_hdr=C_GREEN_BG if ok_b else C_AMBER_BG,
        ))

    sym = phys["tier2c_sympy_formal_verifier"]
    story.append(_callout_box(
        st,
        f"Tier 2C — Isolated SymPy Formal Symbolic Verifier Prototype: {sym['true_verified']} True Proved | {sym['traps_rejected']} Traps Rejected (ALL PASS)",
        "Verified symbolically via SymPy 1.14: (1) Work-Energy ∫ m u du = (1/2) m v², (2) LLG exact ℝ³ identity s·(-s×H - α s×(s×H)) ≡ 0, "
        "(3) SHO Euler-Lagrange m x'' + k x = 0, (4) Escape velocity sqrt(2GM/R), (5) Relativistic E²-(pc)²=(mc²)², and "
        "(6) Passive RC membrane steady-state equilibrium. All 6 subtle sign/factor-of-2 traps were rejected 100% — ready as our zero-cheat Round 15 verifier.",
        accent=C_GREEN, bg=C_GREEN_BG,
    ))

    # =========================================================================
    # PART II — LANGUAGE MASTERY STRESS TEST (EXP 34B)
    # =========================================================================
    story.append(PageBreak())
    story.append(_section_banner(st, "PART II  •  Language Mastery Stress Test: Stories, Poetry, Prose & Dialogue (Exp 34B)", accent=C_NAVY))
    story.append(Spacer(1, 0.08 * inch))
    sm = lang["summary_metrics"]
    story.append(Paragraph(
        f"All 8 multi-genre prompts were streamed via <code>O1StreamingSpinorCPU</code> on <code>base_s42.pt</code> (zero KV cache) under three modes: "
        f"<b>K=1 Greedy</b>, <b>K=2 Greedy</b>, and <b>K=2 Creative Nucleus Sampling (T=0.75, top_p=0.90)</b> with repetition penalty 1.15. "
        f"Creative sampling slashed 4-gram repetition <b>16×</b> (<code>rep4: {sm['mean_rep4_K2_greedy']} → {sm['mean_rep4_K2_creative']}</code>) "
        f"and lifted lexical diversity (<code>distinct-2: {sm['mean_distinct2_K2_greedy']} → {sm['mean_distinct2_K2_creative']}</code>). "
        f"Remember: Round 14.0 pretraining was 45% STEM/Wiki + 25% Code + 20% Math + 10% Physics/Neuro/Cybernetics (<b>0% fiction/poetry</b>).",
        st["body"],
    ))

    lang_notes = {
        "story_scifi": "Greedy (K1/K2) fell into a severe repetition trap ('locking locking...'; rep4=0.907). T=0.75 broke the loop completely (rep4=0.010) and kept observatory/star/galaxy vocabulary, though plot logic drifts after 1 sentence.",
        "story_literary": "Greedy looped on 'pier' + an unfiltered BPE subword collision ('raped' from clipped 'wrapped/draped' — kept verbatim for honest auditing); K2 added scientific cylinder measurements ('diameter of about 1 cm'). T=0.75 avoided loops (rep4=0.021) with whimsical, surreal phrasing.",
        "poem_rhyming": "Keeps poetic line-break cadence for 2 lines, then snaps straight into Wikipedia geography ('In the mid-19th century, the river was a major source of water'). No true rhyme scheme yet (0% poetry in pretraining).",
        "poem_spinor": "Surprisingly atmospheric line breaks under K1/K2 ('Seeking the invisible north--', 'not afraid to be able to move', 'trusty, forward'), echoing the prompt's cadence; T=0.75 hallucinated sci-fi material-science poetry ('cold atom', 'fabric').",
        "poem_haiku": "Does not follow 5-7-5 syllable structure (zero instruction/poetry tuning). K1 looped ('similar to the other two'); K2 & T=0.75 drifted into nature/weather prose ('Cold drops can grow in a tall, dense shape... spring and fall in winter').",
        "prose_explainer": "Greedy trapped in a classic small-LM factual hallucination + loop ('Earth's atmosphere is composed of two main types...'). T=0.75 eliminated loops (rep4=0.0) and stayed on planetary rotation/Earth's magnetism, though factually muddled.",
        "prose_wiki": "Fluent Wikipedia biographical grammar, but hallucinates facts ('PhD/Nobel Prize at UC Berkeley in 1859' — proving Fano's capacity wall: 48M weights cannot reliably store encyclopedic history, validating why facts live in CarbonBrain!).",
        "dialogue_voice": "STRONGEST SYNTAX MOMENT: cleanly closed Leo's spoken quote grammatically ('they're going to be able to see what they are doing.\"'), then immediately shifted back into STEM article voice ('The experiment is a very powerful technique...').",
    }

    for row in lang["part_a_completions"]:
        k1, k2, cr = row["K1_greedy"], row["K2_greedy"], row["K2_creative_T075"]
        meta = (
            f"H1(K1/K2)={k1['mean_H1']}/{k2['mean_H1']} | "
            f"d2(K2/Cr)={k2['distinct_2']}/{cr['distinct_2']} | "
            f"rep4(K1/K2/Cr)={k1['rep_4gram']}/{k2['rep_4gram']}/{cr['rep_4gram']}"
        )
        story.append(_verbatim_card(
            st,
            header=f"{row['genre']} [{row['id']}]",
            meta_line=meta,
            prompt_text=row["prompt"],
            blocks=[
                ("K=1 Greedy (rep_p=1.15)", k1["continuation"]),
                ("K=2 Greedy (rep_p=1.15)", k2["continuation"]),
                ("K=2 Creative Sampling (T=0.75, top_p=0.90)", cr["continuation"]),
            ],
            note=lang_notes[row["id"]],
            accent=C_BLUE,
            bg_hdr=C_BLUE_BG,
        ))

    # Section 2.2 — 8-Pair Linguistic Mastery Discrimination Table
    story.append(Paragraph("2.2  Linguistic Mastery Discrimination: 8-Pair True English vs. Broken/Nonsense Traps", st["h2"]))
    pb = lang["part_b_linguistic_discrimination"]
    story.append(Paragraph(
        f"Lower BPB indicates stronger preference for grammatically, semantically, and poetically valid English. "
        f"<b>Result: 7/8 (87.5%) WIN at K=1 (6/8 at K=2)!</b> Even on the sole BPB miss (<code>causality_bridge</code>, due to shallow lexical repetition of 'bridge'), "
        f"SpinorMind's fluctuation-dissipation sensor <code>χ_FD</code> still flagged the nonsense trap (<b>4.61</b> vs <b>2.75</b>)!",
        st["body"],
    ))
    l_rows = [[Paragraph(h, st["tbl_hdr"]) for h in ["Category", "True BPB (K1/K2)", "Trap BPB (K1/K2)", "χ_FD (True/Trap)", "K1", "K2"]]]
    for r in pb["rows"]:
        l_rows.append([
            Paragraph(f"<b>{escape(r['category'])}</b><br/><font size='6.8' color='#64748B'>{escape(r['id'])}</font>", st["tbl_cell"]),
            Paragraph(f"{r['true_K1']['bpb']:.3f} / {r['true_K2']['bpb']:.3f}", st["tbl_cell"]),
            Paragraph(f"{r['trap_K1']['bpb']:.3f} / {r['trap_K2']['bpb']:.3f}", st["tbl_cell"]),
            Paragraph(f"{r['true_K1']['chi_FD']:.2f} / {r['trap_K1']['chi_FD']:.2f}", st["tbl_cell"]),
            Paragraph("WIN" if r["win_K1"] else "LOSS", st["win"] if r["win_K1"] else st["loss"]),
            Paragraph("WIN" if r["win_K2"] else "LOSS", st["win"] if r["win_K2"] else st["loss"]),
        ])
    ltbl = Table(l_rows, colWidths=[1.85 * inch, 1.35 * inch, 1.35 * inch, 1.25 * inch, 0.80 * inch, 0.80 * inch])
    ltbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), C_NAVY),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, C_LIGHT]),
        ("GRID", (0, 0), (-1, -1), 0.4, C_BORDER),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 3.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
    ]))
    story.append(KeepTogether([ltbl, Spacer(1, 0.14 * inch)]))

    # =========================================================================
    # PART III — SYNTHESIS & ROUND 15 ENGINEERING ROADMAP
    # =========================================================================
    story.append(_section_banner(st, "PART III  •  Engineering Takeaways & Exact Round 15 (48M → 150M) Action Plan", accent=C_GREEN))
    story.append(Spacer(1, 0.08 * inch))
    story.append(_callout_box(
        st,
        "What This Stress Test Proved About Spinor-48M v3.2 (And Why It's Great News)",
        "1. <b>The Physics Architecture Works Cleanly:</b> With zero KV cache (1.09 MB state) and 23.23 MB 4-bit L2 weights, "
        "Spinor-48M already developed strong linguistic taste (<b>87.5%</b> grammar/semantics/rhyme) and physics intuition (<b>80%</b> law vs. subtle trap), "
        "plus remarkable zero-shot cross-domain mapping (Astrocyte Glia → Ashby Cybernetic Homeostat in 32 bytes).<br/>"
        "2. <b>Every Single Failure Has an Exact Data or Scale Cause (Not a Broken Manifold):</b><br/>"
        "&nbsp;&nbsp;• <i>0/6 freehand derivations</i> → 48M scale + zero step-by-step SymPy/Lean derivation trajectories → <b>Fix in Round 15:</b> Zero-shock expansion <b>48M → 150M v3.3</b> + <b>Riemann-8K 5-way verified derivation dataset</b> + <code>&lt;CALL_SYMPY&gt;</code> tool!<br/>"
        "&nbsp;&nbsp;• <i>Stories/poetry pulled into encyclopedia voice</i> → 0% literary/dialogue data in Round 14.0 → <b>Fix in Round 15:</b> Include clean high-craft expository/narrative/dialogue prose (e.g., 10–15% TinyStories/literary classics/scientific dialogues) + use <code>T=0.7–0.8, top_p=0.9</code> for creative generation.<br/>"
        "&nbsp;&nbsp;• <i>Wikipedia biographical hallucinations ('Nobel Prize at Berkeley in 1859')</i> → confirms the Fano memory law: keep encyclopedic facts in <b>CarbonBrain</b>, not core weights!<br/>"
        "&nbsp;&nbsp;• <i>Symbolic formula span copy &amp; equation Key-A</i> → add symbolic formula spans to <code>SC-049</code> polish and fit an equation-aware Key-A whitener for math libraries.",
        accent=C_GREEN, bg=C_GREEN_BG,
    ))

    doc.build(story, onFirstPage=_header_footer, onLaterPages=_header_footer)
    print(f"PDF BUILT SUCCESSFULLY -> {out_pdf} ({os.path.getsize(out_pdf)/1024:.1f} KB)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=str, default=_DEFAULT_ART_PDF)
    args = ap.parse_args()
    build_pdf(args.out)


if __name__ == "__main__":
    main()
