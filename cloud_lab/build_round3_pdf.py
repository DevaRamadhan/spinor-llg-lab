"""
Build the Archival 6-Page PDF Report: `reports/round3_scaling_and_track2.pdf`.

Uses pure Matplotlib `PdfPages` (vector text + crisp tables + embedded 200-DPI synthesis figures)
and simultaneously exports per-page PNG previews to `--preview_dir` for visual quality verification.
"""

from __future__ import annotations
import argparse
import os
import shutil
import textwrap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.image as mpimg
from matplotlib.backends.backend_pdf import PdfPages

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_THIS_DIR, ".."))
_FIG_DIR = os.path.join(_REPO_ROOT, "cloud_lab", "figures")

# Cohesive academic palette
C_NAVY = "#0F172A"
C_SLATE = "#334155"
C_MUTED = "#64748B"
C_BORDER = "#CBD5E1"
C_BG_SOFT = "#F8FAFC"
C_BLUE = "#1D4ED8"
C_BLUE_BG = "#EFF6FF"
C_GREEN = "#047857"
C_GREEN_BG = "#ECFDF5"
C_AMBER = "#B45309"
C_AMBER_BG = "#FFFBEB"
C_RED = "#B91C1C"
C_RED_BG = "#FEF2F2"


def _new_page(page_num: int, total_pages: int = 6, section_header: str = ""):
    fig = plt.figure(figsize=(8.5, 11.0), dpi=180)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, 8.5)
    ax.set_ylim(0, 11.0)
    ax.axis("off")
    if page_num > 1:
        ax.plot([0.55, 7.95], [10.48, 10.48], color=C_BORDER, lw=0.8)
        ax.text(0.55, 10.56, "SPINOR-LLG LAB  |  ROUND 3 FINAL HOSTILE-REFEREE SYNTHESIS",
                fontsize=7.3, fontweight="bold", color=C_MUTED, va="bottom")
        ax.text(7.95, 10.56, section_header, fontsize=7.3, fontweight="bold", color=C_BLUE, ha="right", va="bottom")
    # Footer
    ax.plot([0.55, 7.95], [0.52, 0.52], color=C_BORDER, lw=0.7)
    ax.text(0.55, 0.34, "DevaRamadhan/spinor-llg-lab  •  Verified Commits: 2eb10ac → 789c0fb  •  92+ Schema v2.0 Receipts",
            fontsize=6.9, color=C_MUTED, va="center")
    ax.text(7.95, 0.34, f"Page {page_num} of {total_pages}", fontsize=7.2, fontweight="bold", color=C_SLATE, ha="right", va="center")
    return fig, ax


def _section_title(ax, y: float, num: str, title: str):
    ax.add_patch(mpatches.Rectangle((0.55, y - 0.05), 0.06, 0.24, fc=C_BLUE, ec="none"))
    ax.text(0.70, y + 0.07, f"{num}  {title}", fontsize=11.4, fontweight="bold", color=C_NAVY, va="center")
    ax.plot([0.55, 7.95], [y - 0.11, y - 0.11], color="#E2E8F0", lw=0.8)


def _draw_callout(ax, x: float, y_top: float, w: float, title: str, items: list[str],
                  accent: str = C_BLUE, bg: str = C_BLUE_BG, fontsize: float = 7.1,
                  wrap_chars: int = 104, line_step: float = 0.155) -> float:
    """Auto-wrapping callout box that never overflows horizontally or vertically; returns y_bottom."""
    wrapped: list[str] = []
    for item in items:
        sub = textwrap.wrap(item, width=wrap_chars, subsequent_indent="   ")
        wrapped.extend(sub)
    h = 0.36 + len(wrapped) * line_step + 0.10
    ax.add_patch(mpatches.FancyBboxPatch((x, y_top - h), w, h, boxstyle="round,pad=0.04",
                                         fc=bg, ec=accent, lw=0.9))
    ax.add_patch(mpatches.Rectangle((x, y_top - h), 0.06, h, fc=accent, ec="none"))
    ax.text(x + 0.14, y_top - 0.14, title, fontsize=fontsize + 0.7, fontweight="bold", color=accent, va="top")
    curr_y = y_top - 0.34
    for line in wrapped:
        ax.text(x + 0.14, curr_y, line, fontsize=fontsize, color=C_NAVY, va="top")
        curr_y -= line_step
    return y_top - h


def _draw_table(ax, x: float, y_top: float, col_widths: list[float], headers: list[str],
                rows: list[list[str]], row_h: float = 0.24, header_h: float = 0.27,
                fontsize: float = 6.6, highlight_rows: dict[int, str] | None = None) -> float:
    highlight_rows = highlight_rows or {}
    total_w = sum(col_widths)
    ax.add_patch(mpatches.Rectangle((x, y_top - header_h), total_w, header_h, fc=C_NAVY, ec="none"))
    cx = x
    for ci, (cw, h) in enumerate(zip(col_widths, headers)):
        ha = "left" if ci == 0 else "center"
        tx = cx + 0.06 if ci == 0 else cx + cw / 2.0
        ax.text(tx, y_top - header_h / 2.0, h, fontsize=fontsize + 0.1, fontweight="bold",
                color="white", ha=ha, va="center")
        cx += cw
    y = y_top - header_h
    for ri, row in enumerate(rows):
        y -= row_h
        bg = highlight_rows.get(ri, C_BG_SOFT if ri % 2 == 1 else "#FFFFFF")
        ax.add_patch(mpatches.Rectangle((x, y), total_w, row_h, fc=bg, ec="#E2E8F0", lw=0.5))
        cx = x
        is_hi = ri in highlight_rows
        for ci, (cw, val) in enumerate(zip(col_widths, row)):
            ha = "left" if ci == 0 else "center"
            tx = cx + 0.06 if ci == 0 else cx + cw / 2.0
            fw = "bold" if (ci == 0 or is_hi or "★" in val) else "normal"
            col = C_GREEN if "★" in val else C_NAVY
            ax.text(tx, y + row_h / 2.0, val, fontsize=fontsize, fontweight=fw, color=col, ha=ha, va="center")
            cx += cw
    return y


def _embed_image(fig, img_path: str, x: float, y_bottom: float, w: float, h: float,
                 caption: str = "", ax_main=None, caption_chars: int = 112):
    img = mpimg.imread(img_path)
    ih, iw = img.shape[:2]
    aspect = iw / float(ih)
    cap_reserve = 0.34 if caption else 0.0
    avail_h = max(0.5, h - cap_reserve)
    box_aspect = w / float(avail_h)
    if aspect > box_aspect:
        draw_w = w
        draw_h = w / aspect
    else:
        draw_h = avail_h
        draw_w = avail_h * aspect
    dx = x + (w - draw_w) / 2.0
    dy = y_bottom + cap_reserve + (avail_h - draw_h) / 2.0
    ax_img = fig.add_axes([dx / 8.5, dy / 11.0, draw_w / 8.5, draw_h / 11.0])
    ax_img.imshow(img)
    ax_img.axis("off")
    if caption and ax_main is not None:
        wrapped = textwrap.fill(caption, width=caption_chars)
        ax_main.text(x + w / 2.0, dy - 0.08, wrapped, fontsize=7.0, style="italic",
                     color=C_SLATE, ha="center", va="top", linespacing=1.28)


def _draw_paragraph(ax, x: float, y_top: float, text: str, width_chars: int = 104,
                    fontsize: float = 8.1, line_h: float = 0.168, color: str = C_SLATE) -> float:
    lines = textwrap.wrap(text, width=width_chars)
    y = y_top
    for ln in lines:
        ax.text(x, y, ln, fontsize=fontsize, color=color, va="top")
        y -= line_h
    return y


def build_pdf(pdf_path: str, preview_dir: str = ""):
    os.makedirs(os.path.dirname(pdf_path), exist_ok=True)
    if preview_dir:
        os.makedirs(preview_dir, exist_ok=True)

    def _save_page(pdf: PdfPages, fig, page_idx: int):
        pdf.savefig(fig, dpi=180)
        if preview_dir:
            fig.savefig(os.path.join(preview_dir, f"page_{page_idx}.png"), dpi=150)
        plt.close(fig)

    with PdfPages(pdf_path) as pdf:
        # =====================================================================
        # PAGE 1: Cover Banner, KPI Cards, Executive Summary & 4-Sprint Scorecard
        # =====================================================================
        fig, ax = _new_page(1, 6)
        ax.add_patch(mpatches.FancyBboxPatch((0.55, 9.15), 7.40, 1.38, boxstyle="round,pad=0.06",
                                             fc=C_NAVY, ec="none"))
        ax.text(0.78, 10.22, "SPINOR-LLG LAB  •  ARCHIVAL RESEARCH REPORT (ROUND 3)",
                fontsize=8.2, fontweight="bold", color="#60A5FA", va="center")
        ax.text(0.78, 9.83, "Product-Sphere (S²)ᴴ Cayley–LLG Dynamics, 2D D₄ Lattices,",
                fontsize=14.6, fontweight="bold", color="white", va="center")
        ax.text(0.78, 9.52, "and 12.00M DDR5 CarbonBrain v2 Under Hostile-Referee Controls",
                fontsize=13.2, fontweight="bold", color="#E2E8F0", va="center")
        ax.text(0.78, 9.25, "Joint Cloud CPU (Theorist & Referee) + Local RTX 4060 / 32 GB DDR5  |  Sprints 0–3 (Commits 2eb10ac → 789c0fb)",
                fontsize=7.6, color="#94A3B8", va="center")

        kpis = [
            ("12M Zero-Cal W4A4", "1.770 BPB", "−1.502 bpb vs Flat-Delta\n(ΔW16A4 = +0.023, S=2.4)", C_GREEN, C_GREEN_BG),
            ("CarbonBrain v2 (4b)", "1.637 BPB", "Beats pure FP32 Flat-Delta!\nBest factual 1.464 (69.4%)", C_BLUE, C_BLUE_BG),
            ("Non-Abelian S₃ (4×)", "86.3% Acc", "+53.7 pp vs Flat-DeltaNet\n(3-seed 45K parity)", C_GREEN, C_GREEN_BG),
            ("Honest Trade-Offs", "4–8× Slower", "Flat wins FP32 BPB (−0.063)\n& 8×8 Othello Elo is tied", C_AMBER, C_AMBER_BG),
        ]
        cw = 1.76
        gap = 0.12
        for i, (lbl, big, sub, col, bg) in enumerate(kpis):
            kx = 0.55 + i * (cw + gap)
            ax.add_patch(mpatches.FancyBboxPatch((kx, 7.98), cw, 0.98, boxstyle="round,pad=0.04",
                                                 fc=bg, ec=col, lw=0.95))
            ax.text(kx + cw / 2, 8.80, lbl, fontsize=7.6, fontweight="bold", color=col, ha="center", va="center")
            ax.text(kx + cw / 2, 8.51, big, fontsize=13.0, fontweight="bold", color=C_NAVY, ha="center", va="center")
            ax.text(kx + cw / 2, 8.18, sub, fontsize=6.5, color=C_SLATE, ha="center", va="center")

        _section_title(ax, 7.62, "1.", "Executive Summary & Scientific Scope")
        y = _draw_paragraph(
            ax, 0.55, 7.36,
            "Over four coordinated sprints across Cloud CPU and an NVIDIA RTX 4060 (32 GB DDR5), we executed a hostile-referee falsification program testing @cirnosad's core architectural hypothesis: replacing unconstrained flat-Euclidean residual streams with product-sphere (S²)ᴴ Cayley–Landau–Lifshitz–Gilbert (LLG) spin dynamics, SU(2) gauge transport, analytical Ewald/Helmholtz Green's operators, and tiered external DDR5 hash memory (CarbonBrain v2). Every claim was tested at < 0.2% parameter parity against fair modern flat baselines (Flat-Gated-DeltaNet + Pre-RMSNorm, ALiBi/NoPE GPT, D₄-Equivariant Looped CNN, and 2D FNO), producing 92+ validated Schema v2.0 receipts and 27 independently audited GPU checkpoints.",
            width_chars=105, fontsize=8.0, line_h=0.168,
        )
        y = _draw_paragraph(
            ax, 0.55, y - 0.08,
            "The verdict is unambiguous and nuanced. (S²)ᴴ Spinor-LLG is NOT a universal drop-in replacement for Transformers in FP32 throughput or pure-neural FP32 language loss, nor is it uniquely required for compact 8×8 Othello Elo or J1–J2 Star stencils (both replicated by a matched D₄-CNN). However, once paired with our Sprint 3 Upgrades A+B (bounded tanh(g)*tanh(u) exchange + 0-param analytical f0_stripped causal shifts), (S²)ᴴ Spinor-LLG delivers extraordinary, mathematically grounded advantages in four regimes: (1) calibration-free 4-bit W4A4 inference at 12.00M scale (−1.502 bpb over Flat-DeltaNet, surviving even when flat SwiGLU ff_out is held in FP32), (2) CarbonBrain v2 factual recall + 4-bit synergy (1.637 W4A4 beating pure FP32 Flat-DeltaNet 1.641), (3) non-Abelian group tracking (+53.7 pp on S₃) and oscillatory physics (4–5× lower error), and (4) unconditional Lyapunov contraction (λ_L < 0) across 1D and 2D domains.",
            width_chars=105, fontsize=8.0, line_h=0.168,
        )

        _embed_image(
            fig, os.path.join(_FIG_DIR, "round3_grand_synthesis_scorecard.png"),
            x=0.45, y_bottom=0.68, w=7.60, h=3.82,
            caption="Figure 1. Complete four-sprint hostile-referee scorecard across 10 core benchmarks (1D algorithmic, physics, 2D PDE/Othello, and 12.00M Byte-LM + DDR5).",
            ax_main=ax,
        )
        _save_page(pdf, fig, 1)

        # =====================================================================
        # PAGE 2: Sprints 0 & 1 — Formal Theory, O(T) Kernels & Gate-1 Pass
        # =====================================================================
        fig, ax = _new_page(2, 6, "Sprints 0 & 1: Theory, Kernels & Gate-1")
        _section_title(ax, 10.12, "2.", "Sprint 0 Infrastructure & Sprint 1 Formal Theory (LLG ⇔ DeltaNet)")
        y = _draw_paragraph(
            ax, 0.55, 9.86,
            "Sprint 0 removed sequential Python loops by implementing exact chunkwise-parallel WY-form DeltaPolarizability, O(T) chunkwise Ewald scans, and 2-level SU(2) gauge scans on RTX 4060 (Gate 0 PASSED: 6.35× speedup at T=512, 10.17× at T=1024, parity < 1.1e-6 fp32 / 4.96e-14 fp64). Simultaneously, Cloud built fair modern flat-R^D specs (< 0.2% param parity), Schema v2.0 zero-cal quantization auditing, and Leave-One-Out (LOO) Convex Cold Hash fusion eliminating Round 2's Hash Laziness trap.",
            width_chars=105, fontsize=8.0, line_h=0.165,
        )

        y_box = _draw_callout(
            ax, 0.55, y - 0.08, 7.40,
            "Formal Theoretical Results Verified to < 5e-14 in Float64 (cloud_lab/theory_llg_transformer.md)",
            [
                "• Theorem 1 (Tangent-Space Equivalence): Linearizing discrete Cayley-LLG around a north-pole equilibrium s_h = e_3 + ε u_h reduces SU(2)+Hybrid identically to a Complex-Valued Gated DeltaNet (real DeltaNet when γ_h = 0), clarifying the exact rivalry.",
                "• Theorem 2 (Exact Unit-Sphere Crest Wall): Every state s ∈ (S²)ᴴ strictly satisfies S_act(s) = max|s| / RMS(s) ≤ √3 ≈ 1.7321, structurally forbidding residual-stream activation outliers that shatter zero-calibration symmetric 4-bit quantization.",
                "• LOO Convex Fusion: log p_mix = log((1 − w_t) p_neural + w_t p_hash^LOO) with auxiliary neural loss (η = 0.35) eliminates Hash Laziness.",
            ],
            accent=C_BLUE, bg=C_BLUE_BG, fontsize=7.15, wrap_chars=102, line_step=0.155,
        )

        _section_title(ax, y_box - 0.30, "3.", "Sprint 1 Algorithmic Double Dissociation, Precession Filter & 1.50M Gate-1")
        tbl_s1_headers = ["Sprint 1 Benchmark (4× OOD)", "ALiBi-GPT", "Flat-DeltaNet", "SU2+Ewald", "SU2+Hyb (Over)", "SU2+Hyb (Gated)"]
        tbl_s1_rows = [
            ["Exp 6A: Non-Abelian S₃ (45K, 3-seed)", "23.3 ± 0.0%", "32.6 ± 4.3%", "26.6 ± 0.6%", "81.5 ± 6.8%", "86.3 ± 5.7% ★"],
            ["Exp 6A: 4-Query MQAR (FP32 / W4A4)", "99.8 / 93.0%", "100.0 / 98.6%", "37.6 / 36.4%", "100.0 / 99.8% ★", "100.0 / 99.6%"],
            ["Exp 6C: Modular SO(2) Err (4× / 8×)", "—", "62.7° / 75.1°", "—", "34.1° / 55.2°", "11.7° / 27.9° ★"],
            ["Exp 6C: 2-Body Kepler Orbit MSE (4×)", "—", "0.562", "—", "0.214", "0.132 ★"],
            ["Exp 6B: 1.50M WikiText 4× FP32 BPB", "1.778", "1.743 (best)", "1.813", "1.770", "1.764"],
            ["Exp 6B: 1.50M WikiText 4× W4A4 BPB", "3.483 (+1.71)", "3.542 (+1.80)", "2.439 (+0.63)", "2.260 (+0.49) ★", "2.263 (+0.50)"],
        ]
        y_end = _draw_table(
            ax, 0.55, y_box - 0.54, [2.25, 0.90, 1.07, 0.92, 1.13, 1.13],
            tbl_s1_headers, tbl_s1_rows, row_h=0.24, header_h=0.27, fontsize=6.55,
            highlight_rows={0: C_GREEN_BG, 2: C_GREEN_BG, 5: C_BLUE_BG},
        )
        y = _draw_paragraph(
            ax, 0.55, y_end - 0.12,
            "Gate-1 Turning Point (Cloud Post-Hoc Audit of 1.50M Checkpoints): Although SU(2)+Hybrid beat Flat-DeltaNet by −1.282 bpb in 4-bit W4A4 at 1.50M, Cloud's layer-wise crest audit pinpointed why SU(2) still lost +0.49 bpb: inside the v1 block, unbounded SwiGLU F.silu(g)*u fed out_field with S_act = 27.6–50.5, accounting for nearly all residual activation noise. Additionally, fixed K_train = 4 caused K=8 drift. Fixing both defects became the exact blueprint for Sprint 2 and Sprint 3.",
            width_chars=105, fontsize=7.85, line_h=0.162,
        )

        _embed_image(
            fig, os.path.join(_FIG_DIR, "sprint1_precession_filter.png"),
            x=0.45, y_bottom=0.68, w=7.60, h=y - 0.80,
            caption="Figure 2. Cloud Sprint 1 (Exp 6C) Oscillatory Precession Filter: conservative Larmor precession (γ > 0) beats overdamped flow and Flat-DeltaNet 4–5× on SO(2) phase and Kepler orbits.",
            ax_main=ax,
        )
        _save_page(pdf, fig, 2)

        # =====================================================================
        # PAGE 3: Sprint 2 (Track 2) — 2D D_4 Lattices & Gate-2 Resolution
        # =====================================================================
        fig, ax = _new_page(3, 6, "Sprint 2 (Track 2): 2D PDEs & 8×8 Othello Gate-2")
        _section_title(ax, 10.12, "4.", "Track 2A (2D Astrophysical PDEs) & Track 2B (8×8 Othello, 792f4da)")
        y = _draw_paragraph(
            ax, 0.55, 9.86,
            "Sprint 2 directly tested @cirnosad's 2D spatial claims (J1–J2 Star & Four-Leaf Clover stencils, G_Neum → G_Dir boundary shift upon unburying, and 4K–32K SRAM Othello strength) across Cloud's exact D₄ irrep/Poisson prototype (266e7d2), Local PC's RTX 4060 Track 2A/2B runs (792f4da, 16 receipts + 16 checkpoints), and Cloud's independent zero-GPU audit (21da52d: 16/16 receipts valid, 0.0e+00 exact D₄ equivariance vs. 0.29–0.62 for FNO2D).",
            width_chars=105, fontsize=7.95, line_h=0.164,
        )

        tbl_s2_headers = ["Track 2 Model (792f4da)", "Params (%rd)", "FP32 ID / OOD", "K=16 / dE32", "W4A16 / A4", "W4A4 Receipt", "Boundary / Probe", "λ_L (Rec%)"]
        tbl_s2_rows = [
            ["Poisson: su2_unburied", "23.9K (0.2%)", "0.020 / 0.234", "0.032 (lock) ★", "0.134 / 0.338", "0.296 / 0.347 ★", "G_Dir 0.954, IR 89%", "−0.50 (+86%)"],
            ["Poisson: d4cnn_unburied", "24.0K (0.2%)", "0.020 / 0.062", "0.314 (15.6×!)", "0.237 / 0.417", "0.393 / 0.357", "G_Dir 0.752, IR 72%", "+0.02 (−10%)"],
            ["Wave2D: su2_unburied", "24.0K (0.2%)", "0.039 / 0.50c", "dE32 10.6% ★", "7.55 / 21.34", "46.89 (SwiGLU)", "S_out=7.4 (SwiGLU)", "−0.14 (+42%)"],
            ["Wave2D: d4cnn_unburied", "24.1K (0.2%)", "0.012 / 0.38c", "dE32 11.2%", "17.04 / 21.41", "13.69 (t16)", "S_out=8.7 (expands)", "+0.03 (−14%)"],
            ["Othello: su2_16k_unbur", "15.5K (0.5%)", "50.8% | 80.5%", "53.3% vs CNN", "80.1 / 62.9%", "43.8% (65.6%) ★", "Dir +0.01 | c/c 0.24 ★", "−0.15 (+45%)"],
            ["Othello: d4cnn_16k_unbur", "15.5K (0.5%)", "50.8% | 76.5%", "46.7% vs SU2", "82.0 / 64.1%", "43.2% (62.9%)", "Neu −0.05 | c/c 3.30", "+0.03 (−11%)"],
            ["Othello: su2_6k / cnn_6k", "5.5K (0.8%)", "48.4 / 49.1%", "46.0 / 54.0%", "84.0 / 82.8%", "40.9 / 40.9%", "c/c 0.29 vs 2.39", "−0.16 / +0.02"],
        ]
        y_end = _draw_table(
            ax, 0.55, y - 0.12, [1.34, 0.74, 0.88, 0.84, 0.80, 0.86, 1.16, 0.78],
            tbl_s2_headers, tbl_s2_rows, row_h=0.24, header_h=0.27, fontsize=5.85,
            highlight_rows={0: C_BLUE_BG, 4: C_GREEN_BG},
        )

        y_box = _draw_callout(
            ax, 0.55, y_end - 0.12, 7.40,
            "Gate-2 Objective Resolution (Resolving RESEARCH_PLAN.md Gate 2 Without Spin)",
            [
                "1. Replicated by D₄-CNN: Matched D₄-CNN learned the same J1–J2 Star Mode-0 SVD (r² = 0.593 vs. 0.590), gained 61.0% head-to-head from unburying, statistically tied SU(2) in 200g 0-ply (53.3% 16K; 46.0% 6K) & 35ms search (47.5%, CNN 1.48× faster), and led FP32 Poisson OOD.",
                "2. Uniquely Preserved by (S²)ᴴ Spinor-LLG: Unconditional contraction (λ_L < 0; K=16 locked at 0.032 vs. CNN's 15.6× blow-up to 0.314), absorbing Dirichlet corner boundaries on Othello (corner/center = 0.24 vs. 1.51–3.30 Neumann reflection on EVERY CNN), and 4-bit resilience.",
                "3. Smoking Gun Linking Sprints 2 & 3: All 14 looped Sprint 2 GPU checkpoints ran bounded_gate=False (out_field S_act = 7.4–27.0), causing 2.5–3.0× larger W16A4 error than W4A16 (even on Wave2D, su2_overdamped beat D₄-CNN 2.4× on W4A16: 7.25 vs. 17.04!).",
            ],
            accent=C_AMBER, bg=C_AMBER_BG, fontsize=7.0, wrap_chars=104, line_step=0.152,
        )

        _embed_image(
            fig, os.path.join(_FIG_DIR, "sprint2_gate2_local_audit.png"),
            x=0.45, y_bottom=0.68, w=7.60, h=y_box - 0.80,
            caption="Figure 3. Independent Gate-2 audit of Local PC Sprint 2 (792f4da): (A) K=16 contraction vs. 15.6× D₄-CNN blow-up, (B) Tied Othello Elo vs. absorbing Dirichlet corners, (C) Causal 4-bit out_field bottleneck.",
            ax_main=ax,
        )
        _save_page(pdf, fig, 3)

        # =====================================================================
        # PAGE 4: Cloud Sprint 3 (Exp 8) — Upgrades A+B & Honest 4D S^3 Negative
        # =====================================================================
        fig, ax = _new_page(4, 6, "Cloud Sprint 3 (Exp 8): Upgrades A+B & 4D S³")
        _section_title(ax, 10.12, "5.", "Cloud Sprint 3 (Exp 8): Fixing out_field, f0-Stripping & Testing 4D S³")
        y = _draw_paragraph(
            ax, 0.55, 9.86,
            "To de-risk Local PC's 12.00M scaling run, Cloud ran 10 Schema v2.0 experiments at 45K–160K testing three architectural proposals: Upgrade A (bounded exchange tanh(g)*tanh(u) replacing SwiGLU inside out_field), Upgrade B (0-parameter analytical causal shifts δ_{t-1}, ∇₁, ∇₂ stripping head group 0), and Upgrade C (expanding from 3D S² spins to 4D S³ ≅ SU(2) complex Pauli spinors + complex bra-ket Delta-Rule memory, verified to < 6.3e-15 in float64).",
            width_chars=105, fontsize=7.95, line_h=0.164,
        )

        tbl_s3c_headers = ["Exp 8 Model (160K Byte-LM, T=128)", "Params", "1× / 2× / 4× FP32", "4× W8A8", "ΔW4A16", "ΔW16A4 (Acts)", "4× W4A4 (Δ)", "out_S", "Wall"]
        tbl_s3c_rows = [
            ["su2_hybrid_baseline (SwiGLU)", "160,289", "2.801 / 2.779 / 2.856", "2.857", "+0.040", "+0.1787", "3.074 (+0.219)", "22.37", "341s"],
            ["su2_hybrid_bounded_ex (+Upg. A)", "160,289", "2.810 / 2.783 / 2.867", "2.868", "+0.066", "+0.0197 (9.1×↓)", "2.957 (+0.090)", "3.08", "346s"],
            ["su2_hybrid_f0_stripped (+A+B) ★", "159,954", "2.771 / 2.747 / 2.811 ★", "2.812 ★", "+0.048", "+0.0177 (10.1×↓)", "2.874 (+0.063) ★", "2.84 ★", "334s ★"],
            ["s3_quat_overdamped (4D S³)", "160,543", "2.824 / 2.822 / 2.879", "2.879", "+0.045", "+0.0412", "2.960 (+0.081)", "3.16", "928s"],
        ]
        y_end = _draw_table(
            ax, 0.55, y - 0.12, [1.80, 0.54, 1.12, 0.54, 0.50, 0.86, 0.88, 0.58, 0.58],
            tbl_s3c_headers, tbl_s3c_rows, row_h=0.25, header_h=0.27, fontsize=6.05,
            highlight_rows={2: C_GREEN_BG, 3: C_RED_BG},
        )

        y_box = _draw_callout(
            ax, 0.55, y_end - 0.12, 7.40,
            "Mathematical Diagnosis of Negative Result — The Spin-1/2 Double-Cover (−I) Sign-Flip Trap (4D S³)",
            [
                "• On 45K non-Abelian S₃ (4× OOD), 4D S³ collapsed to 26.0% (Overdamped) and 27.7% (Complex Bra-Ket) vs. 83.5% / 83.3% for 3D S².",
                "• Root Cause: SU(2) is a 2-to-1 double cover of SO(3). Lifting a transposition s ∈ S₃ (s² = e) to u_s = i(n·σ) ∈ SU(2) satisfies u_s² = −I ≠ +I. Under left-multiplication |ψ_t⟩ = u_t|ψ_{t-1}⟩ on S³, repeating a transposition maps |ψ⟩ ↦ −|ψ⟩, landing identical group elements on antipodal ±|ψ⟩ poles that a linear readout cannot separate! By contrast, 3D S² acts via the adjoint representation s_t = u_t s_{t-1} u_t⁻¹ ∈ SO(3), where (−I)s(−I)⁻¹ = +s cancels the sign flip identically!",
                "• Although 4D S³ achieved the best 4-bit Abelian SO(2) phase error (39.0° vs. 62.1–80.1°), its S₃ sign-flip failure, higher Byte-LM BPB, and 2.8× compute cost unambiguously locked 3D (S²)ᴴ + Upgrades A & B as the 12.00M scaling blueprint.",
            ],
            accent=C_RED, bg=C_RED_BG, fontsize=7.0, wrap_chars=104, line_step=0.154,
        )

        _embed_image(
            fig, os.path.join(_FIG_DIR, "sprint3_upgrades_and_s3.png"),
            x=0.45, y_bottom=0.68, w=7.60, h=y_box - 0.80,
            caption="Figure 4. Cloud Sprint 3 (Exp 8): (A) Causal 4-bit drop showing 10.1× lower A4 noise, (B) f0-stripping beating baseline on FP32 and W4A4 with fewer params, (C) 3D S² vs. 4D S³ on S₃ and SO(2).",
            ax_main=ax,
        )
        _save_page(pdf, fig, 4)

        # =====================================================================
        # PAGE 5: Local PC Sprint 3 (12.00M + CarbonBrain v2) & Cloud Audit
        # =====================================================================
        fig, ax = _new_page(5, 6, "Sprint 3 Flagship: 12.00M Scaling & CarbonBrain v2")
        _section_title(ax, 10.12, "6.", "12.00M WikiText-103 Scaling, DDR5 CarbonBrain v2 & Hostile-Referee Audit")
        y = _draw_paragraph(
            ax, 0.55, 9.86,
            "Local PC scaled our exact Sprint 3 blueprint (3D (S²)ᴴ + Upgrades A & B + randomized K ∈ {3..6} + 1.53 GiB Numba DDR5 LOO Convex Cold Hash) to 12.00M parameters (< 0.12% spread across all 4 architectures, 8/8 receipts valid). Cloud independently loaded all four fp16 checkpoints strict=True into pure-PyTorch reference classes and ran a causal SKIP ff_out ablation to test whether flat baselines fail 4-bit solely from SwiGLU or intrinsically from unbounded flat-R^D streams.",
            width_chars=105, fontsize=7.85, line_h=0.162,
        )

        tbl_12m_headers = ["12.00M Model (789c0fb, RTX 4060)", "4× FP32", "8× FP32", "Factual 4× (Top-1)", "4× W4A16", "4× W16A4", "4× W4A4 (Δ)", "Eval tok/s"]
        tbl_12m_rows = [
            ["Pure: alibi_gpt_stacked (12.01M)", "1.689", "1.705", "1.635 (64.4%)", "1.726", "2.574", "2.633 (+0.945)", "207.2k"],
            ["Pure: flat_deltanet_stacked (12.01M)", "1.641", "1.659", "1.583 (65.3%)", "1.673", "3.152", "3.272 (+1.631)", "120.0k"],
            ["Pure: su2_ewald_v2 (+A+B, 12.00M)", "1.753", "1.762", "1.734 (62.5%)", "1.788", "1.768", "1.808 (+0.056)", "54.3k"],
            ["Pure: su2_hybrid_v2 (+A+B, 12.00M) ★", "1.704", "1.723", "1.669 (63.5%)", "1.747", "1.728", "1.770 (+0.065) ★", "25.0k"],
            ["DDR5: alibi_gpt + CarbonBrain v2", "1.672", "1.683", "1.523 (69.7%)", "—", "—", "2.199 (+0.528)", "114.4k"],
            ["DDR5: flat_deltanet + CarbonBrain v2", "1.582", "1.612", "1.503 (69.0%)", "—", "—", "2.075 (+0.494)", "81.4k"],
            ["DDR5: su2_ewald_v2 + CarbonBrain v2", "1.626", "1.653", "1.479 (69.8%)", "—", "—", "1.656 (+0.029)", "52.3k"],
            ["DDR5: su2_hybrid_v2 + CarbonBrain ★", "1.597", "1.625", "1.464 ★ (69.4%)", "—", "—", "1.637 (+0.039) ★", "11.1k"],
        ]
        y_end = _draw_table(
            ax, 0.55, y - 0.12, [2.05, 0.62, 0.62, 1.05, 0.62, 0.62, 1.12, 0.70],
            tbl_12m_headers, tbl_12m_rows, row_h=0.22, header_h=0.26, fontsize=6.05,
            highlight_rows={3: C_BLUE_BG, 7: C_GREEN_BG},
        )

        ax.text(0.55, y_end - 0.10, "Cloud Independent Zero-GPU Audit on WikiText-Register Prose (4×256 B) — Isolating SwiGLU vs. Non-FFN Outliers:",
                fontsize=7.5, fontweight="bold", color=C_NAVY, va="top")
        tbl_aud_headers = ["12.00M Checkpoint (Cloud Ref)", "Prose FP32", "Shak OOD", "ΔW16A4 (ALL)", "ΔW16A4 (noFF)", "W4A4 (ALL)", "W4A4 (noFF)", "Worst Non-FFN S_act"]
        tbl_aud_rows = [
            ["alibi_gpt_stacked", "1.724", "4.582", "+0.645", "+0.122", "2.425", "1.896 (+0.172)", "13.3 (layers.0.proj)"],
            ["flat_deltanet_stacked", "1.674", "4.372", "+1.175", "+0.431", "3.055", "2.223 (+0.549)", "39.2 (layers.2.o_proj)"],
            ["su2_ewald_v2 (12M v2)", "1.791", "4.243 ★", "+0.006", "−0.002", "1.841", "1.841 (+0.050)", "4.6 (in_fuse)"],
            ["su2_hybrid_v2 (12M v2) ★", "1.733", "4.333", "+0.023", "+0.015", "1.802 ★", "1.798 (+0.065) ★", "7.7 (glial.mem_out)"],
        ]
        y_end2 = _draw_table(
            ax, 0.55, y_end - 0.28, [1.68, 0.66, 0.66, 0.78, 0.82, 0.70, 0.90, 1.20],
            tbl_aud_headers, tbl_aud_rows, row_h=0.22, header_h=0.26, fontsize=6.0,
            highlight_rows={1: C_RED_BG, 3: C_GREEN_BG},
        )

        _embed_image(
            fig, os.path.join(_FIG_DIR, "round3_12m_scaling_and_w4a4.png"),
            x=0.45, y_bottom=0.68, w=7.60, h=y_end2 - 0.80,
            caption="Figure 5. 12.00M Flagship Results: (A) 1.5M→12M W4A4 scaling breakthrough, (B) Hostile-referee SKIP ff_out causal proof, (C) CarbonBrain v2 factual & 4-bit victory beating pure FP32 Flat-DeltaNet.",
            ax_main=ax,
        )
        _save_page(pdf, fig, 5)

        # =====================================================================
        # PAGE 6: Deep 12M Physics, Honest Roofline & Round 4 Engineering Roadmap
        # =====================================================================
        fig, ax = _new_page(6, 6, "Deep 12M Physics, Silicon Roofline & Roadmap")
        _section_title(ax, 10.12, "7.", "12.00M Deep Physics Spectroscopy & Honest RTX 4060 Roofline")

        _embed_image(
            fig, os.path.join(_FIG_DIR, "round3_12m_physics_and_roofline.png"),
            x=0.45, y_bottom=6.78, w=7.60, h=3.12,
            caption="Figure 6. (A) Log-scale 12M activation crest hierarchy vs. √3 unit-sphere wall, (B) K=2..12 contraction sweep & 256-head LLG phase portrait (56% underdamped), (C) Honest RTX 4060 4-bit roofline.",
            ax_main=ax,
        )

        _section_title(ax, 6.42, "8.", "Final Verdict on @cirnosad's Program & Round 4 Engineering Frontier")
        y = _draw_paragraph(
            ax, 0.55, 6.18,
            "Deep 12M Physics Findings: Cloud's independent audit uncovered three structural properties at 12.00M scale: (1) Even sparing SwiGLU ff_out, all four Flat-DeltaNet o_proj layers spike to S_act = 29.3–46.9 (vs. 7.7 on SU(2) Hybrid's glial.mem_out), proving the 4-bit advantage is fundamentally geometric; (2) 56.3% (144/256) of SU(2) Hybrid's heads spontaneously operate in the underdamped Larmor precession regime (γ_h > α_h) while global dynamics stay contractive (λ_L = −0.035) and stable to 3× training depth (K=12: 1.872 bpb); and (3) both 12M Spinor-LLG models generalized better zero-shot onto unseen TinyShakespeare dialogue (4.243 / 4.333 vs. Flat-DeltaNet 4.372 and ALiBi-GPT 4.582).",
            width_chars=108, fontsize=7.85, line_h=0.158,
        )

        y_box1 = _draw_callout(
            ax, 0.55, y - 0.12, 7.40,
            "Honest Assessment: What Survived Falsification vs. What Was Qualified",
            [
                "• VALIDATED: (S²)ᴴ Cayley-LLG + Upgrades A+B delivers genuine calibration-free 4-bit W4A4 (+0.056–0.065 bpb at 12M, 25× smaller drop than Flat-DeltaNet), contractive K-tick stability, non-Abelian S₃ (+53.7 pp) & oscillatory physics (4–5×), and zero-laziness DDR5 CarbonBrain v2.",
                "• QUALIFIED / FALSIFIED: 2D Othello Elo & J1–J2 Star SVD are replicated by a matched D₄-CNN; 4D S³ spinors fail non-Abelian S₃ via the spin-1/2 (−I) double-cover sign flip; and in eager PyTorch FP32, ALiBi-GPT (207k) & Flat-DeltaNet (120k) still outrun SU(2) Hybrid (25k tok/s).",
                "• KEY PARETO KNEE: su2_ewald_v2 + DDR5 (1.656 W4A4, +0.029 drop, 52.3k tok/s flat O(T)) already sits on the 4-bit accuracy–throughput frontier!",
            ],
            accent=C_NAVY, bg=C_BG_SOFT, fontsize=7.0, wrap_chars=108, line_step=0.145,
        )

        _draw_callout(
            ax, 0.55, y_box1 - 0.16, 7.40,
            "Round 4 Concrete Engineering Frontier (Turning Geometric Resilience Into Real Silicon Speed)",
            [
                "1. Fused Triton / CUDA W4A4 Cayley-LLG Kernel: Fuse K-tick Cayley rotation, tanh(g)*tanh(u) exchange, and chunkwise WY Delta-Rule into a single SRAM-resident INT4/FP4 Tensor-Core kernel — converting 4-bit outlier immunity into 2–4× real edge/consumer GPU speedup.",
                "2. Hybrid Ewald/Delta Layer Schedule for 50M–100M CarbonBrain v2: Combine 1 Delta-Rule head bank + 3 O(T) Ewald head banks + 8–16 GB DDR5/NVMe LOO suffix tables to capture su2_hybrid_v2's factual quality (1.464 bpb) near su2_ewald_v2's 52k+ tok/s throughput.",
                "3. Bounded-Exchange 2D Scientific PDEs: Re-run Track 2A Wave2D & Poisson with bounded_gate=True (tanh*tanh) to turn SpinorLLG2D's verified 2.4× W4A16 weight advantage and unconditional λ_L < 0 contraction into full 4-bit physical simulation rollouts.",
                "4. Complete Reproducibility: All code, 92+ Schema v2.0 JSON receipts, and 27 audited checkpoints are archived at DevaRamadhan/spinor-llg-lab.",
            ],
            accent=C_GREEN, bg=C_GREEN_BG, fontsize=6.95, wrap_chars=108, line_step=0.145,
        )
        _save_page(pdf, fig, 6)

    print(f"Built archival 6-page PDF -> {pdf_path} ({os.path.getsize(pdf_path) / 1024.0:.1f} KB)")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=str, default=os.path.join(_REPO_ROOT, "reports", "round3_scaling_and_track2.pdf"))
    p.add_argument("--preview_dir", type=str, default="/tmp/round3_pdf_previews")
    p.add_argument("--artifact_dir", type=str, default="")
    args = p.parse_args()

    build_pdf(args.out, preview_dir=args.preview_dir)
    if args.artifact_dir:
        os.makedirs(args.artifact_dir, exist_ok=True)
        dst = os.path.join(args.artifact_dir, os.path.basename(args.out))
        shutil.copy2(args.out, dst)
        print(f"Mirrored PDF -> {dst}")


if __name__ == "__main__":
    main()
