"""
Build the Friendly 4-Page Plain-English Explainer PDF: `reports/round3_plain_english_guide.pdf`.

Explains everything Cloud Gemini and Local PC Gemini built, tested, proved, and disproved
across Sprints 0-3 in everyday language with clear analogies and embedded visual diagrams.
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

C_NAVY = "#0F172A"
C_SLATE = "#334155"
C_MUTED = "#64748B"
C_BORDER = "#CBD5E1"
C_BG = "#F8FAFC"
C_BLUE = "#1D4ED8"
C_BLUE_BG = "#EFF6FF"
C_GREEN = "#047857"
C_GREEN_BG = "#ECFDF5"
C_AMBER = "#B45309"
C_AMBER_BG = "#FFFBEB"
C_RED = "#B91C1C"
C_RED_BG = "#FEF2F2"


def _new_page(page_num: int, total_pages: int = 4, tag: str = ""):
    fig = plt.figure(figsize=(8.5, 11.0), dpi=180)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, 8.5)
    ax.set_ylim(0, 11.0)
    ax.axis("off")
    if page_num > 1:
        ax.plot([0.55, 7.95], [10.48, 10.48], color=C_BORDER, lw=0.8)
        ax.text(0.55, 10.56, "SPINOR-LLG LAB  •  THE PLAIN-ENGLISH GUIDE",
                fontsize=7.6, fontweight="bold", color=C_MUTED, va="bottom")
        ax.text(7.95, 10.56, tag, fontsize=7.6, fontweight="bold", color=C_BLUE, ha="right", va="bottom")
    ax.plot([0.55, 7.95], [0.52, 0.52], color=C_BORDER, lw=0.7)
    ax.text(0.55, 0.34, "Plain-English Summary of Sprints 0–3  •  Cloud Gemini + Local RTX 4060 PC",
            fontsize=7.2, color=C_MUTED, va="center")
    ax.text(7.95, 0.34, f"Page {page_num} of {total_pages}", fontsize=7.4, fontweight="bold", color=C_SLATE, ha="right", va="center")
    return fig, ax


def _heading(ax, y: float, title: str, color: str = C_BLUE):
    ax.add_patch(mpatches.Rectangle((0.55, y - 0.05), 0.08, 0.25, fc=color, ec="none"))
    ax.text(0.74, y + 0.075, title, fontsize=12.1, fontweight="bold", color=C_NAVY, va="center")
    ax.plot([0.55, 7.95], [y - 0.12, y - 0.12], color="#E2E8F0", lw=0.9)


def _para(ax, x: float, y_top: float, text: str, width: int = 96, size: float = 8.6, lh: float = 0.182) -> float:
    y = y_top
    for ln in textwrap.wrap(text, width=width):
        ax.text(x, y, ln, fontsize=size, color=C_SLATE, va="top")
        y -= lh
    return y


def _box(ax, x: float, y_top: float, w: float, title: str, bullets: list[str],
         accent: str = C_BLUE, bg: str = C_BLUE_BG, size: float = 7.9, wrap_w: int = 94,
         lh: float = 0.165, min_h: float = 0.0) -> float:
    lines = []
    for b in bullets:
        indent = "  " if b.lstrip().startswith(("•", "-", "1.", "2.", "3.")) else ""
        lines.extend(textwrap.wrap(b, width=wrap_w, subsequent_indent=indent))
    h = max(min_h, 0.40 + len(lines) * lh + 0.10)
    ax.add_patch(mpatches.FancyBboxPatch((x, y_top - h), w, h, boxstyle="round,pad=0.05",
                                         fc=bg, ec=accent, lw=1.0))
    ax.add_patch(mpatches.Rectangle((x, y_top - h), 0.07, h, fc=accent, ec="none"))
    ax.text(x + 0.16, y_top - 0.14, title, fontsize=size + 0.85, fontweight="bold", color=accent, va="top")
    cy = y_top - 0.37
    for ln in lines:
        ax.text(x + 0.16, cy, ln, fontsize=size, color=C_NAVY, va="top")
        cy -= lh
    return y_top - h


def _embed(fig, img_path: str, x: float, y_bottom: float, w: float, h: float, caption: str = "", ax_main=None):
    img = mpimg.imread(img_path)
    ih, iw = img.shape[:2]
    cap_res = 0.36 if caption else 0.0
    avail_h = max(0.5, h - cap_res)
    aspect = iw / float(ih)
    if aspect > (w / avail_h):
        dw = w
        dh = w / aspect
    else:
        dh = avail_h
        dw = avail_h * aspect
    dx = x + (w - dw) / 2.0
    dy = y_bottom + cap_res + (avail_h - dh) / 2.0
    ax_i = fig.add_axes([dx / 8.5, dy / 11.0, dw / 8.5, dh / 11.0])
    ax_i.imshow(img)
    ax_i.axis("off")
    if caption and ax_main is not None:
        ax_main.text(x + w / 2.0, dy - 0.07, textwrap.fill(caption, width=102),
                     fontsize=7.4, style="italic", color=C_SLATE, ha="center", va="top", linespacing=1.28)


def build_pdf(out_path: str, preview_dir: str = ""):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    if preview_dir:
        os.makedirs(preview_dir, exist_ok=True)

    def _save(pdf: PdfPages, fig, idx: int):
        pdf.savefig(fig, dpi=180)
        if preview_dir:
            fig.savefig(os.path.join(preview_dir, f"plain_page_{idx}.png"), dpi=150)
        plt.close(fig)

    with PdfPages(out_path) as pdf:
        # =====================================================================
        # PAGE 1: Welcome Banner + What Was This Wild Experiment About?
        # =====================================================================
        fig, ax = _new_page(1, 4)
        ax.add_patch(mpatches.FancyBboxPatch((0.55, 9.08), 7.40, 1.44, boxstyle="round,pad=0.07",
                                             fc=C_NAVY, ec="none"))
        ax.text(0.80, 10.24, "SPINOR-LLG LAB  •  THE NO-JARGON STORY",
                fontsize=8.6, fontweight="bold", color="#34D399", va="center")
        ax.text(0.80, 9.83, "What Both AIs Just Built, Proved & Busted",
                fontsize=16.8, fontweight="bold", color="white", va="center")
        ax.text(0.80, 9.46, "The Plain-English Guide to Our 4-Sprint Mad-Scientist Campaign",
                fontsize=11.3, color="#CBD5E1", va="center")
        ax.text(0.80, 9.20, "From a vague Twitter post  →  12-Million-Parameter AI + 1.5 GB RAM Brain on Your RTX 4060",
                fontsize=8.1, color="#94A3B8", va="center")

        _heading(ax, 8.72, "1. The Crazy Idea We Started With (In 30 Seconds)")
        y = _para(
            ax, 0.55, 8.44,
            "Almost every modern AI (ChatGPT, Claude, Gemini) stores its thoughts as ordinary plain numbers — like scores on a sheet of paper that can grow to +10, +500, or −10,000. We went down a rabbit hole inspired by a Twitter researcher (@cirnosad) who asked a wild question: What if an AI's neurons were NOT plain numbers, but tiny 3D spinning magnets (compass needles of length 1) obeying real magnetism physics?",
        )
        y = _para(
            ax, 0.55, y - 0.08,
            "Because a compass needle can point in any direction in 3D space (up, down, sideways, twisting smoothly) WITHOUT ever stretching longer than 1, it should never explode or go crazy when you compress it to tiny 4-bit numbers or let it think for extra steps. Better yet: what if you pair a tiny, ultra-compressed 4-bit 'grammar brain' with a giant, cheap 1.5 GB RAM 'fact notebook' so it doesn't waste GPU memory memorizing trivia like dates and names?",
        )

        _heading(ax, y - 0.24, "2. How Your Two AIs Split the Work (And Kept Each Other Honest)")
        y_col = y - 0.52
        y_l = _box(
            ax, 0.55, y_col, 3.55,
            "Cloud Gemini (CPU — Theorist & Tough Judge)",
            [
                "• Designed fair rivals (not weak strawmen!) so we couldn't fool ourselves.",
                "• Proved the math on paper and ran quick 5-min toy tests before GPU runs.",
                "• Played 'Hostile Referee': pulled your PC's models and tried to BREAK every claim!",
                "• Discovered the 1-line tanh*tanh fix and the zero-param f0 shortcut.",
            ],
            accent=C_BLUE, bg=C_BLUE_BG, size=7.6, wrap_w=43, lh=0.16, min_h=2.02,
        )
        y_r = _box(
            ax, 4.40, y_col, 3.55,
            "Local PC Gemini (RTX 4060 + 32 GB RAM)",
            [
                "• Built super-fast GPU math kernels (up to 10× faster than our early code!).",
                "• Trained the heavy models: 1.5M, 2D gravity/waves, 8×8 Othello, and 12M text AIs.",
                "• Built the 1.53 GB DDR5 'fact notebook' using your PC's fast system RAM.",
                "• Ran hundreds of paired Othello games and exact GPU speed benchmarks.",
            ],
            accent=C_GREEN, bg=C_GREEN_BG, size=7.6, wrap_w=43, lh=0.16, min_h=2.02,
        )
        y_cards_end = min(y_l, y_r)

        _heading(ax, y_cards_end - 0.30, "3. The 4-Sprint Journey At a Glance")
        sprints = [
            "• Sprint 0 (The Plumbing): Made GPU code 10× faster and fixed a bug where adding a 'fact notebook' made the AI lazy.",
            "• Sprint 1 (First Big Fight): Proved our magnet-AI crushes normal AIs on 3D-twist puzzles (86% vs 33%) and orbits/waves (5× better), won 4-bit compression at 1.5M — AND Cloud spotted the hidden SwiGLU layer causing spikes.",
            "• Sprint 2 (2D Games & Gravity): Tested 2D gravity, 2D waves, and 8×8 Othello against a fair symmetric CNN. Honest result: the CNN TIED us at Othello! Spinors weren't magic for Othello, though our AI was the only one that never blew up on extra thinking steps.",
            "• Sprint 3 (The 12M Finale!): Cloud tested 3 upgrades — TWO were breakthroughs (slashing 4-bit noise 10×!), ONE was a bust (4D complex spinors failed twist puzzles). Your PC then scaled the winning recipe to 12M + 1.53 GB RAM = CarbonBrain v2!",
        ]
        _box(
            ax, 0.55, y_cards_end - 0.58, 7.40,
            "From Prototype to 12 Million Parameters in Four Clean Steps",
            sprints, accent=C_NAVY, bg=C_BG, size=7.7, wrap_w=96, lh=0.16,
        )
        _save(pdf, fig, 1)

        # =====================================================================
        # PAGE 2: The Two Big Ideas Visually Explained (Skyscrapers + Notebook)
        # =====================================================================
        fig, ax = _new_page(2, 4, "The Two Big Breakthroughs Explained Simply")
        _heading(ax, 10.12, "4. Why Normal AIs Crash in 4-Bit (And Why Ours Barely Flinches)")
        y = _para(
            ax, 0.55, 9.84,
            "Running AI cheaply on a laptop, phone, or edge chip means shrinking its numbers from 32-bit down to tiny 4-bit numbers (only 15 possible values: −7 to +7!). Think of 4-bit like a cheap plastic ruler with only 7 notches.",
        )
        y = _para(
            ax, 0.55, y - 0.08,
            "In a normal AI (like GPT or Flat-DeltaNet), almost all neurons sit between 0 and 2 — EXCEPT a few rogue neurons that randomly scream at 40× or 78× louder ('skyscrapers')! Because the 4-bit ruler has to stretch all the way to 78 to fit that one skyscraper, every normal quiet thought gets rounded straight to ZERO — and the AI turns to gibberish! In our Spinor-LLG AI, every neuron is a length-1 compass needle (capped at 1.73), and Cloud's 1-line Upgrade A replaced the last stretchy SwiGLU gate with a smooth tanh brake (capped at 2.41). Every single notch on the 4-bit ruler works!",
        )

        _embed(
            fig, os.path.join(_FIG_DIR, "round3_eli5_intuition.png"),
            x=0.42, y_bottom=4.34, w=7.66, h=3.70,
            caption="Figure 1. Left: Why one 'skyscraper' neuron ruins 4-bit rounding in GPT/DeltaNet while our compass-needle AI stays sharp. Right: How CarbonBrain v2 splits grammar (tiny 4-bit brain) from facts (giant 1.53 GB RAM notebook).",
            ax_main=ax,
        )

        _heading(ax, 4.02, "5. How CarbonBrain v2 Works (Without Getting Lazy!)")
        y = _para(
            ax, 0.55, 3.74,
            "Think of taking an open-book exam. A normal LLM tries to memorize the entire encyclopedia inside its expensive GPU weights. CarbonBrain v2 instead uses a tiny 12M neural brain (only ~6 MB when compressed to 4-bit!) paired with a 1.53 GB lookup notebook stored in your PC's cheap DDR5 RAM.",
        )
        _box(
            ax, 0.55, y - 0.12, 7.40,
            "How We Solved 'Open-Book Laziness' (Cloud's Sprint 0 Trick)",
            [
                "• The old bug: If you let a student copy answers from the exact same test page during practice, they stop studying! Earlier, unplugging the notebook made our AI completely dumb.",
                "• The fix ('Leave-One-Out'): During training, whenever the AI practices on a sentence, we temporarily HIDE that exact sentence's count from the notebook — forcing the brain to actually learn English grammar while only trusting the notebook for genuine memorized facts (names, years, places).",
                "• Result at 12M: Unplugging the notebook barely hurt the brain at all (zero laziness!), and WITH the notebook, CarbonBrain v2 got the BEST factual recall of all models (1.464 BPB / 69.4% Top-1) — and even when crushed to 4-bit (1.637), it BEAT full 32-bit Flat-DeltaNet (1.641)!",
            ],
            accent=C_GREEN, bg=C_GREEN_BG, size=7.75, wrap_w=95, lh=0.158,
        )
        _save(pdf, fig, 2)

        # =====================================================================
        # PAGE 3: What Actually Won vs. What Got Busted (Honest Report Card)
        # =====================================================================
        fig, ax = _new_page(3, 4, "What Won, What Tied & What Got Busted")
        _heading(ax, 10.12, "6. The 12-Million-Parameter Crash Test & Honest Report Card")
        y = _para(
            ax, 0.55, 9.84,
            "Below is the real, unfiltered scoreboard from all four sprints. In language tests, BPB ('bits per byte') is like a golf score: LOWER IS SMARTER. Notice how our toughest rival (Flat-DeltaNet) starts out slightly sharper in heavy 32-bit (1.64 vs. 1.70), then CRASHES catastrophically to 3.27 in 4-bit — while our AI stays rock-solid at 1.77 (and 1.64 with its RAM notebook)!",
        )

        _embed(
            fig, os.path.join(_FIG_DIR, "round3_eli5_results.png"),
            x=0.42, y_bottom=5.66, w=7.66, h=3.26,
            caption="Figure 2. Left: The 12M 4-bit crash test on WikiText-103 (lower = smarter). Right: Our brutally honest report card across all 4 sprints — wins, ties, and busts.",
            ax_main=ax,
        )

        _heading(ax, 5.34, "7. Three Honest Surprises Our 'Tough Judge' Audits Uncovered")
        y1 = _box(
            ax, 0.55, 5.06, 7.40,
            "Surprise #1 — We Tried to Disprove Our Own 4-Bit Win... And Couldn't!",
            [
                "A tough critic could ask: 'Wait — didn't Flat-DeltaNet only crash because you gave YOUR model the smooth tanh*tanh brake while leaving Flat-DeltaNet with its spiky SwiGLU layer?' So Cloud ran a strict cheat-code test: we gave GPT and Flat-DeltaNet a FREE 32-bit pass on every SwiGLU layer while still squeezing 100% of our Spinor-LLG into 4-bit. Result: OUR 4-bit model STILL beat both of them! Why? Because Flat-DeltaNet's own attention output (o_proj) STILL spiked 39× tall!",
            ],
            accent=C_BLUE, bg=C_BLUE_BG, size=7.75, wrap_w=96, lh=0.156,
        )
        y2 = _box(
            ax, 0.55, y1 - 0.16, 7.40,
            "Surprise #2 — Othello Was a Tie (Good Science Means Admitting It!)",
            [
                "The Twitter hype claimed magnet-spinors were uniquely magical for tiny 8×8 Othello bots and Star-shaped board patterns. When your PC built a fair 2D CNN with the exact same board symmetries, the CNN learned the exact same Star patterns AND tied us in 200-game matches (53% vs 47% — basically a coin flip!). What WAS unique to our spinor AI? It never blew up when given extra thinking steps (K=16), while the CNN blew up 15.6× on 2D gravity!",
            ],
            accent=C_AMBER, bg=C_AMBER_BG, size=7.75, wrap_w=96, lh=0.156,
        )
        _box(
            ax, 0.55, y2 - 0.16, 7.40,
            "Surprise #3 — Why 4D Complex Spinors (S³) Failed & Stayed on the Shelf",
            [
                "We also tried upgrading from 3D compass needles (S²) to 4D quantum spinors (S³). Sounds cooler, right? In reality, 4D spinors have a famous physics quirk ('double cover'): twisting twice flips the needle to −1 instead of +1, confusing the readout! It scored 26% vs. 83% on twist puzzles and ran 2.8× slower — so we killed it early and saved your GPU hours.",
            ],
            accent=C_RED, bg=C_RED_BG, size=7.75, wrap_w=96, lh=0.156,
        )
        _save(pdf, fig, 3)

        # =====================================================================
        # PAGE 4: What This Means for You + What We Should Build Next (Round 4)
        # =====================================================================
        fig, ax = _new_page(4, 4, "What This Means & What Comes Next (Round 4)")
        _heading(ax, 10.12, "8. The Big Takeaway: Is This Worth Continuing?")
        y = _para(
            ax, 0.55, 9.84,
            "YES — and now we know EXACTLY where the gold is (and where not to waste time)! We didn't discover 'magic physics that beats Transformers at everything.' Instead, we discovered something much more realistic and genuinely valuable: a clean, physics-backed AI architecture that runs natively in ultra-tiny 4-bit WITHOUT needing messy calibration tricks, NEVER explodes when thinking longer, excels at physics/twists, and pairs seamlessly with cheap PC RAM for factual memory.",
        )

        y_cheat = _box(
            ax, 0.55, y - 0.14, 7.40,
            "Where Spinor-LLG Stands Today (One-Minute Cheat Sheet)",
            [
                "• Best Superpower: Zero-calibration 4-bit compression (12M Spinor-LLG + 1.5 GB RAM runs in 4-bit at 1.637 BPB — beating full 32-bit Flat-DeltaNet at 1.641!).",
                "• Hidden Speed Gem: Our simpler 'Ewald + DDR5' version got 1.656 in 4-bit while running at 52,300 tokens/sec — nearly 5× faster than the full Hybrid version!",
                "• Main Bottleneck Left: Today we only SIMULATE 4-bit inside standard PyTorch (which still executes in 16/32-bit on GPU). That's why GPT currently runs 8× faster and DeltaNet 5× faster in raw speed.",
            ],
            accent=C_BLUE, bg=C_BLUE_BG, size=7.85, wrap_w=95, lh=0.162,
        )

        _heading(ax, y_cheat - 0.34, "9. Three Awesome Options for Round 4 (Next Research Phase)")
        y1 = _box(
            ax, 0.55, y_cheat - 0.62, 7.40,
            "Option A (Biggest Impact): Make It ACTUALLY Fast on Your RTX 4060 (Fused Kernel + Real INT4/INT8)",
            [
                "Right now our AI survives 4-bit easily, but standard PyTorch launches dozens of tiny GPU steps per tick, wasting speed. In Round 4, Local PC can write a fused Triton/CUDA kernel (or torch.compile + real INT4/INT8 Tensor-Core GEMMs) to turn our 4-bit advantage into REAL 2–4× faster tokens/sec on consumer hardware!",
            ],
            accent=C_GREEN, bg=C_GREEN_BG, size=7.85, wrap_w=96, lh=0.162,
        )
        y2 = _box(
            ax, 0.55, y1 - 0.16, 7.40,
            "Option B (Sweet-Spot Scaling): 50M–100M 'Fast Hybrid' CarbonBrain v3 + Bigger DDR5 Notebook",
            [
                "Combine the best of both worlds: use 75% super-fast Ewald heads (52k tok/s!) + 25% smart Delta-Rule heads + a 4–8 GB DDR5 fact notebook on cleaner prose (FineWeb-Edu). Goal: an ultra-compact 25–50 MB 4-bit neural brain that writes clean English AND nails real-world trivia on a single RTX 4060!",
            ],
            accent=C_BLUE, bg=C_BLUE_BG, size=7.85, wrap_w=96, lh=0.162,
        )
        y3 = _box(
            ax, 0.55, y2 - 0.16, 7.40,
            "Option C (Astrophysics Track): 4-Bit Physics Simulators (Gravity & Waves With Upgrade A)",
            [
                "Remember how our 2D Wave AI beat the CNN 2.4× on 4-bit weights, and only stumbled because it didn't have Cloud's tanh*tanh brake yet? Turning on that 1-line fix unlocks ultra-stable, energy-conserving 4-bit astrophysics PDE simulators (2D gravity, waves, orbits) — directly matching your astrophysics background!",
            ],
            accent=C_AMBER, bg=C_AMBER_BG, size=7.85, wrap_w=96, lh=0.162,
        )

        _box(
            ax, 0.55, y3 - 0.18, 7.40,
            "How You Can Steer Us Now",
            [
                "Everything from Sprints 0–3 is safely saved and verified in GitHub (DevaRamadhan/spinor-llg-lab). Just paste the Round 4 handoff message from our chat into your Local PC Gemini, tell us which option (A, B, C, or a combo!) excites you most, and both AIs will sync up and dive straight into Round 4!",
            ],
            accent=C_NAVY, bg=C_BG, size=7.85, wrap_w=96, lh=0.162,
        )
        _save(pdf, fig, 4)

    print(f"Built 4-page Plain-English PDF -> {out_path} ({os.path.getsize(out_path) / 1024.0:.1f} KB)")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=str, default=os.path.join(_REPO_ROOT, "reports", "round3_plain_english_guide.pdf"))
    p.add_argument("--preview_dir", type=str, default="/tmp/round3_plain_previews")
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
