"""
Generate clean, accessible conceptual diagrams for the plain-English PDF report:
  1. concept_spinor_llg.png: Standard Transformer vs. Spinor-LLG (compass needles on S^2,
     damping vs. precession, and why values can never blow up).
  2. concept_glial_upgrades.png: Visual guide to the 3 communication media (Abelian Ewald,
     Non-Abelian SU(2) Gauge Twist, Delta Polarizability Notebook) and SU(2)+Hybrid.
"""

from __future__ import annotations
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle

OUT_DIR = "/home/antigravity/spinor-lab/figures"
os.makedirs(OUT_DIR, exist_ok=True)


def make_spinor_concept():
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3), dpi=180)
    fig.patch.set_facecolor("white")

    # ---------------------------------------------------------
    # Panel (a): Standard Transformer (Unbounded Euclidean Space)
    # ---------------------------------------------------------
    ax = axes[0]
    ax.set_xlim(-3.2, 3.2)
    ax.set_ylim(-3.2, 3.2)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("(a) Standard Transformer\nNumbers live in flat space (can explode!)", fontsize=10.5, fontweight="bold", color="#222222", pad=10)

    # Grid lines
    for v in [-2, -1, 0, 1, 2]:
        ax.axhline(v, color="#EAEAEA", lw=0.8, zorder=0)
        ax.axvline(v, color="#EAEAEA", lw=0.8, zorder=0)
    ax.axhline(0, color="#CCCCCC", lw=1.0, zorder=1)
    ax.axvline(0, color="#CCCCCC", lw=1.0, zorder=1)

    # Exploding spiral/drift path
    pts = np.array([
        [0.0, 0.0],
        [0.6, 0.5],
        [1.1, -0.4],
        [1.9, 1.1],
        [2.6, 2.3],
    ])
    ax.plot(pts[:, 0], pts[:, 1], color="#D62728", lw=2.2, linestyle="--", zorder=3)
    for i in range(len(pts) - 1):
        ax.annotate("", xy=pts[i + 1], xytext=pts[i],
                    arrowprops=dict(arrowstyle="->", color="#D62728", lw=2.0), zorder=4)
    ax.scatter(pts[:-1, 0], pts[:-1, 1], s=45, color="#D62728", zorder=5)
    ax.scatter([pts[-1, 0]], [pts[-1, 1]], s=110, color="#D62728", marker="*", zorder=6)

    ax.text(2.45, 2.62, "Outlier spike!\n(S_act = 6.9–10.5)", fontsize=8.3, color="#B22222", ha="center", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.25", fc="#FDECEC", ec="#D62728", lw=0.8))
    ax.text(0.0, -2.85, "Needs LayerNorm / RMSNorm & RoPE\nto keep numbers from drifting away.", fontsize=8.3, color="#555555", ha="center")

    # ---------------------------------------------------------
    # Panel (b): Spinor-LLG (Compass Needles on a Unit Sphere S^2)
    # ---------------------------------------------------------
    ax = axes[1]
    ax.set_xlim(-1.55, 1.55)
    ax.set_ylim(-1.65, 1.55)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("(b) Our Spinor-LLG Model\nEach state is a 3D compass needle (||s|| = 1)", fontsize=10.5, fontweight="bold", color="#1A3A5C", pad=10)

    # Draw sphere outline + equator ellipse
    sphere = Circle((0, 0), 1.05, fc="#EEF5FC", ec="#2B5B84", lw=2.0, zorder=1)
    ax.add_patch(sphere)
    th = np.linspace(0, 2 * np.pi, 200)
    ax.plot(1.05 * np.cos(th), 0.30 * np.sin(th), color="#7FA6C9", lw=1.2, linestyle="--", zorder=2)
    ax.plot(0.30 * np.sin(th), 1.05 * np.cos(th), color="#B8D0E6", lw=1.0, linestyle=":", zorder=2)

    # Effective magnetic field H_eff pointing north-east
    ax.annotate("", xy=(0.15, 1.28), xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", color="#2CA02C", lw=2.8, mutation_scale=16), zorder=6)
    ax.text(0.24, 1.24, "Effective Field\nH_eff (Target)", fontsize=8.5, color="#1E7B1E", fontweight="bold", ha="left", va="center")

    # Current spinor arrow s
    ax.annotate("", xy=(0.82, -0.32), xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", color="#1F77B4", lw=2.8, mutation_scale=16), zorder=6)
    ax.text(1.12, -0.42, "Spin s\n(||s|| = 1)", fontsize=8.5, color="#1A4F7A", fontweight="bold", ha="left", va="center")

    # Spiral trajectory (precession + damping) toward H_eff
    t = np.linspace(0, 1, 120)
    ang = 3.2 * t
    rad = (1 - t) * 0.85
    sx = 0.13 + rad * np.cos(ang - 0.35) * 0.9
    sy = 0.92 * t - 0.30 * (1 - t) + 0.14 * np.sin(ang) * (1 - t)
    ax.plot(sx, sy, color="#F58518", lw=2.2, zorder=5)
    ax.annotate("", xy=(sx[45], sy[45]), xytext=(sx[35], sy[35]),
                arrowprops=dict(arrowstyle="->", color="#F58518", lw=2.0), zorder=6)

    ax.text(-0.95, 0.55, "Gyroscopic\nPrecession (γ)", fontsize=8.0, color="#C85A00", ha="center",
            bbox=dict(boxstyle="round,pad=0.22", fc="#FFF4E6", ec="#F58518", lw=0.8))
    ax.text(-0.85, -0.65, "Friction /\nDamping (α)", fontsize=8.0, color="#1E7B1E", ha="center",
            bbox=dict(boxstyle="round,pad=0.22", fc="#EDF8ED", ec="#2CA02C", lw=0.8))

    ax.text(0.0, -1.48, "Zero LayerNorm! Zero RoPE!\nNumbers are trapped on the sphere (S_act ≤ √3 ≈ 1.73).", fontsize=8.3, color="#2B5B84", ha="center")

    # ---------------------------------------------------------
    # Panel (c): Contracting Attractor (Why Extra Thinking Ticks Work)
    # ---------------------------------------------------------
    ax = axes[2]
    ax.set_xlim(-2.2, 2.2)
    ax.set_ylim(-0.35, 2.65)
    ax.axis("off")
    ax.set_title("(c) Fixed-Point Relaxation\nExtra ticks settle deeper into the answer", fontsize=10.5, fontweight="bold", color="#1E5631", pad=10)

    # Energy well curve
    xs = np.linspace(-1.95, 1.95, 200)
    ys = 0.55 * xs**2 + 0.35
    ax.plot(xs, ys, color="#2E7D32", lw=2.6, zorder=2)
    ax.fill_between(xs, ys, 0.15, color="#E8F5E9", alpha=0.65, zorder=1)

    # Ball rolling down into the bottom
    bx = [-1.55, -0.95, -0.45, 0.0]
    by = [0.55 * v**2 + 0.35 for v in bx]
    colors_b = ["#90CAF9", "#42A5F5", "#1E88E5", "#1B5E20"]
    labels_b = ["k=1", "k=3", "k=6", "k=8+\n(Answer!)"]
    for i, (xv, yv, c, lb) in enumerate(zip(bx, by, colors_b, labels_b)):
        ax.scatter([xv], [yv + 0.08], s=95 if i == 3 else 65, color=c, edgecolor="white", lw=1.2, zorder=5)
        dy = 0.25 if i < 3 else -0.33
        ax.text(xv, yv + dy, lb, fontsize=8.0, ha="center", fontweight="bold" if i == 3 else "normal",
                color="#1B5E20" if i == 3 else "#1A4F7A")

    # Kick recovery arrow
    ax.annotate("Geodesic kick\n(+53.5% recovery!)", xy=(0.15, 0.45), xytext=(1.25, 1.55),
                arrowprops=dict(arrowstyle="->", color="#2E7D32", lw=2.0, connectionstyle="arc3,rad=-0.25"),
                fontsize=8.0, color="#1B5E20", ha="center", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.22", fc="#EDF8ED", ec="#2CA02C", lw=0.8))

    ax.text(0.0, -0.25, "Negative Lyapunov exponent (λ_L < 0):\nPerturbations shrink instead of blowing up.", fontsize=8.3, color="#2E7D32", ha="center")

    plt.tight_layout(w_pad=1.8)
    out = os.path.join(OUT_DIR, "concept_spinor_llg.png")
    plt.savefig(out, dpi=180, bbox_inches="tight")
    plt.close()
    print("Saved", out)


def make_glial_upgrades():
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.3), dpi=180)
    fig.patch.set_facecolor("white")

    # ---------------------------------------------------------
    # Panel (a): Korobochka's Abelian Ewald Field
    # ---------------------------------------------------------
    ax = axes[0]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 7.2)
    ax.axis("off")
    ax.set_title("(a) Korobochka's Ewald Field\nFading echo (Abelian / Content-blind)", fontsize=10.2, fontweight="bold", color="#555555", pad=8)

    # Token boxes
    for i, lbl in enumerate(["t=1", "t=2", "t=3", "t=4", "t=5"]):
        x = 0.65 + i * 1.85
        box = FancyBboxPatch((x, 0.5), 1.2, 0.85, boxstyle="round,pad=0.1", fc="#F0F4F8", ec="#607D8B", lw=1.2)
        ax.add_patch(box)
        ax.text(x + 0.6, 0.92, lbl, ha="center", va="center", fontsize=8.5, fontweight="bold", color="#37474F")

    # Decaying exponential wave cleanly between boxes and callout
    xs = np.linspace(1.25, 8.9, 150)
    ys = 1.85 + 1.85 * np.exp(-0.48 * (xs - 1.25))
    ax.plot(xs, ys, color="#607D8B", lw=2.6)
    ax.fill_between(xs, 1.85, ys, color="#CFD8DC", alpha=0.55)
    ax.text(5.0, 6.45, "Signal simply fades:  e^(−λ·Δt)", ha="center", fontsize=8.8, color="#37474F", fontweight="bold")
    ax.text(5.0, 5.1, "✓ Great for nearby syntax trees\n✗ Cannot track non-Abelian twists (S₃: 24.7%)\n✗ Cannot look up keys by name (MQAR: 34.7%)",
            ha="center", va="center", fontsize=8.0, color="#B22222",
            bbox=dict(boxstyle="round,pad=0.38", fc="#FFF5F5", ec="#E57373", lw=0.9))

    # ---------------------------------------------------------
    # Panel (b): Upgrade #1 — SU(2) Gauge Wilson-Line Twist
    # ---------------------------------------------------------
    ax = axes[1]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 7.2)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("(b) Upgrade #1: SU(2) Gauge Field\nNon-Abelian 3D rotation chain (Wilson line)", fontsize=10.2, fontweight="bold", color="#C85A00", pad=8)

    # Draw 4 perfectly circular mini-spheres connected by rotation arrows
    angles = [0.25, 1.35, 2.55, 4.15]
    centers = [1.3, 3.77, 6.23, 8.7]
    for i, (cx, ang) in enumerate(zip(centers, angles)):
        c = Circle((cx, 2.0), 0.72, fc="#FFF8E1", ec="#F58518", lw=1.7, zorder=2)
        ax.add_patch(c)
        dx, dy = 0.56 * np.cos(ang), 0.56 * np.sin(ang)
        ax.annotate("", xy=(cx + dx, 2.0 + dy), xytext=(cx, 2.0),
                    arrowprops=dict(arrowstyle="-|>", color="#D84315", lw=2.2, mutation_scale=12), zorder=4)
        ax.text(cx, 0.88, f"Step {i+1}", ha="center", fontsize=8.2, color="#5D4037", fontweight="bold")
        if i < 3:
            ax.annotate("", xy=(centers[i + 1] - 0.82, 2.0), xytext=(cx + 0.82, 2.0),
                        arrowprops=dict(arrowstyle="->", color="#F58518", lw=2.0), zorder=3)
            ax.text((cx + centers[i + 1]) / 2, 2.52, f"q_{i+2}", ha="center", fontsize=8.5, fontweight="bold", color="#C85A00")

    ax.text(5.0, 6.45, "Order matters!  q₃ · (q₂ · q₁) ≠ q₁ · (q₂ · q₃)", ha="center", fontsize=8.8, color="#BF360C", fontweight="bold")
    ax.text(5.0, 5.1, "✓ Exact 3D quaternion parallel transport\n✓ 4x S₃ jumps: 24.7% → 84.6% (Hybrid: 91.7%)\n✗ Alone, cannot index key-value pairs",
            ha="center", va="center", fontsize=8.0, color="#5D4037",
            bbox=dict(boxstyle="round,pad=0.38", fc="#FFF8E1", ec="#FFB74D", lw=0.9))

    # ---------------------------------------------------------
    # Panel (c): Upgrade #2 — Delta Polarizability Notebook
    # ---------------------------------------------------------
    ax = axes[2]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 7.2)
    ax.axis("off")
    ax.set_title("(c) Upgrade #2: Delta Polarizability\nFixed-size magnetic notebook (O(1) memory)", fontsize=10.2, fontweight="bold", color="#1A4F7A", pad=8)

    # Write box -> Matrix M -> Query readout
    b_w = FancyBboxPatch((0.35, 1.1), 2.35, 1.85, boxstyle="round,pad=0.12", fc="#E3F2FD", ec="#1976D2", lw=1.3)
    ax.add_patch(b_w)
    ax.text(1.52, 2.02, "Local Dipole\n(Key k, Val v)\nbound first!", ha="center", va="center", fontsize=8.0, color="#0D47A1", fontweight="bold")

    b_m = FancyBboxPatch((3.65, 0.95), 2.7, 2.15, boxstyle="round,pad=0.12", fc="#E8F5E9", ec="#2E7D32", lw=1.8)
    ax.add_patch(b_m)
    ax.text(5.0, 2.02, "Polarizability\nTensor M\n(d_k × 3)\nDelta-Rule", ha="center", va="center", fontsize=8.2, color="#1B5E20", fontweight="bold")

    b_q = FancyBboxPatch((7.3, 1.1), 2.35, 1.85, boxstyle="round,pad=0.12", fc="#EDE7F6", ec="#5E35B1", lw=1.3)
    ax.add_patch(b_q)
    ax.text(8.47, 2.02, "Query q\n100 tokens\nlater → v!", ha="center", va="center", fontsize=8.0, color="#311B92", fontweight="bold")

    ax.annotate("", xy=(3.55, 2.02), xytext=(2.8, 2.02), arrowprops=dict(arrowstyle="-|>", color="#1976D2", lw=2.0))
    ax.annotate("", xy=(7.2, 2.02), xytext=(6.45, 2.02), arrowprops=dict(arrowstyle="-|>", color="#5E35B1", lw=2.0))

    ax.text(5.0, 6.45, "Erases old noise, keeps exact Key → Value", ha="center", fontsize=8.8, color="#0D47A1", fontweight="bold")
    ax.text(5.0, 5.1, "✓ Constant O(1) memory, zero RoPE!\n✓ 4x MQAR jumps: 34.7% → 99.6%\n★ Hybrid (b+c): 91.7% S₃ AND 99.95% MQAR!",
            ha="center", va="center", fontsize=8.0, color="#1A3A5C",
            bbox=dict(boxstyle="round,pad=0.38", fc="#E3F2FD", ec="#64B5F6", lw=0.9))

    plt.tight_layout(w_pad=1.6)
    out = os.path.join(OUT_DIR, "concept_glial_upgrades.png")
    plt.savefig(out, dpi=180, bbox_inches="tight")
    plt.close()
    print("Saved", out)


if __name__ == "__main__":
    make_spinor_concept()
    make_glial_upgrades()
