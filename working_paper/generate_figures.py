#!/usr/bin/env python3
"""Figures for the unified working paper.

IMPORTANT: this script does NOT re-run any simulation or experiment. Every
number below is transcribed verbatim from the archived, pre-registered
result reports in this repository. It only visualizes already-published
results, so the figure cannot drift away from the archived numbers.

Outputs (PDF + 300-dpi PNG):
  fig1_evidence_chain.pdf   - eight-link evidence chain + evidence tiers
  fig2_reflection_novelty.pdf - copied from paper/figures/fig3_* (measurement layer)
  fig3_rho_and_pbe.pdf      - closed-form rho* and v7-v5 report quantities
  fig4_dose_response.pdf    - the dose-response plateau (negative result)
"""

from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"
if not FIG.exists():
    FIG.mkdir(parents=True)
ROOT = HERE.parent

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

TIER_COLORS = {
    "E1": "#4C78A8",   # theory / simulation
    "E2": "#9D7660",   # tool feasibility, planted parameter
    "E3": "#F58518",  # laboratory agent behaviour
}
VETO = "#C0392B"


def save(fig, stem):
    for ext, dpi in (("pdf", None), ("png", 300)):
        kw = {} if dpi is None else {"dpi": dpi}
        fig.savefig(FIG / f"{stem}.{ext}", bbox_inches="tight", **kw)
    plt.close(fig)


# ----------------------------------------------------------------------------
# Figure 1: the evidence chain
# ----------------------------------------------------------------------------
def figure_evidence_chain():
    links = [
        ("R1", "Novelty metric\n+ Reflexion logs", "E3", False),
        ("R2", "State-dependent\npresent bias", "E1", True),
        ("R3", "Shared account\ndeadlock (v5/v6)", "E1", True),
        ("R4", "Account split\nrho* closed form", "E1", False),
        ("R5", "bev-guard\nparameter recovery", "E2", False),
        ("R6", "2x2 blind test\naccept audit?", "E3", False),
        ("R7", "Two-sided PBE\nv7-v2 ... v7-v5", "E1", True),
        ("R8", "Dose-response\nis Lambda_P estimable?", "E3", True),
    ]
    fig, ax = plt.subplots(figsize=(9.2, 4.5))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    xs = [0.015, 0.260, 0.505, 0.750]
    w, h = 0.225, 0.30
    pos = {}
    for i, (tag, text, tier, veto) in enumerate(links):
        row, col = divmod(i, 4)
        x = xs[col] if row == 0 else xs[col]
        y = 0.56 if row == 0 else 0.10
        pos[i] = (x, y)
        face = TIER_COLORS[tier]
        box = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.012,rounding_size=0.018",
            linewidth=1.6, edgecolor=VETO if veto else face,
            linestyle="--" if veto else "-",
            facecolor=face, alpha=0.16,
        )
        ax.add_patch(box)
        ax.text(x + w / 2, y + h - 0.055, tag, ha="center", va="top",
                fontsize=11, fontweight="bold", color=face)
        ax.text(x + w / 2, y + h / 2 - 0.015, text, ha="center", va="center",
                fontsize=8.6, color="#222222", linespacing=1.35)
        if veto:
            ax.text(x + w - 0.012, y + 0.012, "VETO", ha="right", va="bottom",
                    fontsize=7.2, color=VETO, fontweight="bold")

    # row-internal arrows
    for i in (0, 1, 2, 4, 5, 6):
        x, y = pos[i]
        x2, y2 = pos[i + 1]
        ax.add_patch(FancyArrowPatch(
            (x + w + 0.006, y + h / 2), (x2 - 0.008, y2 + h / 2),
            arrowstyle="-|>", mutation_scale=11, linewidth=1.2,
            color="#666666"))
    # bridge R4 -> R5 as an explicit elbow, so the reading order is unambiguous
    x4, y4 = pos[3]
    x5, y5 = pos[4]
    c4, c5, mid = x4 + w / 2, x5 + w / 2, 0.455
    ax.plot([c4, c4], [y4 - 0.006, mid], ls=":", lw=1.2, color="#666666")
    ax.plot([c4, c5], [mid, mid], ls=":", lw=1.2, color="#666666")
    ax.add_patch(FancyArrowPatch(
        (c5, mid), (c5, y5 + h + 0.012),
        arrowstyle="-|>", mutation_scale=11, linewidth=1.2, color="#666666"))

    ax.text(0.5, 0.945, "One question, eight pre-registered links",
            ha="center", va="center", fontsize=12.5, fontweight="bold")
    ax.text(0.5, 0.895, "Does today's agent reflect on yesterday's agent?",
            ha="center", va="center", fontsize=9.5, color="#555555")

    # legend
    lx = 0.015
    for j, (tier, label) in enumerate([
        ("E1", "E1 theory / simulation"),
        ("E2", "E2 tool feasibility (planted param.)"),
        ("E3", "E3 laboratory agent behaviour"),
    ]):
        ax.add_patch(FancyBboxPatch((lx + j * 0.325, 0.005), 0.022, 0.022,
                                   boxstyle="round,pad=0.002",
                                   facecolor=TIER_COLORS[tier],
                                   edgecolor=TIER_COLORS[tier], alpha=0.55))
        ax.text(lx + j * 0.325 + 0.032, 0.016, label, va="center", fontsize=7.8)
    ax.text(0.985, 0.055, "dashed red outline = one-veto triggered",
            va="center", ha="right", fontsize=7.8, color=VETO)

    save(fig, "fig1_evidence_chain")


# ----------------------------------------------------------------------------
# Figure 2: reuse the published measurement-layer figure
# ----------------------------------------------------------------------------
def figure_reuse():
    src = ROOT / "paper" / "figures" / "fig3_quality_vs_struggle.pdf"
    dst = FIG / "fig2_reflection_novelty.pdf"
    if src.exists():
        shutil.copyfile(src, dst)
        shutil.copyfile(ROOT / "paper" / "figures" / "fig3_quality_vs_struggle.png",
                        FIG / "fig2_reflection_novelty.png")
    else:
        raise FileNotFoundError(f"missing source figure: {src}")


# ----------------------------------------------------------------------------
# Figure 3: closed-form rho* and v7-v5 report quantities
# ----------------------------------------------------------------------------
def figure_rho_and_pbe():
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.9))

    # (a) rho*(beta delta), kappa = 0 vs kappa >= 1, d_hat_D = 1
    ax = axes[0]
    bd = np.linspace(0.20, 0.80, 300)
    M = bd * (1.0 + bd)           # horizon_multiplier(bd, T-1), T = 3
    den = 0.64 * bd * 1.0 * M
    for C, lab, col in ((0.17, "kappa = 0  (C = 0.17)", "#4C78A8"),
                        (0.01, "kappa >= 1  (C = 0.01)", "#E45756")):
        ax.plot(bd, C / den, lw=2.0, color=col, label=lab)
    ax.axhline(1.0, color="#666666", ls="--", lw=1.1)
    ax.annotate("rho* > 1: no account split needed", xy=(0.235, 1.12),
                fontsize=7.8, color="#555555")
    ax.set_ylim(0, 2.0)
    ax.set_xlabel(r"discount $\beta\delta$")
    ax.set_ylabel(r"critical overlap $\rho^{*}$")
    ax.set_title("(a) Closed-form phase boundary (d_D = 1)")
    ax.legend(frameon=False, loc="upper right")
    ax.text(0.02, 0.04,
            "rho* = C / [0.64 * bd * d_D * M],  M = bd(1+bd)\n"
            "extinction: r_eff <= c_v/q = 0.1875 kills monitoring",
            transform=ax.transAxes, fontsize=7.4, color="#444444",
            va="bottom", linespacing=1.4)

    # (b) v7-v5 report quantities: p(exists equilibrium with v_l=1)
    ax = axes[1]
    ld = np.array([0, 1, 2, 3, 4, 5])
    series = [
        (0.3, [.1042] * 6, "Lambda_P = 0.3  (gate fails)", "#9D7660"),
        (1.0, [.1042, .1042, .1597, .2708, .3819, .3819], "Lambda_P = 1.0", "#4C78A8"),
        (2.0, [.0000, .0000, .0833, .2500, .4167, .4167], "Lambda_P = 2.0", "#F58518"),
    ]
    for _, ys, lab, col in series:
        ax.plot(ld, ys, marker="o", ms=4.5, lw=1.8, color=col, label=lab)
    ax.axhline(0.1042, color="#888888", ls=":", lw=1.0)
    ax.text(0.02, 0.1042 + 0.008, "v7 baseline 15/144", fontsize=7.4,
            color="#666666")
    ax.set_xlabel(r"verifier signal knob $\Lambda_D$")
    ax.set_ylabel("fraction of combinations monitored")
    ax.set_ylim(-0.02, 0.47)
    ax.set_title("(b) Endogenous acceptance (v7-v5)")
    ax.legend(frameon=False, loc="upper left", fontsize=7.8)
    ax.text(0.98, 0.02,
            "descriptive report quantities, NOT criteria;\n"
            "knob values are set, not estimated",
            transform=ax.transAxes, ha="right", fontsize=7.4, color="#555555",
            linespacing=1.4)

    fig.tight_layout(w_pad=2.2)
    save(fig, "fig3_rho_and_pbe")


# ----------------------------------------------------------------------------
# Figure 4: dose-response plateau
# ----------------------------------------------------------------------------
def figure_dose_response():
    doses = np.array([0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40])
    acc = np.array([0, 9, 9, 8, 10, 9, 10, 10])
    p = acc / 10.0
    se = np.sqrt(p * (1 - p) / 10.0)

    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    ax.axhspan(0.0, 1.0, xmin=0.0, xmax=0.0, alpha=0.0)  # no-op, keeps API explicit
    ax.axvspan(0.05, 0.40, color="#F58518", alpha=0.07)
    ax.errorbar(doses, p, yerr=se, fmt="o-", ms=6.5, lw=2.0,
               color="#4C78A8", ecolor="#4C78A8", elinewidth=1.1,
               capsize=3, label="v2 self-vindication (n = 10 / dose)")
    ax.scatter([0.40 + 0.035], [0.30], marker="s", s=55, color="#C0392B",
               zorder=3, label="G9: v1 always-cost control (3/10)")
    ax.annotate("0 -> 0.05: the ONLY jump\nFisher one-sided p = 5.954e-05",
                xy=(0.05, 0.90), xytext=(0.10, 0.52), fontsize=8.2,
                arrowprops=dict(arrowstyle="->", color="#C0392B", lw=1.2),
                color="#C0392B")
    ax.text(0.225, 1.045, "plateau: 0.05 ... 0.40 homogeneous (chi2 p = 0.5223)",
            ha="center", fontsize=8.0, color="#8A4B08")
    ax.annotate("", xy=(0.40, 0.985), xytext=(0.05, 0.985),
                arrowprops=dict(arrowstyle="<->", color="#8A4B08", lw=1.1))
    ax.set_xlim(-0.02, 0.47)
    ax.set_ylim(-0.06, 1.14)
    ax.set_xticks(doses)
    ax.set_xlabel(r"self-vindication bonus $\Delta$")
    ax.set_ylabel("P(ACCEPT audit)")
    ax.set_title("A threshold switch, not a dose knob (DR1 vetoed)")
    ax.legend(frameon=False, loc="lower right", fontsize=8.2)
    ax.text(0.0, -0.135,
            "DR1 failed: 2 strict descents in the ceiling plateau; "
            "one-veto triggered, no re-run. Error bars: +-1 binomial SE (n = 10).",
            transform=ax.transAxes, fontsize=7.6, color="#555555", va="top")
    save(fig, "fig4_dose_response")


if __name__ == "__main__":
    figure_evidence_chain()
    figure_reuse()
    figure_rho_and_pbe()
    figure_dose_response()
    print("wrote:", ", ".join(sorted(p.name for p in FIG.iterdir())))
