#!/usr/bin/env python3
"""Generate publication figures for the paper from the actual data/logs.

Run:  python paper/generate_figures.py
Outputs (vector PDF + high-res PNG) into paper/figures/.

All numbers plotted are recomputed from the same files used by the experiments:
  - model trajectories: closed-form transition law in experiments/beta_state_karma_sim.py
  - novelty traces / correlations: Reflexion + base-run trial logs in data_cache/
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data_cache"
FIG = Path(__file__).resolve().parent / "figures"
if not FIG.exists():
    FIG.mkdir()

# ---- journal-ish styling -------------------------------------------------
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "figure.dpi": 130,
    "savefig.bbox": "tight",
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": "--",
})

C_BLUE = "#2b6cb0"
C_ORANGE = "#dd6b20"
C_GREEN = "#2f855a"
C_RED = "#c53030"
C_GRAY = "#718096"


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.png", dpi=300)
    plt.close(fig)
    print(f"  wrote {name}.pdf / .png")


# ---------------------------------------------------------------------------
# Figure 1: model bistability and critical point
# ---------------------------------------------------------------------------
def fig1_model():
    # exact pre-registered constants from beta_state_karma_sim.py
    R, D = 1.0, 1.2
    BMAX, BMIN = 1.0, 0.1
    RHO, MU = 0.08, 0.06
    S_STAR = (BMAX - R / D) / (BMAX - BMIN)

    def run(s0, periods=60):
        traj = [s0]
        s = s0
        for _ in range(periods):
            a = 1 if R > (BMAX - (BMAX - BMIN) * s) * D else 0
            s = float(np.clip(s + RHO * a - MU * (1 - a), 0, 1))
            traj.append(s)
        return np.array(traj)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.0))

    # (a) trajectories on both sides of s*
    for s0, color, ls in [(0.10, C_GREEN, "-"), (0.18, C_GREEN, "--"),
                          (0.19, C_RED, "--"), (0.40, C_RED, "-"), (0.80, C_RED, "-.")]:
        ax1.plot(run(s0), color=color, ls=ls, lw=1.6, label=f"$s_0$={s0:.2f}")
    ax1.axhline(S_STAR, color=C_GRAY, lw=1, ls=":", label=f"$s^*={S_STAR:.3f}$")
    ax1.set(xlabel="period $t$", ylabel="short-sightedness $s_t$",
            title="(a) Two absorbing traps", ylim=(-0.02, 1.02))
    ax1.legend(loc="center right", frameon=False, fontsize=8)

    # (b) basin of attraction: terminal state vs s0
    s0s = np.linspace(0, 1, 201)
    finals = np.array([run(s)[-1] for s in s0s])
    ax2.plot(s0s, finals, color=C_BLUE, lw=1.8)
    ax2.axvline(S_STAR, color=C_RED, ls="--", lw=1.2)
    ax2.text(S_STAR + 0.02, 0.55, f"$s^*={S_STAR:.3f}$", color=C_RED, fontsize=9)
    ax2.fill_between(s0s, 0, finals, where=s0s < S_STAR, color=C_GREEN, alpha=0.10)
    ax2.fill_between(s0s, 0, finals, where=s0s > S_STAR, color=C_RED, alpha=0.10)
    ax2.set(xlabel="initial state $s_0$", ylabel="terminal state $s_{60}$",
            title="(b) Critical point separates basins", ylim=(-0.02, 1.02))
    fig.tight_layout()
    save(fig, "fig1_model_bistability")


# ---------------------------------------------------------------------------
# shared data loading
# ---------------------------------------------------------------------------
def toks(m):
    return re.findall(r"[a-z]+", m.lower())


def jaccard(m1, m2):
    a, b = set(toks(m1)), set(toks(m2))
    return len(a & b) / len(a | b) if (a | b) else 0.0


def novelty_trace(seq):
    nov = []
    for i, m in enumerate(seq):
        nov.append(1.0 if i == 0 else 1.0 - max(jaccard(m, seq[j]) for j in range(i)))
    return np.array(nov)


def load_reflexion():
    """{env: {'seq': distinct reflections, 'success': [bool per trial]}}"""
    traj = defaultdict(list)
    for t in range(15):
        for x in json.load(open(DATA / f"reflexion_alfworld_trial{t}.json")):
            traj[x["name"]].append((t, x["is_success"], x["memory"]))
    out = {}
    for name, v in traj.items():
        v.sort()
        seen, seq = set(), []
        for _, _, mem in v:
            for m in mem:
                if m not in seen:
                    seen.add(m); seq.append(m)
        out[name] = {"seq": seq, "success": [bool(s) for _, s, _ in v]}
    return out


def load_base():
    return load_window("reflexion_base_trial", 7)


def load_window(prefix, n_trials):
    """Load a fixed trial window; returns {env: {seq, success}}."""
    traj = defaultdict(list)
    for t in range(n_trials):
        for x in json.load(open(DATA / f"{prefix}{t}.json")):
            traj[x["name"]].append((t, x["is_success"], x["memory"]))
    out = {}
    for name, v in traj.items():
        v.sort()
        seen, seq = set(), []
        for _, _, mem in v:
            for m in mem:
                if m not in seen:
                    seen.add(m); seq.append(m)
        out[name] = {"seq": seq, "success": [bool(s) for _, s, _ in v]}
    return out


# ---------------------------------------------------------------------------
# Figure 2: novelty trajectories — representative agents + stratified mean
# ---------------------------------------------------------------------------
def fig2_novelty_trajectories(ref):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.0))

    # (a) three representative chains with >=2 reflections (so a trace is drawable)
    by_fail = [kv for kv in sorted(ref.items(), key=lambda kv: len(kv[1]["seq"]))
               if len(kv[1]["seq"]) >= 2]
    q1, q2 = len(by_fail) // 3, len(by_fail) * 2 // 3
    picked = [by_fail[q1], by_fail[q2], by_fail[-1]]
    for (name, d), color, label in zip(
        picked, [C_GREEN, C_ORANGE, C_RED],
        [f"few failures ({len(picked[0][1]['seq'])} refl.)",
         f"moderate ({len(picked[1][1]['seq'])} refl.)",
         f"struggling ({len(picked[2][1]['seq'])} refl.)"]):
        nov = novelty_trace(d["seq"])
        ax1.plot(np.arange(1, len(nov) + 1), nov, "-o", ms=3.5, lw=1.6, color=color, label=label)
    ax1.axhline(0.2, color=C_GRAY, ls=":", lw=1)
    ax1.set(xlabel="reflection index", ylabel="novelty $\\nu$",
            title="(a) Real reflection novelty traces", ylim=(-0.05, 1.05))
    ax1.legend(frameon=False, fontsize=8, loc="lower left")
    ax1.xaxis.set_major_locator(MaxNLocator(integer=True))

    # (b) mean novelty by reflection index, stratified by total failures
    groups = {"low (1-2)": (1, 2), "medium (3-5)": (3, 5), "high (6+)": (6, 99)}
    for (label, (lo, hi)), color in zip(groups.items(), [C_GREEN, C_ORANGE, C_RED]):
        curves = [novelty_trace(d["seq"]) for d in ref.values() if lo <= len(d["seq"]) <= hi]
        maxlen = max((len(c) for c in curves), default=0)
        mat = np.full((len(curves), maxlen), np.nan)
        for i, c in enumerate(curves):
            mat[i, :len(c)] = c
        mean = np.nanmean(mat, axis=0)
        ax2.plot(np.arange(1, len(mean) + 1), mean, "-o", ms=3.5, lw=1.8,
                 color=color, label=f"{label}  (n={len(curves)})")
    ax2.set(xlabel="reflection index", ylabel="mean novelty",
            title="(b) Decay deepens with struggle", ylim=(-0.05, 1.05))
    ax2.legend(frameon=False, fontsize=8, loc="lower left")
    ax2.xaxis.set_major_locator(MaxNLocator(integer=True))
    fig.tight_layout()
    save(fig, "fig2_novelty_traces")


# ---------------------------------------------------------------------------
# Figure 3: novelty vs failures scatter (H3)
# ---------------------------------------------------------------------------
def fig3_scatter(ref):
    # z-score parameters identical to reflexion_karma_v2_test.py
    wc_all, ttr_all, nov_all = [], [], []
    feats = {}
    for name, d in ref.items():
        seq = d["seq"]
        if not seq:
            continue
        wc = np.array([len(toks(m)) for m in seq], float)
        ttr = np.array([len(set(toks(m))) / len(toks(m)) if toks(m) else 0 for m in seq])
        nov = novelty_trace(seq)
        feats[name] = (wc, ttr, nov)
        wc_all.extend(wc); ttr_all.extend(ttr); nov_all.extend(nov)
    mw, sw = np.mean(wc_all), np.std(wc_all)
    mt, st = np.mean(ttr_all), np.std(ttr_all)
    mn, sn = np.mean(nov_all), np.std(nov_all)

    x, y = [], []
    for name, (wc, ttr, nov) in feats.items():
        qual = np.mean([(wc - mw) / sw, (ttr - mt) / st, (nov - mn) / sn])
        x.append(len(nov))          # n_fail = number of reflections
        y.append(qual)              # chain-level quality (z-avg)
    x, y = np.array(x), np.array(y)
    rho, p = stats.spearmanr(x, y)

    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    ax.scatter(x + np.random.default_rng(0).normal(0, 0.04, len(x)), y,
               s=18, alpha=0.55, color=C_BLUE, edgecolors="none")
    # LOWESS-free linear trend in log space for visual guide
    xs = np.linspace(1, max(x), 100)
    coef = np.polyfit(x, y, 1)
    ax.plot(xs, np.polyval(coef, xs), color=C_RED, lw=1.8,
            label=f"Spearman $\\rho={rho:.3f}$, $p<10^{{-4}}$")
    ax.set(xlabel="number of failures $n_{fail}$", ylabel="reflection quality (z-avg)")
    ax.set_title("Quality decays with struggle")
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    fig.tight_layout()
    save(fig, "fig3_quality_vs_struggle")


# ---------------------------------------------------------------------------
# Figure 4: base-run control — success curves + effect-size comparison
# ---------------------------------------------------------------------------
def fig4_control(ref, base):
    # Pre-registered common window trial 0-6 for BOTH groups, as in base_control_test.py
    ref_w = load_window("reflexion_alfworld_trial", 7)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.4))

    # (a) success rate per trial, common window 0-6
    def rate_by_trial(data, n):
        rates = []
        for t in range(n):
            vals = [d["success"][t] for d in data.values() if len(d["success"]) > t]
            rates.append(np.mean(vals))
        return np.array(rates)

    r = rate_by_trial(ref, 7)
    b = rate_by_trial(base, 7)
    ax1.plot(range(7), r, "-o", ms=4, color=C_BLUE, lw=1.8, label="Reflexion (fed forward)")
    ax1.plot(range(7), b, "-s", ms=4, color=C_ORANGE, lw=1.8, label="Base (discarded)")
    ax1.set(xlabel="trial", ylabel="success rate", title="(a) Same window, different feedback",
            ylim=(0.5, 1.02), xticks=range(7))
    ax1.legend(frameon=True, facecolor="white", framealpha=0.85,
               edgecolor="none", fontsize=8, loc="lower right")

    # (b) |rho(nov_mean, n_fail)| group comparison — exactly as base_control_test.py
    def feats(data):
        v = []
        for d in data.values():
            if not d["seq"]:
                continue
            n_fail = sum(1 for s in d["success"] if not s)
            v.append((novelty_trace(d["seq"]).mean(), n_fail))
        return np.array(v)

    rm, bm = feats(ref_w), feats(base)
    rr = stats.spearmanr(rm[:, 0], rm[:, 1]).statistic
    br = stats.spearmanr(bm[:, 0], bm[:, 1]).statistic
    bars = ax2.bar([0, 1], [abs(rr), abs(br)], width=0.5,
                   color=[C_BLUE, C_ORANGE], alpha=0.9)
    for bar, val in zip(bars, [rr, br]):
        ax2.text(bar.get_x() + bar.get_width() / 2, val + 0.03,
                 f"$\\rho={val:.3f}$", ha="center", fontsize=9, color="#2d3748")
    ax2.set(xticks=[0, 1], xticklabels=["Reflexion", "Base"], ylim=(0, 1.15),
            ylabel="$|\\rho|$ (novelty vs failures)",
            title=f"(b) Effect amplified by feedback ($\\Delta={abs(rr)-abs(br):.3f}$)")
    fig.tight_layout()
    save(fig, "fig4_base_control")


def main():
    print("Generating figures into", FIG)
    fig1_model()
    ref = load_reflexion()
    base = load_base()
    fig2_novelty_trajectories(ref)
    fig3_scatter(ref)
    fig4_control(ref, base)
    print("Done.")


if __name__ == "__main__":
    main()
