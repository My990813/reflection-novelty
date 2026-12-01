"""Base-run 对照实验：novelty 效应是反思机制还是任务难度？
严格按 base_control_PRE_REGISTERED.md 实现。共同窗口 trial0-6。
"""
import json
from pathlib import Path
import re
from collections import defaultdict

import numpy as np
from scipy import stats

import os
BASE = os.environ.get("REFLEXION_DATA_DIR", str(Path(__file__).resolve().parent.parent / "data_cache")) + "/"
WINDOW = 7  # trial0-6 共同窗口
RHO_THRESH = -0.25
C3_GAP = 0.15
H4_SHARE = 0.60


def load_group(prefix, n_trials):
    traj = defaultdict(list)
    for t in range(n_trials):
        with open(BASE + f"{prefix}{t}.json") as f:
            for x in json.load(f):
                if t < WINDOW:  # 只用共同窗口
                    traj[x["name"]].append((t, x["is_success"], x["memory"]))
    return traj


def toks(m):
    return re.findall(r"[a-z]+", m.lower())


def jaccard(m1, m2):
    a, b = set(toks(m1)), set(toks(m2))
    return len(a & b) / len(a | b) if (a | b) else 0.0


def extract(traj):
    out = {}
    for name, v in traj.items():
        v.sort(key=lambda r: r[0])
        n_fail = sum(1 for _, s, _ in v if not s)
        seen, seq = set(), []
        for _, _, mem in v:
            for m in mem:
                if m not in seen:
                    seen.add(m)
                    seq.append(m)
        if not seq:
            out[name] = {"n_fail": n_fail, "nov_mean": None, "nov_slope": None, "n_mem": 0}
            continue
        nov = []
        for i, m in enumerate(seq):
            if i == 0:
                nov.append(1.0)
            else:
                nov.append(1.0 - max(jaccard(m, seq[j]) for j in range(i)))
        slope = float(np.polyfit(np.arange(len(nov)), np.array(nov), 1)[0]) if len(nov) >= 2 else 0.0
        out[name] = {
            "n_fail": n_fail,
            "nov_mean": float(np.mean(nov)),
            "nov_slope": slope,
            "n_mem": len(seq),
        }
    return out


def spear(a, b):
    r, p = stats.spearmanr(a, b)
    return float(r), float(p)


def main():
    base_t = load_group("reflexion_base_trial", 7)
    refl_t = load_group("reflexion_alfworld_trial", 15)
    bf = extract(base_t)
    rf = extract(refl_t)

    # C1 sanity: 累计成功率
    b_succ = sum(sum(1 for _, s, _ in v if s) for v in base_t.values())
    r_succ = sum(sum(1 for _, s, _ in v if s) for v in refl_t.values())
    tot = len(base_t) * WINDOW
    c1 = r_succ > b_succ
    print(f"C1 累计成功率(trial0-6): Base={b_succ}/{tot}={b_succ/tot:.1%}  Reflexion={r_succ}/{tot}={r_succ/tot:.1%} → {'通过' if c1 else '失败'}")

    # 共同 env 名对齐
    common = sorted(set(bf) & set(rf))
    print(f"共同 env 数: {len(common)}")

    # 有反思文本的 env（nov_mean 非 None）
    b_with = [bf[e] for e in common if bf[e]["nov_mean"] is not None]
    r_with = [rf[e] for e in common if rf[e]["nov_mean"] is not None]
    print(f"有反思文本的 env: Base={len(b_with)}  Reflexion={len(r_with)}")

    # C2 Reflexion 组 nov_mean vs n_fail
    rn = [f["n_fail"] for f in r_with]
    rnov = [f["nov_mean"] for f in r_with]
    rho_r, p_r = spear(rnov, rn)
    c2 = rho_r < RHO_THRESH
    print(f"\nC2 Reflexion: nov_mean vs n_fail ρ={rho_r:.3f} p={p_r:.4f} → {'通过' if c2 else '失败'}")

    # C3 组间差值（核心混杂检验）
    bn = [f["n_fail"] for f in b_with]
    bnov = [f["nov_mean"] for f in b_with]
    rho_b, p_b = spear(bnov, bn)
    gap = abs(rho_r) - abs(rho_b)
    c3 = gap > C3_GAP
    print(f"C3 Base:        nov_mean vs n_fail ρ={rho_b:.3f} p={p_b:.4f}")
    print(f"   |ρ_Reflexion| - |ρ_Base| = {gap:.3f} (阈值>{C3_GAP}) → {'通过' if c3 else '失败'}")
    if c3:
        print("   → novelty 效应依赖反思机制，任务难度混杂被部分排除")
    else:
        print("   → 混杂未排除：novelty 效应主要反映任务难度，或组间无差异")

    # C4 novelty 退化方向
    b_multi = [f for f in b_with if f["n_mem"] >= 2]
    r_multi = [f for f in r_with if f["n_mem"] >= 2]
    b_neg = sum(1 for f in b_multi if f["nov_slope"] < 0)
    r_neg = sum(1 for f in r_multi if f["nov_slope"] < 0)
    b_share = b_neg / len(b_multi) if b_multi else 0
    r_share = r_neg / len(r_multi) if r_multi else 0
    c4 = b_share > H4_SHARE and r_share > H4_SHARE
    print(f"\nC4 nov_slope<0 占比: Base={b_neg}/{len(b_multi)}={b_share:.1%}  Reflexion={r_neg}/{len(r_multi)}={r_share:.1%} (阈值各>{H4_SHARE:.0%}) → {'通过' if c4 else '失败'}")
    if b_share > H4_SHARE and r_share > H4_SHARE:
        print("   → 两组都退化 = '越反思越重复'是任务难度驱动，与反思机制无关")

    print("\n=== 总判定 ===")
    for k, v in [("C1", c1), ("C2", c2), ("C3", c3), ("C4", c4)]:
        print(f"  {k}={'✓' if v else '✗'}", end="")
    print(f"\n  因果识别: {'初步支持' if (c2 and c3) else '未成立（如实报告）'}")

    # 诊断（不用于判定）
    print("\n=== 诊断 ===")
    print(f"Base n_fail 范围: {min(bn)}~{max(bn)}  Reflexion: {min(rn)}~{max(rn)}")
    print(f"Base nov_mean 均值: {np.mean(bnov):.3f}  Reflexion: {np.mean(rnov):.3f}")


if __name__ == "__main__":
    main()
