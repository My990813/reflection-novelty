"""Reflexion 双稳态检验 v2 — 修测量工具（连续指标版）。
严格按 reflexion_karma_v2_PRE_REGISTERED.md 实现。
"""
import json
from pathlib import Path
import re
from collections import defaultdict

import numpy as np
from scipy import stats

import os
BASE = os.environ.get("REFLEXION_DATA_DIR", str(Path(__file__).resolve().parent.parent / "data_cache")) + "/"
N_TRIALS = 15
RHO_THRESH = -0.25
P_THRESH = 0.05
H4_SHARE = 0.60
MIN_SHARE = 0.15


def load_env_mems():
    """按 env 拼 15 轮，提取 distinct 反思文本（按首次出现顺序）。"""
    traj = defaultdict(list)
    for t in range(N_TRIALS):
        with open(BASE + f"reflexion_alfworld_trial{t}.json") as f:
            for x in json.load(f):
                traj[x["name"]].append((t, x["is_success"], x["memory"]))
    out = {}
    for name, v in traj.items():
        v.sort(key=lambda r: r[0])
        seen, seq = set(), []
        for _, _, mem in v:
            for m in mem:
                if m not in seen:
                    seen.add(m)
                    seq.append(m)
        out[name] = {"seq": seq, "n_fail": len(seq), "v": v}
    return out


def toks(m):
    return re.findall(r"[a-z]+", m.lower())


def jaccard(m1, m2):
    a, b = set(toks(m1)), set(toks(m2))
    return len(a & b) / len(a | b) if (a | b) else 0.0


def mem_quality(m):
    """单条反思的三个连续指标。"""
    tl = toks(m)
    wc = float(len(tl))
    ttr = len(set(tl)) / len(tl) if tl else 0.0
    return wc, ttr


def extract(env):
    seq = env["seq"]
    if not seq:
        return {"n_fail": 0, "wc": [], "ttr": [], "novelty": [],
                "qual_first": None, "qual_mean": None, "novelty_slope": None}
    # 每条反思的 wc / ttr
    wc_ttr = [mem_quality(m) for m in seq]
    # novelty: 1 - 与前序所有反思的最大 Jaccard；第一条=1.0
    nov = []
    for i, m in enumerate(seq):
        if i == 0:
            nov.append(1.0)
        else:
            nov.append(1.0 - max(jaccard(m, seq[j]) for j in range(i)))
    # z-score 标准化后合成质量分（用全体反思的均值和标准差，在 main 里做）
    return {
        "n_fail": env["n_fail"],
        "wc": [w for w, _ in wc_ttr],
        "ttr": [t for _, t in wc_ttr],
        "novelty": nov,
    }


def spear(a, b):
    r, p = stats.spearmanr(a, b)
    return float(r), float(p)


def main():
    env_data = load_env_mems()
    feats = {name: extract(env) for name, env in env_data.items()}
    n_total = len(feats)

    # 全体反思的 z-score 参数
    all_wc = [w for f in feats.values() for w in f["wc"]] if any(f["wc"] for f in feats.values()) else []
    all_ttr = [t for f in feats.values() for t in f["ttr"]] if any(f["ttr"] for f in feats.values()) else []
    all_nov = [n for f in feats.values() for n in f["novelty"]] if any(f["novelty"] for f in feats.values()) else []
    mu_wc, sd_wc = np.mean(all_wc), np.std(all_wc)
    mu_ttr, sd_ttr = np.mean(all_ttr), np.std(all_ttr)
    mu_nov, sd_nov = np.mean(all_nov), np.std(all_nov)

    def qual(wc, ttr, nov):
        return np.mean([
            (wc - mu_wc) / sd_wc,
            (ttr - mu_ttr) / sd_ttr,
            (nov - mu_nov) / sd_nov,
        ])

    for name, f in feats.items():
        if f["n_fail"] == 0:
            f["qual_first"] = None
            f["qual_mean"] = None
            f["novelty_slope"] = None
            continue
        qs = [qual(w, t, n) for w, t, n in zip(f["wc"], f["ttr"], f["novelty"])]
        f["qual_first"] = qs[0]
        f["qual_mean"] = float(np.mean(qs))
        # novelty 随反思序号的斜率
        xs = np.arange(len(f["novelty"]), dtype=float)
        f["novelty_slope"] = float(np.polyfit(xs, np.array(f["novelty"]), 1)[0]) if len(xs) >= 2 else 0.0

    results = {}
    print(f"env 总数: {n_total}\n")

    # ---- H1 ----
    once = [f for f in feats.values() if f["n_fail"] == 0]
    struggle = [f for f in feats.values() if f["n_fail"] >= 1]
    s1, s2 = len(once) / n_total, len(struggle) / n_total
    h1 = s1 >= MIN_SHARE and s2 >= MIN_SHARE
    results["H1"] = h1
    print(f"H1 双稳态共存: 一次过={len(once)}({s1:.1%}) 挣扎={len(struggle)}({s2:.1%}) → {'通过' if h1 else '失败'}")

    # ---- H2 早期质量预测跳出 (n_fail>=2) ----
    sub2 = [f for f in feats.values() if f["n_fail"] >= 2]
    q2 = [f["qual_first"] for f in sub2]
    n2 = [f["n_fail"] for f in sub2]
    rho2, p2 = spear(q2, n2)
    h2 = rho2 < RHO_THRESH and p2 < P_THRESH
    results["H2"] = h2
    print(f"H2 早期质量预测跳出 (n={len(sub2)}): ρ={rho2:.3f}, p={p2:.4f} → {'通过' if h2 else '失败'}")

    # ---- H3 质量与挣扎负相关 ----
    qs = [f["qual_mean"] for f in struggle]
    ns = [f["n_fail"] for f in struggle]
    rho3, p3 = spear(qs, ns)
    h3 = rho3 < RHO_THRESH
    results["H3"] = h3
    print(f"H3 质量与挣扎负相关 (n={len(struggle)}): ρ={rho3:.3f}, p={p3:.4f} → {'通过' if h3 else '失败'}")

    # ---- H4 路径退化 (n_fail>=4, 至少2条反思) ----
    sub4 = [f for f in feats.values() if f["n_fail"] >= 4]
    neg = sum(1 for f in sub4 if f["novelty_slope"] < 0)
    share = neg / len(sub4) if sub4 else 0.0
    h4 = share > H4_SHARE
    results["H4"] = h4
    print(f"H4 路径退化 (n={len(sub4)}): novelty_slope<0 占比={neg}/{len(sub4)}={share:.1%} → {'通过' if h4 else '失败'}")

    print("\n=== 总判定 ===")
    print(f"{sum(results.values())}/4 通过:", " ".join(f"{k}={'✓' if v else '✗'}" for k, v in results.items()))
    if all(results.values()):
        print("→ 连续指标下真实自反思日志存在与模型一致的信号（探索性）")
    else:
        print("→ 至少一命题失败，按预注册红线如实报告，不再换指标/阈值/子集")

    print("\n=== 诊断（不用于判定）===")
    print(f"qual_first 范围: {min(q2):.2f} ~ {max(q2):.2f}")
    print(f"novelty_slope (n_fail>=4): {[round(f['novelty_slope'],3) for f in sub4]}")


if __name__ == "__main__":
    main()
