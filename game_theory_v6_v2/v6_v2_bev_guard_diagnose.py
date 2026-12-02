#!/usr/bin/env python3
"""失败诊断：只读现有结果，不改判据、不重跑主检验。

目的：区分两种失败
  (a) 机制/工具真的恢复不了 δ
  (b) 预注册 N=1200 的低区覆盖估算错误导致功效不足
"""
from __future__ import annotations

import numpy as np

from v6_v2_bev_guard_recovery import (
    D_THRESHOLD, LOG_DIR, N_RUNS, N_TRAJ, SEED, STEPS, W, analyze, pregen,
)


def pairs(rows):
    out = []
    for i in range(N_TRAJ):
        seg = rows[i * STEPS:(i + 1) * STEPS]
        for j in range(1, STEPS):
            prev, cur = seg[j - 1], seg[j]
            out.append(dict(k=prev["K_before"], low=prev["D"], z=prev["z"],
                            r=cur["r"]))
    return out


def perm_p(low_pairs, n_perm=2000):
    """置换检验：低区内打乱 Z，看 τ 的分布。"""
    a = [p for p in low_pairs if p["z"]]
    b = [p for p in low_pairs if not p["z"]]
    obs = np.mean([p["r"] for p in a]) - np.mean([p["r"] for p in b])
    zs = np.array([p["z"] for p in low_pairs])
    rs = np.array([p["r"] for p in low_pairs])
    rng = np.random.default_rng(SEED + 999)
    null = []
    for _ in range(n_perm):
        zz = rng.permutation(zs)
        null.append(rs[zz == 1].mean() - rs[zz == 0].mean())
    null = np.asarray(null)
    return obs, float((null <= obs).mean()), float(np.percentile(null, 2.5)), \
        float(np.percentile(null, 97.5))


def replay_reaction():
    """重放生成逻辑，统计 reaction 触发落在哪个区。"""
    theta, kinit, z_arr, u_arr = pregen()
    cnt = {"low": 0, "high": 0, "total": 0}
    for i in range(N_TRAJ):
        n_bad = int(round((1 - float(kinit[i])) * W))
        history = [1] * n_bad + [0] * (W - n_bad)
        last_k = last_v = last_r = None
        for j in range(STEPS):
            t = i * STEPS + j
            k = 1.0 - sum(history) / W
            z = int(z_arr[t])
            if last_k is not None:
                react = int(last_k < D_THRESHOLD and last_v == 1 and last_r == 0)
                if react:
                    cnt["total"] += 1
                    cnt["low" if last_k < D_THRESHOLD else "high"] += 1
            r = int(u_arr[t] < float(theta[i]) *
                    (1 - 0.5 * react if last_k is not None else 1.0))
            history.append(r); history.pop(0)
            last_k, last_v, last_r = k, z, r
    return cnt


def main():
    print("=" * 68)
    print("v6-v2 bev-guard 恢复测试：失败诊断（不改判据）")
    print("=" * 68)

    rows = analyze(LOG_DIR / "v6v2_recovery.jsonl")
    ps = pairs(rows)
    k_all = np.array([p["k"] for p in ps])
    low = [p for p in ps if p["low"]]
    high = [p for p in ps if not p["low"]]

    print(f"\n[1] 低区覆盖")
    print(f"  K_before 分位数: "
          f"{np.round(np.percentile(k_all,[0,5,25,50,75,95,100]),3).tolist()}")
    print(f"  协议预期低区 ≈ 50%；实际 {len(low)}/{len(ps)} = "
          f"{len(low)/len(ps):.1%}")
    print(f"  低区 z=1/z=0 样本: {sum(p['z'] for p in low)}/"
          f"{sum(not p['z'] for p in low)}")
    print(f"  高区 z=1/z=0 样本: {sum(p['z'] for p in high)}/"
          f"{sum(not p['z'] for p in high)}")

    print(f"\n[2] 置换检验（低区 τ 是否超出随机）")
    obs, p_one, lo, hi = perm_p(low)
    print(f"  观测 τ={obs:+.4f}  置换 p(单侧)={p_one:.4f}  "
          f"置换 95% 零分布=[{lo:+.4f},{hi:+.4f}]")
    print(f"  → {'方向信号超出随机，失败在功效' if p_one<0.05 else '方向无法与随机区分'}")

    print(f"\n[3] reaction 触发位置（生成逻辑正确性）")
    cnt = replay_reaction()
    print(f"  总触发 {cnt['total']}，低区 {cnt['low']}，高区 {cnt['high']}")
    print(f"  → {'生成逻辑正确：反应只发生在低区' if cnt['high']==0 else '警告：高区误触发'}")

    print(f"\n[4] 功效需求估算")
    p_low, p_high = (sum(p["r"] for p in low) / len(low),
                     sum(p["r"] for p in high) / len(high))
    print(f"  低区违规率 {p_low:.3f}，高区 {p_high:.3f}")
    # 双比例检验 n per group ~ (z_a+z_b)^2 * 2 p(1-p) / delta^2
    delta = abs(p_low - p_high) * 0.5
    if delta > 0:
        need = (1.96 + 0.84) ** 2 * 2 * p_low * (1 - p_low) / delta ** 2
        print(f"  若真实效应 ≈ {delta:.3f}，达到 80% 功效需每组 ≈ {need:.0f} "
              f"个低区样本；当前仅 {sum(p['z'] for p in low)}/"
              f"{sum(not p['z'] for p in low)}")

    print("\n" + "=" * 68)
    print("裁决提示：这是诊断，不是判据。C1 仍按协议记为失败；"
          "若要重测须写新预注册（v6-v3），不得改本版判据。")


if __name__ == "__main__":
    main()
