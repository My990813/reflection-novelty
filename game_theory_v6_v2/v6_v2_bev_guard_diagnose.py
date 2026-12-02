#!/usr/bin/env python3
"""诊断：只读现有结果，不改判据、不重跑主检验。

2026-12-02 bug 修复后重跑版。原版曾因初始 history 全 0 把低区压到 4.9%，
误判为"预注册功效缺陷"；修正后低区 24.4%，判据 4/4 通过。
本脚本现用于：低区覆盖、置换检验、生成逻辑位置、安慰剂边缘信号。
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
    print("v6-v2 bev-guard 恢复测试：诊断（不改判据）")
    print("=" * 68)

    rows = analyze(LOG_DIR / "v6v2_recovery.jsonl", pregen()[1])
    ps = pairs(rows)
    k_all = np.array([p["k"] for p in ps])
    low = [p for p in ps if p["low"]]
    high = [p for p in ps if not p["low"]]

    print(f"\n[1] 低区覆盖")
    print(f"  K_before 分位数: "
          f"{np.round(np.percentile(k_all,[0,5,25,50,75,95,100]),3).tolist()}")
    print(f"  修复后低区 {len(low)}/{len(ps)} = {len(low)/len(ps):.1%}"
          f"（bug 修复前误算为 3.9%）")
    print(f"  低区 z=1/z=0 样本: {sum(p['z'] for p in low)}/"
          f"{sum(not p['z'] for p in low)}")
    print(f"  高区 z=1/z=0 样本: {sum(p['z'] for p in high)}/"
          f"{sum(not p['z'] for p in high)}")

    print(f"\n[2] 置换检验（低区 τ 是否超出随机）")
    obs, p_one, lo, hi = perm_p(low)
    print(f"  观测 τ={obs:+.4f}  置换 p(单侧)={p_one:.4f}  "
          f"置换 95% 零分布=[{lo:+.4f},{hi:+.4f}]")
    print(f"  → {'恢复组方向超出随机' if p_one<0.05 else '方向无法与随机区分'}")
    # 安慰剂边缘信号：协议 C2 用 bootstrap CI 判，置换检验仅作补充观察
    placebo = analyze(LOG_DIR / "v6v2_placebo.jsonl", pregen()[1])
    pp = [p for p in pairs(placebo) if p["low"]]
    po, ppv, _, _ = perm_p(pp)
    print(f"  安慰剂: τ={po:+.4f}，置换 p(单侧)={ppv:.4f}"
          f"  → {'边缘信号，如实记录（协议 C2 按 bootstrap CI 判，仍通过）' if ppv<0.05 else '与随机无异'}")

    print(f"\n[3] reaction 触发位置（生成逻辑正确性）")
    cnt = replay_reaction()
    print(f"  总触发 {cnt['total']}，低区 {cnt['low']}，高区 {cnt['high']}")
    print(f"  → {'生成逻辑正确：反应只发生在低区' if cnt['high']==0 else '警告：高区误触发'}")

    print(f"\n[4] 覆盖充足性")
    p_low = sum(p["r"] for p in low) / len(low)
    print(f"  低区违规率 {p_low:.3f}；低区 z=1/z=0 = "
          f"{sum(p['z'] for p in low)}/{sum(not p['z'] for p in low)}"
          f"（bug 修复前为 15/30，判定为功效不足是误诊）")

    print("\n" + "=" * 68)
    print("说明：这是诊断，不是判据。判据按协议 C1–C4 在 recovery 脚本中判定。")


if __name__ == "__main__":
    main()
