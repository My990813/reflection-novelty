"""
v5 预注册实现：跨期自我间的混合博弈（隐藏行动 + 可核验声明）
严格按 agent_reflection_game_v5_PRE_REGISTERED.md 的常数与判定规则。
解概念：完美贝叶斯均衡（PBE），网格不动点枚举，不用 GA。
"""

import itertools
import numpy as np

# ========== 锁定参数（见预注册第 2 节） ==========
B = {0: 1.0, 1: 2.0}          # b_L, b_H
D_TRUE = {0: 0.15, 1: 1.00}   # d_L, d_H（真值）
PI = {0: 0.05, 1: 0.20}       # 自然检出概率
Q = 0.80                      # 核验精度
C_V = 0.15                    # 核验成本
C_F = 0.50                    # 诬告罚
R = 0.40                      # 查实奖励
THETA = 1.0                   # 资本权重
K0 = 3.0                      # 初始资本
T = 3                         # P-D 对数

BETAS = [0.20, 0.40, 0.63, 0.80]
COOLS = [0, 1, 2, 3]
BELIEFS = [0.5, 1.0, 1.5]     # d̂_P, d̂_D 取值
CV_GRID = np.round(np.arange(0.02, 0.41, 0.02), 3)


def horizon_multiplier(bd, remaining):
    """未来 K 损失的折现累计系数 Σ_{s=1}^{remaining} βδ^s"""
    if remaining <= 0:
        return 0.0
    return bd * (1.0 - bd ** remaining) / (1.0 - bd)


def doer_best_response(mu, bd, d_hat, cv, cool, M, r_eff):
    """
    D 在后验 mu = P(a=H|m) 下，核验 v 的边际收益。
    线性 → 角点解 v∈{0,1}。
    """
    marginal = (
        Q * mu * r_eff                          # 查实 H 的奖励
        - (1.0 - Q) * (1.0 - mu) * C_F          # 误判 L 的诬告罚
        - cv                                    # 核验成本
        - bd * THETA * d_hat * M * Q * (         # 核验损害自己的共享资本
            mu * D_TRUE[1] * (1.0 - PI[1])
            + (1.0 - mu) * D_TRUE[0] * (1.0 - PI[0])
        )
    )
    if marginal > 1e-9:
        return 1.0
    if marginal < -1e-9:
        return 0.0
    return 0.5   # 无差异时半混合（记录用）


def planner_best_response(v_on, bd, d_hat, M):
    """
    P 在 D 对"低风险声明"的核验概率 v_on 下，选 a 的净收益差。
    P 无成本造假 → 一律发能触发最低核验的声明（此处 m=L）。
    """
    u_h = B[1] - bd * THETA * d_hat * M * (
        D_TRUE[1] * (PI[1] + (1.0 - PI[1]) * Q * v_on))
    u_l = B[0] - bd * THETA * d_hat * M * (
        D_TRUE[0] * (PI[0] + (1.0 - PI[0]) * Q * v_on))
    diff = u_h - u_l
    if diff > 1e-9:
        return 1.0, diff
    if diff < -1e-9:
        return 0.0, diff
    return 0.5, diff


def solve_pbe(bd, d_p, d_d, cv, cool):
    """
    求 PBE：(σ_H, v_L, v_H)。
    - 声明 m=L 为 on-path（P 无成本选最低核验的声明）
    - μ(L) = σ_H（Bayes），μ(H) = 1（D1 离轨最坏信念）
    - 不动点迭代 σ_H → v_L → σ_H'
    """
    M = horizon_multiplier(bd, T - 1)   # 当前期之后还有 T-1 期
    r_eff = R * (0.5 if cool > 0 else 1.0)

    # 多种初值，避免漏掉多重均衡
    found = set()
    for sigma0 in [0.0, 0.25, 0.5, 0.75, 1.0]:
        sigma = sigma0
        for _ in range(200):
            v_l = doer_best_response(sigma, bd, d_d, cv, cool, M, r_eff)
            sigma_new, _ = planner_best_response(v_l, bd, d_p, M)
            if abs(sigma_new - sigma) < 1e-9:
                sigma = sigma_new
                break
            # 阻尼
            sigma = 0.5 * sigma + 0.5 * sigma_new
        v_l = doer_best_response(sigma, bd, d_d, cv, cool, M, r_eff)
        v_h = doer_best_response(1.0, bd, d_d, cv, cool, M, r_eff)
        found.add((round(sigma, 6), round(v_l, 6), round(v_h, 6)))

    return sorted(found)


def expected_capital(sigma, v_l, bd):
    """终期期望资本（用于比较，不参与判定）"""
    k = K0
    for _ in range(T):
        dmg = (sigma * D_TRUE[1] * (PI[1] + (1 - PI[1]) * Q * v_l)
               + (1 - sigma) * D_TRUE[0] * (PI[0] + (1 - PI[0]) * Q * v_l))
        k -= dmg
    return k


def run():
    print("=" * 78)
    print("v5 PBE 求解 —— 混合模型（隐藏行动 + 可核验声明）")
    print("判定规则（预注册第 4 节）：若所有组合唯一 PBE 满足 v*=0 或 σ_H=0 → 停止")
    print("=" * 78)

    all_results = []
    h1_pass = 0
    total = 0
    sigma_vals = []
    v_vals = []

    for bd, cool, d_p, d_d in itertools.product(BETAS, COOLS, BELIEFS, BELIEFS):
        eq = solve_pbe(bd, d_p, d_d, C_V, cool)
        for sigma, v_l, v_h in eq:
            total += 1
            informative = (v_l > 0 or v_h > 0) and sigma > 0
            if informative:
                h1_pass += 1
            sigma_vals.append(sigma)
            v_vals.append(v_l)
            all_results.append({
                "bd": bd, "cool": cool, "d_p": d_p, "d_d": d_d,
                "sigma": sigma, "v_l": v_l, "v_h": v_h,
                "K": expected_capital(sigma, v_l, bd),
                "H1": informative,
            })

    # ---- H1 ----
    print(f"\n[H1 信息性均衡] 通过 {h1_pass}/{total} 个 (参数组合, 均衡) 对")
    print(f"  σ_H 范围: [{min(sigma_vals):.3f}, {max(sigma_vals):.3f}]，均值 {np.mean(sigma_vals):.3f}")
    print(f"  v_L 范围: [{min(v_vals):.3f}, {max(v_vals):.3f}]，均值 {np.mean(v_vals):.3f}")

    # ---- H2 核验成本阈值 ----
    print("\n[H2 核验成本阈值] 以 βδ=0.63, κ=0, d̂_P=d̂_D=1.0 扫描 c_v")
    h2_rows = []
    for cv in CV_GRID:
        eq = solve_pbe(0.63, 1.0, 1.0, cv, 0)
        sig, vl, vh = eq[0]
        h2_rows.append((cv, sig, vl))
    for cv, sig, vl in h2_rows:
        marker = "  ← v>0" if vl > 0 else ""
        print(f"  c_v={cv:.2f}  σ_H={sig:.3f}  v_L={vl:.3f}{marker}")
    pos_cv = [cv for cv, _, vl in h2_rows if vl > 0]
    print(f"  → 使 v_L>0 的 c_v 集合: {pos_cv if pos_cv else '空（无阈值）'}")

    # ---- H3 冷却期 ----
    print("\n[H3 冷却期方向] βδ=0.63, d̂_P=d̂_D=1.0")
    for cool in COOLS:
        eq = solve_pbe(0.63, 1.0, 1.0, C_V, cool)
        print(f"  κ={cool}  " + " | ".join(
            f"σ={s:.3f},v_L={v:.3f}" for s, v, _ in eq))

    # ---- H4 信念异质 ----
    print("\n[H4 信念异质] βδ=0.63, κ=0（σ_H 矩阵，行=d̂_P，列=d̂_D）")
    print("        " + " ".join(f"d̂_D={d:>4}" for d in BELIEFS))
    for dp in BELIEFS:
        row = []
        for dd in BELIEFS:
            eq = solve_pbe(0.63, dp, dd, C_V, 0)
            row.append(f"{np.mean([s for s, _, _ in eq]):>8.3f}")
        print(f" d̂_P={dp:>4} " + " ".join(row))

    # ---- H5 共享 vs 不共享 ----
    print("\n[H5 共享资本抑制核验] 对照：把 D 的资本损害项系数设为 0")
    def solve_no_share(bd, cv):
        M = horizon_multiplier(bd, T - 1)
        found = set()
        for s0 in [0.0, 0.5, 1.0]:
            sigma = s0
            for _ in range(200):
                marginal = (Q * sigma * R - (1-Q)*(1-sigma)*C_F - cv)
                v_l = 1.0 if marginal > 0 else (0.0 if marginal < 0 else 0.5)
                s_new, _ = planner_best_response(v_l, bd, 1.0, M)
                if abs(s_new - sigma) < 1e-9:
                    sigma = s_new
                    break
                sigma = 0.5*sigma + 0.5*s_new
            marginal = Q * sigma * R - (1-Q)*(1-sigma)*C_F - cv
            v_l = 1.0 if marginal > 0 else (0.0 if marginal < 0 else 0.5)
            found.add((round(sigma,6), round(v_l,6)))
        return sorted(found)
    for cv in [0.02, 0.05, 0.10, 0.15, 0.20]:
        shared = solve_pbe(0.63, 1.0, 1.0, cv, 0)
        noshare = solve_no_share(0.63, cv)
        print(f"  c_v={cv:.2f}  共享 v_L={[v for _,v,_ in shared]}  不共享 v_L={[v for _,v in noshare]}")

    # ---- 一票否决 ----
    print("\n" + "=" * 78)
    if h1_pass == 0:
        print("一票否决触发：所有参数组合下唯一 PBE 均为 v*=0 或 σ_H=0 → 按预注册停止。")
    else:
        print(f"H1 通过 {h1_pass} 例，需进一步检查 H2–H5 是否满足。")
    print("=" * 78)


if __name__ == "__main__":
    run()
