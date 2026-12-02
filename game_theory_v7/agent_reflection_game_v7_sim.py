#!/usr/bin/env python3
"""
v7：拆分共享账户，重叠度 ρ 决定自我监督是否可能。
严格按 agent_reflection_game_v7_PRE_REGISTERED.md 实现。
解析 PBE，网格不动点，无神经网络、无 GA。
"""
import itertools
import numpy as np

# ========== 锁定参数 ==========
B = {0: 1.0, 1: 2.0}
D_TRUE = {0: 0.15, 1: 1.00}
PI = {0: 0.05, 1: 0.20}
Q = 0.80
C_V = 0.15
C_F = 0.50
R = 0.40
THETA = 1.0
K0 = 3.0
T = 3

RHO_GRID = np.round(np.linspace(0, 1, 11), 2)
BETAS = [0.20, 0.40, 0.63, 0.80]
COOLS = [0, 1, 2, 3]
BELIEFS = [0.5, 1.0, 1.5]
GRID = list(itertools.product(BETAS, COOLS, BELIEFS, BELIEFS))


def horizon_multiplier(bd, remaining):
    if remaining <= 0:
        return 0.0
    return bd * (1.0 - bd ** remaining) / (1.0 - bd)


def r_eff(cool):
    return R * (0.5 if cool > 0 else 1.0)


def doer_marginal(mu, bd, d_hat, M, rho, cool):
    """Doer 核验边际收益。ρ 只进反噬项。"""
    ed = (mu * D_TRUE[1] * (1.0 - PI[1])
          + (1.0 - mu) * D_TRUE[0] * (1.0 - PI[0]))
    return (Q * mu * r_eff(cool) - (1.0 - Q) * (1.0 - mu) * C_F - C_V
            - rho * bd * THETA * d_hat * M * Q * ed)


def planner_diff(v, bd, d_hat, M):
    us = []
    for a in (0, 1):
        u = B[a] - bd * THETA * d_hat * M * D_TRUE[a] * (
            PI[a] + (1.0 - PI[a]) * Q * v)
        us.append(u)
    return us[1] - us[0]


def solve_pbe(bd, d_p, d_d, rho, cool):
    """多初值不动点迭代，返回 (sigma_H, v_L, v_H) 集合。"""
    M = horizon_multiplier(bd, T - 1)
    found = set()
    for sigma0 in (0.0, 0.25, 0.5, 0.75, 1.0):
        sigma = sigma0
        for _ in range(200):
            marg = doer_marginal(sigma, bd, d_d, M, rho, cool)
            v = 1.0 if marg > 1e-9 else (0.0 if marg < -1e-9 else 0.5)
            diff = planner_diff(v, bd, d_p, M)
            s_new = 1.0 if diff > 1e-9 else (0.0 if diff < -1e-9 else 0.5)
            if abs(s_new - sigma) < 1e-9:
                sigma = s_new
                break
            sigma = 0.5 * sigma + 0.5 * s_new
        marg_l = doer_marginal(sigma, bd, d_d, M, rho, cool)
        v_l = 1.0 if marg_l > 1e-9 else (0.0 if marg_l < -1e-9 else 0.5)
        marg_h = doer_marginal(1.0, bd, d_d, M, rho, cool)
        v_h = 1.0 if marg_h > 1e-9 else (0.0 if marg_h < -1e-9 else 0.5)
        found.add((round(sigma, 4), round(v_l, 4), round(v_h, 4)))
    return sorted(found)


def critical_rho(bd, d_p, d_d, cool):
    """解析临界 ρ*：使 Doer 在 σ_H 处边际变号。若分母≤0 返回 None。"""
    eqs = solve_pbe(bd, d_p, d_d, 1.0, cool)   # ρ=1 的 σ_H 作为参考信念
    M = horizon_multiplier(bd, T - 1)
    out = []
    for sigma, _, _ in eqs:
        mu = sigma
        num = (Q * mu * r_eff(cool) - (1 - Q) * (1 - mu) * C_F - C_V)
        den = bd * THETA * d_d * M * Q * (
            mu * D_TRUE[1] * (1 - PI[1]) + (1 - mu) * D_TRUE[0] * (1 - PI[0]))
        if den > 1e-12 and num > 0:
            out.append(float(num / den))
    return out


def run():
    print("=" * 76)
    print("v7 —— 拆账户：重叠度 ρ 决定监督是否可能")
    print("=" * 76)

    # ---- D1 ρ=1 复现 v5（逐组合一致） ----
    import agent_reflection_game_v5_sim as v5
    mismatches = []
    for bd, cool, dp, dd in GRID:
        v7_eqs = solve_pbe(bd, dp, dd, 1.0, cool)
        v5_eqs = v5.solve_pbe(bd, dp, dd, v5.C_V, cool)
        if v7_eqs != v5_eqs:
            mismatches.append((bd, cool, dp, dd, v7_eqs, v5_eqs))
    d1 = len(mismatches) == 0
    print(f"\n[D1 ρ=1 复现 v5] 不一致组合数 = {len(mismatches)}/{len(GRID)}："
          f"{'通过' if d1 else '失败'}")
    for m in mismatches[:3]:
        print(f"    βδ={m[0]} κ={m[1]} d̂P={m[2]} d̂D={m[3]}  v7={m[4]} v5={m[5]}")

    # ---- D2 ρ=0 打开死局 ----
    rho0_v = []
    for bd, cool, dp, dd in GRID:
        for sigma, v_l, v_h in solve_pbe(bd, dp, dd, 0.0, cool):
            rho0_v.append(v_l)
    d2 = any(v > 0 for v in rho0_v)
    print(f"[D2 ρ=0 打开死局] v_L>0 的组合数 = {sum(1 for v in rho0_v if v>0)}/{len(rho0_v)}："
          f"{'通过' if d2 else '失败'}")

    # ---- D3 沿 ρ 网格翻转次数 ----
    flip_counts = []
    flip_examples = []
    for bd, cool, dp, dd in GRID:
        vs = []
        for rho in RHO_GRID:
            eqs = solve_pbe(bd, dp, dd, rho, cool)
            vs.append(max(v_l for _, v_l, _ in eqs))
        flips = sum(1 for i in range(len(vs) - 1)
                    if (vs[i] > 0) != (vs[i + 1] > 0))
        flip_counts.append(flips)
        if flips == 1:
            flip_examples.append((bd, cool, dp, dd, rho, vs))
    d3 = any(c == 1 for c in flip_counts)
    print(f"[D3 临界 ρ* 存在且单调] 翻转次数=1 的组合数 = "
          f"{len(flip_examples)}/{len(GRID)}：{'通过' if d3 else '失败'}")
    for bd, cool, dp, dd, rho, vs in flip_examples[:4]:
        print(f"    βδ={bd} κ={cool} d̂P={dp} d̂D={dd}  "
              f"v* 沿 ρ: {[round(v,1) for v in vs]}")

    # ---- D4 ρ* 落在 (0,1)：用网格翻转点，不用解析公式 ----
    def grid_rho_star(bd, cool, dp, dd):
        vs = []
        for rho in RHO_GRID:
            eqs = solve_pbe(bd, dp, dd, rho, cool)
            vs.append(max(v_l for _, v_l, _ in eqs))
        for i in range(len(vs) - 1):
            if vs[i] > 0 and vs[i + 1] == 0:
                return float(RHO_GRID[i])
        return None

    rho_stars = []
    for bd, cool, dp, dd in GRID:
        r = grid_rho_star(bd, cool, dp, dd)
        if r is not None:
            rho_stars.append((bd, cool, dp, dd, r))
    d4 = len(rho_stars) > 0
    print(f"[D4 ρ* 落在 (0,1)] 网格翻转点存在数 = {len(rho_stars)}/{len(GRID)}："
          f"{'通过' if d4 else '失败'}")
    for x in rho_stars[:6]:
        print(f"    βδ={x[0]} κ={x[1]} d̂P={x[2]} d̂D={x[3]}  ρ*={x[4]:.2f}")

    # ---- D5 冷却期方向：用网格 ρ* ----
    d5_rows = []
    for bd in BETAS:
        for dp in BELIEFS:
            for dd in BELIEFS:
                rs = [grid_rho_star(bd, c, dp, dd) for c in COOLS]
                d5_rows.append((bd, dp, dd, rs))
    valid = [r for r in d5_rows if all(x is not None for x in r[3])]
    d5 = all(all(r[3][i] >= r[3][i + 1] - 1e-9 for i in range(3)) for r in valid)
    print(f"[D5 冷却期方向] 有效行={len(valid)} 全部单调不增：{'通过' if d5 else '失败'}")
    for r in valid[:3]:
        print(f"    βδ={r[0]} d̂P={r[1]} d̂D={r[2]}  ρ*(κ=0..3)={r[3]}")

    # ---- 一票否决 ----
    veto = (not d1) or (not d2)
    print("\n" + "=" * 76)
    if veto:
        print("一票否决触发：D1 或 D2 失败 → 按预注册停止，不改设定重试。")
    else:
        print("一票否决未触发。D1/D2 通过，看 D3/D4 决定 novelty。")
    print("=" * 76)
    return {'d1': d1, 'd2': d2, 'd3': d3, 'd4': d4, 'd5': d5, 'veto': veto}


if __name__ == '__main__':
    run()
