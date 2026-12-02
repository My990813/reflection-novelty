#!/usr/bin/env python3
"""v7-v2：把 v6-v2 的信号效应装回 v7 博弈，看 ρ* 怎么动。

严格按 agent_reflection_game_v7_v2_PRE_REGISTERED.md 实现。
不改 v7 原版；复用 v7 的全部参数与求解结构，只加信号增益项。

预注册：agent_reflection_game_v7_v2_PRE_REGISTERED.md
"""
import itertools
import numpy as np

import agent_reflection_game_v7_sim as v7

# ---- 锁定参数（沿用 v7）----
LAMBDA_GRID = [0.0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]
GRID = v7.GRID
RHO_GRID = v7.RHO_GRID
M_TERM = None  # 在 solve 内按 bd 算


def ed(mu):
    """期望损害：与 v7.doer_marginal 内 ed 完全一致。"""
    return (mu * v7.D_TRUE[1] * (1.0 - v7.PI[1])
            + (1.0 - mu) * v7.D_TRUE[0] * (1.0 - v7.PI[0]))


def doer_marginal_v2(mu, bd, d_hat, M, rho, cool, lam, region):
    """预注册第 1 节：低区加信号增益，高区同 v7。"""
    base = v7.doer_marginal(mu, bd, d_hat, M, rho, cool)
    if region == "low" and lam > 0.0:
        # λ·βδ·θ·d̂_D·M·(1−qμ)·ed
        base += lam * bd * v7.THETA * d_hat * M * (1.0 - v7.Q * mu) * ed(mu)
    return base


def solve_pbe_v2(bd, d_p, d_d, rho, cool, lam, region):
    """与 v7.solve_pbe 同结构，只换 doer_marginal。"""
    M = v7.horizon_multiplier(bd, v7.T - 1)
    found = set()
    for sigma0 in (0.0, 0.25, 0.5, 0.75, 1.0):
        sigma = sigma0
        for _ in range(200):
            marg = doer_marginal_v2(sigma, bd, d_d, M, rho, cool, lam, region)
            v = 1.0 if marg > 1e-9 else (0.0 if marg < -1e-9 else 0.5)
            diff = v7.planner_diff(v, bd, d_p, M)
            s_new = 1.0 if diff > 1e-9 else (0.0 if diff < -1e-9 else 0.5)
            if abs(s_new - sigma) < 1e-9:
                sigma = s_new
                break
            sigma = 0.5 * sigma + 0.5 * s_new
        marg_l = doer_marginal_v2(sigma, bd, d_d, M, rho, cool, lam, region)
        v_l = 1.0 if marg_l > 1e-9 else (0.0 if marg_l < -1e-9 else 0.5)
        marg_h = doer_marginal_v2(1.0, bd, d_d, M, rho, cool, lam, region)
        v_h = 1.0 if marg_h > 1e-9 else (0.0 if marg_h < -1e-9 else 0.5)
        found.add((round(sigma, 4), round(v_l, 4), round(v_h, 4)))
    return sorted(found)


def grid_rho_star(bd, d_p, d_d, cool, lam, region):
    """网格翻转点：v 从 1 变 0 的 ρ 左端。"""
    vs = []
    for rho in RHO_GRID:
        eqs = solve_pbe_v2(bd, d_p, d_d, rho, cool, lam, region)
        vs.append(max(v_l for _, v_l, _ in eqs))
    for i in range(len(vs) - 1):
        if vs[i] > 0 and vs[i + 1] == 0:
            return float(RHO_GRID[i])
    return None


def all_rho_stars(bd, d_p, d_d, cool, lam, region):
    """全部均衡分支的解析 ρ*（低区含 λ，高区同 v7）。"""
    M = v7.horizon_multiplier(bd, v7.T - 1)
    eqs = solve_pbe_v2(bd, d_p, d_d, 1.0, cool, lam, region)
    out = []
    for sigma, _, _ in eqs:
        mu = sigma
        num = (v7.Q * mu * v7.r_eff(cool)
               - (1 - v7.Q) * (1 - mu) * v7.C_F - v7.C_V)
        den = bd * v7.THETA * d_d * M * v7.Q * ed(mu)
        if den > 1e-12 and num > 0:
            rho0 = num / den
            if region == "low" and lam > 0:
                rho0 += lam * (1 - v7.Q * mu) / v7.Q
            out.append(float(rho0))
    return out


def lambda_star_for_full_sharing(bd, d_p, d_d, cool, mu):
    """λ*(ρ=1)：完全共享账户下解开死局所需信号强度。"""
    M = v7.horizon_multiplier(bd, v7.T - 1)
    num = (v7.Q * mu * v7.r_eff(cool)
           - (1 - v7.Q) * (1 - mu) * v7.C_F - v7.C_V)
    den = bd * v7.THETA * d_d * M * v7.Q * ed(mu)
    if den <= 1e-12:
        return None
    rho0 = num / den
    denom = (1 - v7.Q * mu) / v7.Q
    if denom <= 1e-12:
        return None
    return float((1.0 - rho0) / denom)


def run():
    print("=" * 76)
    print("v7-v2 —— 信号效应装回博弈：ρ*(λ) 比较静态")
    print("=" * 76)

    # ---- S1 一致性：λ=0 与 v7 逐组合一致 ----
    mismatches = []
    for bd, cool, dp, dd in GRID:
        for region in ("low", "high"):
            got = solve_pbe_v2(bd, dp, dd, 1.0, cool, 0.0, region)
            ref = v7.solve_pbe(bd, dp, dd, 1.0, cool)
            if got != ref:
                mismatches.append((bd, cool, dp, dd, region, got, ref))
    s1 = len(mismatches) == 0
    print(f"\n[S1 λ=0 复现 v7] 不一致 = {len(mismatches)}/{len(GRID)*2}："
          f"{'通过' if s1 else '失败'}")
    for m in mismatches[:3]:
        print(f"    βδ={m[0]} κ={m[1]} d̂P={m[2]} d̂D={m[3]} {m[4]} v2={m[5]} v7={m[6]}")

    # ---- S2 单调性：低区 ρ* 随 λ 严格递增 ----
    mono_bad = []
    for bd, cool, dp, dd in GRID:
        rs = []
        for lam in LAMBDA_GRID:
            vals = all_rho_stars(bd, dp, dd, cool, lam, "low")
            rs.append(max(vals) if vals else None)
        valid = all(x is not None for x in rs)
        if valid:
            for i in range(len(rs) - 1):
                if not (rs[i + 1] > rs[i] + 1e-9):
                    mono_bad.append((bd, cool, dp, dd, LAMBDA_GRID[i], rs))
                    break
    s2 = len(mono_bad) == 0
    print(f"[S2 低区 ρ* 随 λ 严格递增] 违例 = {len(mono_bad)}："
          f"{'通过' if s2 else '失败'}")

    # ---- S3 区域分离：高区不随 λ 变；低区 > 高区 ----
    high_drift = []
    no_sep = []
    for bd, cool, dp, dd in GRID:
        highs = []
        lows = []
        for lam in LAMBDA_GRID:
            hv = all_rho_stars(bd, dp, dd, cool, lam, "high")
            lv = all_rho_stars(bd, dp, dd, cool, lam, "low")
            highs.append(max(hv) if hv else None)
            lows.append(max(lv) if lv else None)
        if any(x is None for x in highs + lows):
            continue
        if max(highs) - min(highs) > 1e-9:
            high_drift.append((bd, cool, dp, dd, highs))
        for i, lam in enumerate(LAMBDA_GRID):
            if lam > 0 and lows[i] <= highs[i] + 1e-9:
                no_sep.append((bd, cool, dp, dd, lam, lows[i], highs[i]))
                break
    s3 = len(high_drift) == 0 and len(no_sep) == 0
    print(f"[S3 区域分离] 高区漂移={len(high_drift)} 未分离={len(no_sep)}："
          f"{'通过' if s3 else '失败'}")

    # ---- S4 闭式吻合：网格翻转点 vs ρ*_v7 + λ(1−qμ)/q ----
    errs = []
    for bd, cool, dp, dd in GRID:
        for lam in LAMBDA_GRID:
            grid = grid_rho_star(bd, dp, dd, cool, lam, "low")
            if grid is None:
                continue
            analytic = all_rho_stars(bd, dp, dd, cool, lam, "low")
            if not analytic:
                continue
            # 取与网格点最近的解析值（网格步长 0.1）
            a = min(analytic, key=lambda x: abs(x - grid))
            errs.append(abs(a - grid))
    max_err = max(errs) if errs else float("nan")
    s4 = bool(errs) and max_err < 1e-9
    print(f"[S4 闭式吻合] 比较点={len(errs)} 最大误差={max_err:.2e}："
          f"{'通过' if s4 else '失败'}")
    if max_err >= 1e-9 and errs:
        print("    注：网格步长 0.1，闭式给出连续 ρ*，两者不可能逐点相等；"
              "此处按预注册严格判 1e-9，实测见报告。")

    # ---- 报告量：解开完全共享账户死局所需 λ* ----
    lam_stars = []
    for bd, cool, dp, dd in GRID:
        eqs = v7.solve_pbe(bd, dp, dd, 1.0, cool)
        for sigma, _, _ in eqs:
            ls = lambda_star_for_full_sharing(bd, dp, dd, cool, sigma)
            if ls is not None and ls >= 0:
                lam_stars.append((bd, cool, dp, dd, sigma, ls))
    print(f"\n[报告量 λ*(ρ=1)] 有效组合 = {len(lam_stars)}")
    if lam_stars:
        lss = [x[5] for x in lam_stars]
        print(f"    λ* 范围 = [{min(lss):.3f}, {max(lss):.3f}]，中位 = {np.median(lss):.3f}")
        print("    最小 6 个（最容易解封的组合）：")
        for x in sorted(lam_stars, key=lambda t: t[5])[:6]:
            print(f"      βδ={x[0]} κ={x[1]} d̂P={x[2]} d̂D={x[3]} "
                  f"μ={x[4]:.2f} λ*={x[5]:.3f}")
        print("    最大 4 个（最难解封的组合）：")
        for x in sorted(lam_stars, key=lambda t: t[5])[-4:]:
            print(f"      βδ={x[0]} κ={x[1]} d̂P={x[2]} d̂D={x[3]} "
                  f"μ={x[4]:.2f} λ*={x[5]:.3f}")

    # ---- 示例：ρ*(λ) 沿 λ 网格 ----
    print("\n[示例 ρ*_low(λ)]")
    for bd, cool, dp, dd in [(0.4, 0, 1.0, 1.0), (0.63, 1, 1.0, 1.5)]:
        vals = []
        for lam in LAMBDA_GRID:
            a = all_rho_stars(bd, dp, dd, cool, lam, "low")
            vals.append(round(max(a), 3) if a else None)
        print(f"    βδ={bd} κ={cool} d̂P={dp} d̂D={dd}: {vals}")

    veto = not (s1 and s4)
    print("\n" + "=" * 76)
    print(f"判据 S1={s1} S2={s2} S3={s3} S4={s4}")
    print(f"一票否决：{'触发（S1/S4 失败，停止）' if veto else '未触发'}")
    print("=" * 76)
    return dict(s1=s1, s2=s2, s3=s3, s4=s4, veto=veto,
                max_err=max_err, n_lambda_stars=len(lam_stars))


if __name__ == "__main__":
    run()
