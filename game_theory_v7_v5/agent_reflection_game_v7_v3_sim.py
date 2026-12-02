#!/usr/bin/env python3
"""v7-v3：修正 S4 判据 + 回答"均衡里到底查不查"。

严格按 agent_reflection_game_v7_v3_PRE_REGISTERED.md 实现。
不覆盖 v7 / v7-v2；复用 v7-v2 求解器，不新增可 tuning 常数。

与 v7-v2 的两处差别（预注册第 0/2 节）：
  (A) G2：固定同一 μ 与同一均衡分支，对 ρ 二分求 m=0 得 ρ_num（不调用闭式），
      再与闭式 ρ_closed 比 —— 同对象、独立可证伪。
  (B) G3：统计 ρ=1 下均衡里 v_l=1 的组合占比 p(λ)，把"监督是否真的发生"变成主判据。
"""
import numpy as np

import agent_reflection_game_v7_sim as v7
import agent_reflection_game_v7_v2_sim as v2

GRID = v7.GRID
LAMBDA_GRID = v2.LAMBDA_GRID
RHO_GRID = v7.RHO_GRID


def ed(mu):
    return v2.ed(mu)


def closed_rho_star(mu, bd, d_hat, M, cool, lam, region):
    """闭式 ρ*：ρ*_v7(μ) + λ(1−qμ)/q（仅低区、λ>0 时加信号项）。

    与 doer_marginal_v2 的分支条件严格一致。
    """
    num = (v7.Q * mu * v7.r_eff(cool)
           - (1 - v7.Q) * (1 - mu) * v7.C_F - v7.C_V)
    den = bd * v7.THETA * d_hat * M * v7.Q * ed(mu)
    if den <= 1e-12:
        return None
    bonus = lam * (1 - v7.Q * mu) / v7.Q if (region == "low" and lam > 0.0) else 0.0
    return num / den + bonus


def numeric_rho_root(mu, bd, d_hat, M, cool, lam, region, lo=0.0, hi=10.0):
    """独立二分求 m(ρ,μ,λ)=0 的根。**不调用闭式公式**。

    m 对 ρ 严格线性递减（反噬项 −ρ·βδ·θ·d̂_D·M·q·ed）。
    仅当 f(lo)>0>f(hi) 时根落在 [lo,hi]，否则返回 None（与闭式 num>0 的口径对应）。
    """
    def f(rho):
        return v2.doer_marginal_v2(mu, bd, d_hat, M, rho, cool, lam, region)

    flo, fhi = f(lo), f(hi)
    if flo <= 0.0 or fhi >= 0.0:
        return None
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if f(mid) > 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def g2_check():
    """G2：同 μ、同分支下，数值根 vs 闭式。返回 (全部误差, λ=0 子集统计)。"""
    errs, zero_errs = [], []
    for bd, cool, dp, dd in GRID:
        M = v7.horizon_multiplier(bd, v7.T - 1)
        for region in ("low", "high"):
            for lam in LAMBDA_GRID:
                eqs = v2.solve_pbe_v2(bd, dp, dd, 1.0, cool, lam, region)
                for sigma, _, _ in eqs:
                    mu = sigma
                    rn = numeric_rho_root(mu, bd, dd, M, cool, lam, region)
                    rc = closed_rho_star(mu, bd, dd, M, cool, lam, region)
                    if rn is None or rc is None:
                        continue
                    e = abs(rn - rc)
                    errs.append(e)
                    if lam == 0.0:
                        zero_errs.append(e)
    return errs, zero_errs


def supervision_rate(cool_unused=None):
    """G3/G4 主统计：ρ=1 下，给定 (λ, region)，144 组合中
    "存在均衡 v_l=1"（存在口径）与"所有均衡 v_l=1"（严格口径）的组合占比。
    """
    out = {}
    for region in ("low", "high"):
        for lam in LAMBDA_GRID:
            exist, strict = 0, 0
            for bd, cool, dp, dd in GRID:
                eqs = v2.solve_pbe_v2(bd, dp, dd, 1.0, cool, lam, region)
                vls = [v_l for _, v_l, _ in eqs]
                if any(v > 0 for v in vls):
                    exist += 1
                if all(v > 0 for v in vls):
                    strict += 1
            out[(region, lam)] = {
                "exist": exist, "strict": strict,
                "p_exist": exist / len(GRID), "p_strict": strict / len(GRID),
            }
    return out


def run():
    print("=" * 78)
    print("v7-v3 —— 修正 S4 + 均衡里监督是否真的发生")
    print("=" * 78)

    # ---- G1 一致性锚：λ=0 复现 v7 ----
    mismatches = []
    for bd, cool, dp, dd in GRID:
        for region in ("low", "high"):
            got = v2.solve_pbe_v2(bd, dp, dd, 1.0, cool, 0.0, region)
            ref = v7.solve_pbe(bd, dp, dd, 1.0, cool)
            if got != ref:
                mismatches.append((bd, cool, dp, dd, region))
    g1 = len(mismatches) == 0
    print(f"\n[G1 λ=0 复现 v7] 不一致 = {len(mismatches)}/{len(GRID)*2}："
          f"{'通过' if g1 else '失败'}")

    # ---- G2 闭式吻合（修正 S4）----
    errs, zero_errs = g2_check()
    max_err = max(errs) if errs else float("nan")
    max_zero = max(zero_errs) if zero_errs else float("nan")
    g2 = bool(errs) and bool(zero_errs) and max_err < 1e-6 and max_zero < 1e-6
    print(f"[G2 数值根 vs 闭式] 比较点={len(errs)} 最大误差={max_err:.3e}"
          f"：{'通过' if g2 else '失败'}")
    print(f"    λ=0 子集：{len(zero_errs)} 点，最大误差={max_zero:.3e}"
          f"（旧 S4 在此 129/129 全败，此为新判据自证）")

    # ---- G3/G4 监督真的发生 ----
    rates = supervision_rate()
    print(f"\n[ρ=1 下 '存在均衡 v_l=1' 的组合占比 p(λ)]")
    print(f"    {'λ':>6} | {'低区 p':>8} {'低区严格':>10} | {'高区 p':>8} {'高区严格':>10}")
    for lam in LAMBDA_GRID:
        lo = rates[("low", lam)]
        hi = rates[("high", lam)]
        print(f"    {lam:>6.2f} | {lo['p_exist']:>8.3f} {lo['p_strict']:>10.3f}"
              f" | {hi['p_exist']:>8.3f} {hi['p_strict']:>10.3f}")

    p_low = [rates[("low", l)]["p_exist"] for l in LAMBDA_GRID]
    p_high = [rates[("high", l)]["p_exist"] for l in LAMBDA_GRID]
    mono = all(p_low[i + 1] >= p_low[i] - 1e-12 for i in range(len(p_low) - 1))
    g3 = mono and p_low[-1] > p_low[0]
    g4 = (max(p_high) - min(p_high)) < 1e-9
    print(f"\n[G3 监督真的发生] 单调不减={mono}, p(2.0)={p_low[-1]:.3f}"
          f" > p(0.0)={p_low[0]:.3f}：{'通过' if g3 else '失败'}")
    print(f"[G4 区域分离] 高区 drift = {max(p_high)-min(p_high):.3e}"
          f"：{'通过' if g4 else '失败'}")

    # ---- 报告量：监督首次出现的解封阈值 ----
    first = None
    for l, p in zip(LAMBDA_GRID, p_low):
        if p > p_low[0]:
            first = l
            break
    print(f"\n[报告量] ρ=1 低区：p(0)={p_low[0]:.3f} → p(2.0)={p_low[-1]:.3f}"
          f"（+{p_low[-1]-p_low[0]:.3f}）")
    print(f"    监督首次上升的 λ = {first}")
    print(f"    对照 v7-v2 的 λ*(ρ=1)：范围 0.715~3.964，中位 3.721，"
          f"λ 网格上限仅 2.0")

    veto = not (g1 and g2)
    print("\n" + "=" * 78)
    print(f"判据 G1={g1} G2={g2} G3={g3} G4={g4}")
    print(f"一票否决：{'触发' if veto else '未触发'}")
    print("=" * 78)

    return dict(g1=g1, g2=g2, g3=g3, g4=g4, veto=veto,
                max_err=max_err, max_zero=max_zero,
                p_low=p_low, p_high=p_high, first_lambda=first,
                rates={f"{r}|{l}": v for (r, l), v in rates.items()})


if __name__ == "__main__":
    run()
