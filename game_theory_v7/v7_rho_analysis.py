#!/usr/bin/env python3
"""
v7 ρ* 规律挖掘（探索性分析，只读，不改 v7 模型/预注册）。
用二分法精确定位临界 ρ*，扫描四个参数的边际效应，诊断解析公式的参照信念问题。
"""
import itertools
import numpy as np
import agent_reflection_game_v7_sim as v7


def supervised(bd, cool, dp, dd, rho):
    """给定参数，是否存在正核验均衡（沿用 D3/D4 的 max(v_l) 规则）。"""
    eqs = v7.solve_pbe(bd, dp, dd, rho, cool)
    return max(v_l for _, v_l, _ in eqs) > 0


def precise_rho_star(bd, cool, dp, dd, lo=0.0, hi=1.0, tol=1e-4):
    """
    二分找最大的 rho 使监督仍活。
    返回 (rho_star, note):
      - 若 rho=0 都死 → (None, 'dead_at_0')
      - 若 rho=1 还活 → (None, 'alive_at_1')
      - 若非单调 → (None, 'nonmonotone')
      - 否则 → (rho, 'ok')
    """
    if not supervised(bd, cool, dp, dd, lo):
        return None, 'dead_at_0'
    if supervised(bd, cool, dp, dd, hi):
        return None, 'alive_at_1'
    # 单调性检查：沿 101 点看是否 活→死 只翻一次
    grid = np.linspace(lo, hi, 101)
    vals = [supervised(bd, cool, dp, dd, r) for r in grid]
    flips = sum(1 for i in range(len(vals) - 1) if vals[i] != vals[i + 1])
    if flips != 1:
        return None, f'nonmonotone_{flips}'
    while hi - lo > tol:
        mid = (lo + hi) / 2
        if supervised(bd, cool, dp, dd, mid):
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2, 'ok'


def analytic_rho(bd, cool, dd, mu):
    """预注册公式：给定参照信念 mu 的解析 rho*。"""
    M = v7.horizon_multiplier(bd, v7.T - 1)
    num = (v7.Q * mu * v7.r_eff(cool)
           - (1 - v7.Q) * (1 - mu) * v7.C_F - v7.C_V)
    den = (bd * v7.THETA * dd * M * v7.Q
           * (mu * v7.D_TRUE[1] * (1 - v7.PI[1])
              + (1 - mu) * v7.D_TRUE[0] * (1 - v7.PI[0])))
    if den <= 1e-12 or num <= 0:
        return None
    return num / den


def eq_belief_at(bd, cool, dp, dd, rho):
    """该 rho 下所有均衡的 sigma_H 集合。"""
    return sorted(set(s for s, _, _ in v7.solve_pbe(bd, dp, dd, rho, cool)))


def main():
    print("=" * 80)
    print("v7 ρ* 规律挖掘 —— 二分精确定位 + 四参数边际效应 + 参照信念诊断")
    print("=" * 80)

    # ---------- 1. 全组合精确 ρ* ----------
    print("\n【1】全组合精确 ρ*（二分 tol=1e-4，max(v_l) 判据）")
    records = []
    for bd, cool, dp, dd in v7.GRID:
        r, note = precise_rho_star(bd, cool, dp, dd)
        records.append((bd, cool, dp, dd, r, note))
    notes = {}
    for rec in records:
        notes[rec[5]] = notes.get(rec[5], 0) + 1
    print("  注释分布:", dict(notes))
    ok = [r for r in records if r[5] == 'ok']
    print(f"  落在 (0,1) 的精确 ρ*: {len(ok)}/{len(records)}")
    if ok:
        vals = [r[4] for r in ok]
        print(f"  ρ* 范围: {min(vals):.4f} ~ {max(vals):.4f}, 中位 {np.median(vals):.4f}")

    # ---------- 2. 四参数边际效应 ----------
    print("\n【2】边际效应（控制其余参数，取 ρ* 均值；dead/alive 记为 nan）")
    def eff_table(param_idx, values, label):
        print(f"\n  -- {label} --")
        for val in values:
            subset = [r for r in records if r[param_idx] == val]
            vs = [r[4] for r in subset if r[4] is not None]
            n_ok = sum(1 for r in subset if r[5] == 'ok')
            n_dead = sum(1 for r in subset if r[5] == 'dead_at_0')
            n_alive = sum(1 for r in subset if r[5] == 'alive_at_1')
            m = f"{np.mean(vs):.3f}" if vs else "  --  "
            print(f"    {label}={val:<5}  ρ*均值={m}  ok={n_ok:>2}  "
                  f"dead0={n_dead:>2}  alive1={n_alive:>2}")
    eff_table(0, v7.BETAS, "βδ")
    eff_table(1, v7.COOLS, "κ")
    eff_table(2, v7.BELIEFS, "d̂P")
    eff_table(3, v7.BELIEFS, "d̂D")

    # ---------- 3. 固定 d̂P 的 ρ* 矩阵（βδ × κ × d̂D 三个维度挑代表） ----------
    print("\n【3】ρ* 明细：d̂P=1.0，βδ × κ × d̂D")
    for bd in v7.BETAS:
        for cool in v7.COOLS:
            row = []
            for dd in v7.BELIEFS:
                r, note = precise_rho_star(bd, cool, 1.0, dd)
                cell = f"{r:.2f}" if r is not None else note.replace('_', '')
                row.append(f"{cell:>10}")
            print(f"    βδ={bd:<4} κ={cool}  d̂D=0.5/1.0/1.5: {' '.join(row)}")

    # ---------- 4. 参照信念诊断 ----------
    print("\n【4】参照信念诊断：解析 ρ* 用哪个 μ？")
    print("  预注册公式用 ρ=1 的 σ_H 作 μ。检查 ρ=1 时 σ_H 是否恒定、"
          "以及解析值与二分真值差多少。")
    diag_rows = []
    for bd, cool, dp, dd in v7.GRID:
        r_true, note = precise_rho_star(bd, cool, dp, dd)
        if note != 'ok':
            continue
        sig1 = eq_belief_at(bd, cool, dp, dd, 1.0)
        # 用 ρ=1 的每个 σ 算解析值
        ana = [analytic_rho(bd, cool, dd, s) for s in sig1]
        # 用 ρ* 处的 σ 算解析值（如果自洽）
        sig_star = eq_belief_at(bd, cool, dp, dd, r_true)
        ana_star = [analytic_rho(bd, cool, dd, s) for s in sig_star]
        diag_rows.append((bd, cool, dp, dd, r_true, sig1, ana, sig_star, ana_star))

    # 统计 ρ=1 的 σ_H 取值分布
    sig1_all = [tuple(r[5]) for r in diag_rows]
    from collections import Counter
    print("  ρ=1 时 σ_H 集合分布:", dict(Counter(sig1_all)))
    # 解析误差（取解析值与真值最接近的那个）
    errs = []
    for r in diag_rows:
        candidates = [a for a in r[6] if a is not None]
        if candidates:
            best = min(candidates, key=lambda a: abs(a - r[4]))
            errs.append(abs(best - r[4]))
    if errs:
        print(f"  ρ=1 参照解析值 vs 二分真值: 平均绝对误差={np.mean(errs):.4f}, "
              f"最大={max(errs):.4f}, 误差<0.05 的比例={sum(1 for e in errs if e<0.05)}/{len(errs)}")

    # ---------- 5. 公式结构分解 ----------
    print("\n【5】公式结构：分母 βδ·M(βδ)·d̂D 的放大效应")
    print("  M(βδ) = βδ·(1−βδ²)/(1−βδ) = βδ(1+βδ)（T=3）")
    for bd in v7.BETAS:
        M = v7.horizon_multiplier(bd, v7.T - 1)
        print(f"    βδ={bd}: M={M:.4f}, βδ·M={bd*M:.4f}, "
              f"βδ·M·d̂D(d̂D=1.0)={bd*M:.4f}")
    print("  → 分母含 βδ²(1+βδ)·d̂D：βδ 与 d̂D 是乘法放大，不是线性")

    print("\n【6】冷却期 κ 的开关效应（分子 r_eff 折半）")
    print(f"  r_eff(κ=0)={v7.r_eff(0)}, r_eff(κ>0)={v7.r_eff(1)}")
    for bd in v7.BETAS:
        for dd in v7.BELIEFS:
            r0, _ = precise_rho_star(bd, 0, 1.0, dd)
            r1, _ = precise_rho_star(bd, 1, 1.0, dd)
            s0 = f"{r0:.3f}" if r0 is not None else "--"
            s1 = f"{r1:.3f}" if r1 is not None else "--"
            print(f"    βδ={bd} d̂D={dd}: κ=0→{s0}, κ=1→{s1}")

    print("\n" + "=" * 80)


if __name__ == '__main__':
    main()
