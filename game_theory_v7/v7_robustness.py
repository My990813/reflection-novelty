#!/usr/bin/env python3
"""
v7 robustness：奖励衰减函数 r_eff(kappa) 的敏感性分析。
只读探索，不改 v7 模型/预注册。保持其他一切不动，只替换 r_eff 的设定。
核心问题：κ 的"开关效应"是真机制性质，还是 r_eff 硬编码折半的后果？
"""
import numpy as np
import agent_reflection_game_v7_sim as v7
from v7_rho_analysis import precise_rho_star

# ========== 五种衰减函数 ==========
def r_switch(cool):
    return v7.R * (0.5 if cool > 0 else 1.0)

def r_linear(cool):
    return v7.R / (1.0 + 0.5 * cool)

def r_exp(cool):
    return v7.R * (0.7 ** cool)

def r_half(cool):
    return v7.R * (0.5 ** cool)

def r_flat(cool):
    return v7.R

DECAYS = {
    '开关(原设定)': r_switch,
    '线性 1/(1+0.5κ)': r_linear,
    '指数 0.7^κ': r_exp,
    '逐期折半 0.5^κ': r_half,
    '不衰减(上界)': r_flat,
}

# 消亡阈值：C(kappa)=q*r_eff - c_v <= 0 → rho*<=0 → 监督彻底死
EXTINCT = v7.C_V / v7.Q   # 0.15/0.8 = 0.1875


def rho_star_with(bd, cool, dp, dd, rfun):
    """把 v7 模块的 r_eff 临时替换成 rfun，用二分求 rho*。"""
    orig = v7.r_eff
    v7.r_eff = rfun
    try:
        return precise_rho_star(bd, cool, dp, dd)
    finally:
        v7.r_eff = orig


def closed_with(bd, cool, dd, rfun):
    """闭式解（纯策略区）：C(kappa)/(0.64*bd*dD*M)。"""
    C = v7.Q * rfun(cool) - v7.C_V
    M = v7.horizon_multiplier(bd, v7.T - 1)
    if C <= 0:
        return None
    return C / (0.64 * bd * dd * M)


def main():
    print("=" * 84)
    print("v7 robustness —— 奖励衰减函数敏感性分析")
    print("=" * 84)
    print(f"\n消亡阈值 r_eff ≤ {EXTINCT:.4f} → C(k)≤0 → ρ*≤0 → 监督彻底死（与 ρ 无关）")
    print(f"原设定 r_eff(κ>0)={r_switch(1):.4f}，距阈值仅 {r_switch(1)-EXTINCT:+.4f}")

    # ---------- 1. 五种衰减函数的 r_eff 与 C ----------
    print("\n【1】各衰减函数的 r_eff(κ) 与分子 C(κ)=q·r_eff−c_v")
    for name, fun in DECAYS.items():
        rs = [fun(c) for c in v7.COOLS]
        cs = [v7.Q * r - v7.C_V for r in rs]
        extinct_at = next((c for c in v7.COOLS if cs[c] <= 0), None)
        print(f"  {name:<18} r_eff={[round(r,3) for r in rs]}  "
              f"C={[round(c,3) for c in cs]}  消亡起点κ={extinct_at}")

    # ---------- 2. ρ*(κ) 形状：固定一组代表参数 ----------
    print("\n【2】ρ*(κ) 形状（βδ=0.8, d̂P=1.0, d̂D=1.0；纯策略区）")
    for name, fun in DECAYS.items():
        row = []
        for cool in v7.COOLS:
            r, note = rho_star_with(0.8, cool, 1.0, 1.0, fun)
            cell = f"{r:.3f}" if r is not None else ("DEAD" if note == 'dead_at_0' else note[:5])
            row.append(f"{cell:>7}")
        print(f"  {name:<18} κ=0:1:2:3 → {' '.join(row)}")

    # ---------- 3. 开关 vs 连续：κ=1,2,3 的 ρ* 是否恒等 ----------
    # 语义：dead_at_0 → ρ*=0（监督死）；alive_at_1 → ρ*=inf（不需拆账）
    def rho_val(bd, cool, dp, dd, fun):
        r, note = rho_star_with(bd, cool, dp, dd, fun)
        if r is not None:
            return r
        if note == 'dead_at_0':
            return 0.0
        if note == 'alive_at_1':
            return np.inf
        return np.nan

    print("\n【3】κ>0 时 ρ* 是否恒等？（'开关'判据；alive 记为 inf）")
    for name, fun in DECAYS.items():
        triples = []
        for bd in v7.BETAS:
            for dp in v7.BELIEFS:
                for dd in v7.BELIEFS:
                    t = [rho_val(bd, c, dp, dd, fun) for c in [1, 2, 3]]
                    if all(np.isfinite(x) for x in t):
                        triples.append(t)
        if not triples:
            print(f"  {name:<18} 无有效三元组")
            continue
        tri = np.array(triples)
        eq = int(np.all(np.abs(tri - tri[:, [0]]) < 1e-6, axis=1).sum())
        strict = int(((tri[:, 0] > tri[:, 1] + 1e-6) &
                      (tri[:, 1] > tri[:, 2] + 1e-6)).sum())
        print(f"  {name:<18} n={len(tri):>2} 三者恒等={eq:>2} 严格递减={strict:>2}")

    # ---------- 4. 单调性：ρ*(κ) 是否随 κ 不增（D5 的推广） ----------
    print("\n【4】ρ*(κ) 单调不增？（D5 推广；alive 记为 inf）")
    for name, fun in DECAYS.items():
        seqs = []
        for bd in v7.BETAS:
            for dp in v7.BELIEFS:
                for dd in v7.BELIEFS:
                    s = [rho_val(bd, c, dp, dd, fun) for c in v7.COOLS]
                    if all(np.isfinite(x) for x in s):
                        seqs.append(s)
        if not seqs:
            print(f"  {name:<18} 无有效序列")
            continue
        seq = np.array(seqs)
        weak = int(np.all(np.diff(seq, axis=1) <= 1e-6, axis=1).sum())
        print(f"  {name:<18} 单调不增: {weak}/{len(seq)}")

    # ---------- 5. 闭式解在各衰减函数下是否仍精确 ----------
    print("\n【5】闭式解 ρ*=C(κ)/(0.64·βδ·d̂D·M) 在各衰减函数下的精度（纯策略区）")
    THR = 1 / 0.7185
    for name, fun in DECAYS.items():
        errs = []
        for bd, cool, dp, dd in v7.GRID:
            if bd * v7.horizon_multiplier(bd, v7.T - 1) * dp >= THR:
                continue
            r, note = rho_star_with(bd, cool, dp, dd, fun)
            if note != 'ok':
                continue
            pred = closed_with(bd, cool, dd, fun)
            if pred is not None:
                errs.append(abs(pred - r))
        if errs:
            print(f"  {name:<18} 验证={len(errs):>3} 组  最大误差={max(errs):.6f}  "
                  f"平均={np.mean(errs):.6f}")
        else:
            print(f"  {name:<18} 无有效组（全部消亡）")

    # ---------- 6. 消亡边界：r_eff 降到多少监督彻底死 ----------
    print("\n【6】消亡边界核验：r_eff 略低于阈值时，ρ=0 也监督死")
    for r_test in [0.20, 0.19, 0.1875, 0.185, 0.18]:
        fun = lambda c, rt=r_test: rt
        vals = []
        for bd in v7.BETAS:
            for dp in v7.BELIEFS:
                for dd in v7.BELIEFS:
                    r, note = rho_star_with(bd, 0, dp, dd, fun)
                    vals.append(note)
        from collections import Counter
        counts = dict(Counter(vals))
        print(f"  r_eff={r_test:.4f}: {counts}")
        # 理论边界：r = c_v/q 时 C=0，边际在 ρ=0 处恰为 0 → v=0.5 无差异，
        # 二分因容差返回一个近零的伪 ρ*（标为 ok）。此处理论语义是 indifference，
        # 不应读作「监督活着」。严格消亡需 r < c_v/q（见论文 Prop.4）。
        if abs(r_test - EXTINCT) < 1e-12:
            print("    ^ 注：r=c_v/q 是理论无差异点（边际=0，Doer 在 v∈[0,1] 上无差异）；"
                  "此处标注 ok 是二分容差伪影，不代表「监督存活」。严格消亡需 r<c_v/q。")

    print("\n" + "=" * 84)


if __name__ == '__main__':
    main()
