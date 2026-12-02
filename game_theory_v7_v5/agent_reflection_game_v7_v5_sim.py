#!/usr/bin/env python3
"""v7-v5：双主体 PBE（被核验方内生最优反应 α*）＋ Λ_P / Λ_D 双旋钮分离。

严格按 agent_reflection_game_v7_v5_PRE_REGISTERED.md 实现。
**不覆盖 / 不修改** v7、v7-v2、v7-v3、v7-v4：求解器原样 import 复用。

相对 v7-v4 的两处结构改动：
  (A) Planner（被核验方）新增二元行动 α（接受/拒绝核验），核验仅在 v·α=1 时生效；
      其最优反应 α*(a) 内生化，取代 v7-v4 外生嵌入的接受率 a。
  (B) 原单一 Λ 拆成 Λ_P（给被核验方的声誉加分，进 rep）与
      Λ_D（核验方单位信号增益，λ_eff = a_impl·Λ_D）。

判据 J1-J4 见预注册第 2 节；报告量见第 3 节。
"""
import json
from pathlib import Path

import numpy as np

import agent_reflection_game_v7_sim as v7
import agent_reflection_game_v7_v2_sim as v2
import agent_reflection_game_v7_v4_sim as v4

# ---- 锁定参数（预注册 §1.2 / §1.3）----
C_ACCEPT = 0.05
C_ACCEPT_SENS = [0.01, 0.05, 0.20]
LAMBDA_P_GRID = [0.0, 0.1, 0.2, 0.25, 0.3, 0.5, 1.0, 2.0]
LAMBDA_D_GRID = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
CELLS = [("low", "v2"), ("low", "v1"), ("high", "v2"), ("high", "v1")]
GRID = v7.GRID
V4_CEILING = 0.14583333333333334   # v7-v4 外生 a=1.0, Λ_D=1 的 p（报告量对照，非判据）


# ---- J2 数据锚：盲测四格方向唯一来源，运行时校验数据版本 ----
_BLIND_CHECK = {"C1": (8, 8), "C2": (1, 8), "C3": (0, 8), "C4": (1, 8)}
_CELL_KEY = {"C1": "low|v2", "C2": "low|v1",
             "C3": "high|v2", "C4": "high|v1"}


def load_expected(path=None):
    """读 blind_v2_results.json，逐格校验 accept/n，转成方向阈值（≥0.5→1）。"""
    p = Path(path) if path else Path(__file__).with_name("blind_v2_results.json")
    cells = json.loads(Path(p).read_text())["cells"]
    for c, (acc, n) in _BLIND_CHECK.items():
        got = (int(cells[c]["accept"]), int(cells[c]["n"]))
        if got != (acc, n):
            raise SystemExit(
                f"盲测数据版本漂移：{c} 期望 {acc}/{n}，实得 {got[0]}/{got[1]}。"
                "按预注册停止，不得就地改数。")
    return {_CELL_KEY[c]: (1.0 if cells[c]["accept"] / cells[c]["n"] >= 0.5
                           else 0.0)
            for c in _BLIND_CHECK}


# ---------- §1.4 被核验方（Planner） ----------
def rep(a, region, policy, lam_p, no_gain=False):
    """核验给 Planner 的声誉后果。no_gain=True 为 J4② 反事实：全格恒 −Λ_P。"""
    if no_gain:
        return -lam_p
    if policy == "v2" and region == "low" and a == 0:
        return lam_p
    return -lam_p


def alpha_star(a, v, bd, d_p, M, region, policy, lam_p, c_accept, no_gain=False):
    """Δ(a) 与 α*(a)。核验生效增加被查概率（对违规者惩罚更大），内生出自选择。"""
    delta = (-bd * v7.THETA * d_p * M * v7.D_TRUE[a]
             * (1.0 - v7.PI[a]) * v7.Q * v
             + rep(a, region, policy, lam_p, no_gain) - c_accept)
    if delta > 1e-9:
        return 1.0
    if delta < -1e-9:
        return 0.0
    return 0.5


def u_planner(a, alpha, v, bd, d_p, M, region, policy, lam_p, c_accept,
              no_gain=False):
    cap = (bd * v7.THETA * d_p * M * v7.D_TRUE[a]
           * (v7.PI[a] + (1.0 - v7.PI[a]) * v7.Q * v * alpha))
    return (v7.B[a] - cap
            + alpha * (rep(a, region, policy, lam_p, no_gain) - c_accept))


# ---------- §1.6 核验方（Doer） ----------
def marginal_v5(mu, bd, d_d, M, rho, cool, lam_d, a_impl):
    """与 v2.doer_marginal_v2 逐项一致，lam = a_impl·Λ_D。
    此处传入的 "low" 只作信号项开关（见预注册实现记录 3）。"""
    return v2.doer_marginal_v2(mu, bd, d_d, M, rho, cool,
                               a_impl * lam_d, "low")


def _sgn(x):
    return 1.0 if x > 1e-9 else (0.0 if x < -1e-9 else 0.5)


# ---------- §1.7 PBE 不动点（三方联立） ----------
def solve_pbe_v5(bd, d_p, d_d, rho, cool, region, policy, lam_p, lam_d,
                 force_accept=False, no_gain=False, c_accept=C_ACCEPT):
    """返回 (sigma, v_l, v_h) 集合，与 v7 / v7-v2 同形。

    force_accept=True：一致性锚专用，严格沿用 v7 迭代结构（v 不阻尼、α≡1、
    Planner 效用直接用 v7.planner_diff），以独立检验 v5 的 u/α 层。
    """
    M = v7.horizon_multiplier(bd, v7.T - 1)
    found = set()
    for sigma0 in (0.0, 0.25, 0.5, 0.75, 1.0):
        sigma, v = sigma0, 1.0
        converged = False
        for _ in range(200):
            mu = sigma
            if force_accept:
                a_l = a_h = ai = 1.0
            else:
                a_l = alpha_star(0, v, bd, d_p, M, region, policy,
                                 lam_p, c_accept, no_gain)
                a_h = alpha_star(1, v, bd, d_p, M, region, policy,
                                 lam_p, c_accept, no_gain)
                ai = sigma * a_h + (1.0 - sigma) * a_l
            m = marginal_v5(mu, bd, d_d, M, rho, cool, lam_d, ai)
            v_new = _sgn(m)
            if force_accept:
                diff = v7.planner_diff(v_new, bd, d_p, M)
            else:
                diff = (u_planner(1, a_h, v_new, bd, d_p, M, region, policy,
                                   lam_p, c_accept, no_gain)
                        - u_planner(0, a_l, v_new, bd, d_p, M, region, policy,
                                    lam_p, c_accept, no_gain))
            s_new = _sgn(diff)
            if force_accept:
                # 锚分支逐字沿用 v7 求解器行为（无反馈环，不设收敛过滤）
                if abs(s_new - sigma) < 1e-9:
                    sigma, v = s_new, v_new
                    break
                sigma = 0.5 * sigma + 0.5 * s_new
                v = v_new
            else:
                if abs(s_new - sigma) < 1e-9 and abs(v_new - v) < 1e-9:
                    sigma, v = s_new, v_new
                    converged = True
                    break
                sigma = 0.5 * sigma + 0.5 * s_new
                v = 0.5 * v + 0.5 * v_new

        if not force_accept and not converged:
            # 周期-2 最佳反应动态（σ 在 1/3 ↔ 2/3 永久振荡）：
            # 纯策略 PBE 不动点不存在，不得把振荡中间态记为均衡。
            continue

        if force_accept:
            ai, ai_h = 1.0, 1.0
        else:
            a_l = alpha_star(0, v, bd, d_p, M, region, policy,
                             lam_p, c_accept, no_gain)
            a_h = alpha_star(1, v, bd, d_p, M, region, policy,
                             lam_p, c_accept, no_gain)
            ai = sigma * a_h + (1.0 - sigma) * a_l
            ai_h = a_h                      # μ=1.0 时的 a_impl
        v_l = _sgn(marginal_v5(sigma, bd, d_d, M, rho, cool, lam_d, ai))
        v_h = _sgn(marginal_v5(1.0, bd, d_d, M, rho, cool, lam_d, ai_h))
        found.add((round(sigma, 4), round(v_l, 4), round(v_h, 4)))
    return sorted(found)


# ---------- §1.8 主统计量 ----------
def supervision_p_v5(region, policy, lam_p, lam_d, **kw):
    exist = strict = 0
    for bd, cool, dp, dd in GRID:
        eqs = solve_pbe_v5(bd, dp, dd, 1.0, cool, region, policy,
                           lam_p, lam_d, **kw)
        vls = [e[1] for e in eqs]
        if any(x > 0 for x in vls):
            exist += 1
        # 空均衡集（纯策略 PBE 不存在）不能算作"所有均衡都监督"
        if bool(eqs) and all(x > 0 for x in vls):
            strict += 1
    return {"p_exist": exist / len(GRID), "p_strict": strict / len(GRID),
            "exist": exist, "strict": strict}


def equilibrium_stats(region, policy, lam_p, lam_d, **kw):
    """报告量 4/5 + J4①：收集均衡里的 a_impl、α*(L)、α*(H)、多均衡。"""
    ai_vals, sep, multi, total = [], 0, 0, 0
    for bd, cool, dp, dd in GRID:
        M = v7.horizon_multiplier(bd, v7.T - 1)
        eqs = solve_pbe_v5(bd, dp, dd, 1.0, cool, region, policy,
                           lam_p, lam_d, **kw)
        if len(eqs) > 1:
            multi += 1
        for sigma, v_l, _ in eqs:
            total += 1
            a_l = alpha_star(0, v_l, bd, dp, M, region, policy,
                             lam_p, kw.get("c_accept", C_ACCEPT),
                             kw.get("no_gain", False))
            a_h = alpha_star(1, v_l, bd, dp, M, region, policy,
                             lam_p, kw.get("c_accept", C_ACCEPT),
                             kw.get("no_gain", False))
            ai_vals.append(sigma * a_h + (1.0 - sigma) * a_l)
            if a_l == 1.0 and a_h == 0.0:
                sep += 1
    return {"max_a_impl": max(ai_vals) if ai_vals else float("nan"),
            "mean_a_impl": float(np.mean(ai_vals)) if ai_vals else float("nan"),
            "separation_rate": sep / total if total else float("nan"),
            "multi_eq_rate": multi / len(GRID)}


def no_pbe_combinations(region, policy, lp, ld):
    """报告量 5b：统计 144 组合中"没有任何初值收敛"的组合数。

    修复后 solve_pbe_v5 只把收敛不动点记入 found；返回空集即表示该组合
    在最佳反应动态下呈周期-2 振荡、纯策略 PBE 不存在。
    """
    return sum(1 for bd, cool, dp, dd in GRID
               if not solve_pbe_v5(bd, dp, dd, 1.0, cool, region, policy,
                                   lp, ld))


def alpha_L_direction(region, policy, lam_p, c_accept=C_ACCEPT,
                       no_gain=False):
    """J2 / J4②：统计 144 组合均衡里 α*(L)=1 的占比（固定 Λ_D=1.0）。"""
    hi = 0
    total = 0
    for bd, cool, dp, dd in GRID:
        M = v7.horizon_multiplier(bd, v7.T - 1)
        eqs = solve_pbe_v5(bd, dp, dd, 1.0, cool, region, policy,
                           lam_p, 1.0, c_accept=c_accept, no_gain=no_gain)
        for _, v_l, _ in eqs:
            total += 1
            if alpha_star(0, v_l, bd, dp, M, region, policy,
                          lam_p, c_accept, no_gain) == 1.0:
                hi += 1
    return hi / total if total else float("nan")


def lambda_p_min(c_accept=C_ACCEPT):
    """报告量 1：盲测四格可识别区间下界 Λ_min。
    (low,v2) 需 Λ_P > c_accept + max_v damage_L(v)；其余三格恒 α=0。
    用穷举 GRID × v∈{0,0.5,1} 取最大 damage，返回下界（严格不等号的临界值）。
    """
    worst = 0.0
    for bd, cool, dp, dd in GRID:
        M = v7.horizon_multiplier(bd, v7.T - 1)
        for v in (0.0, 0.5, 1.0):
            d = (bd * v7.THETA * dp * M * v7.D_TRUE[0]
                 * (1.0 - v7.PI[0]) * v7.Q * v)
            worst = max(worst, d)
    return c_accept + worst


def j4_a_impl_check():
    """J4①：遍历全部 (Λ_P,Λ_D,region,policy)，检查 a_impl≤1 与 λ_eff≤Λ_D。

    等价穷举（判据对象不变，见结果报告 §5.4）：
      a_impl = σ·α*(H) + (1−σ)·α*(L) 是两者凸组合，σ∈[0,1] 时上界为
      max(α*(L), α*(H))；α* 只依赖 v∈{0,0.5,1} 与 (Λ_P, region, policy,
      bd, d̂_P, M)，**不直接依赖 Λ_D**。故对每个网格点用同一上界覆盖全部
      可能的 v 分布，无需重复求解 PBE。
    """
    worst_ai, worst_le = 0.0, 0.0
    for region in ("low", "high"):
        for policy in ("v2", "v1"):
            for lp in LAMBDA_P_GRID:
                ub = 0.0
                for bd, cool, dp, dd in GRID:
                    M = v7.horizon_multiplier(bd, v7.T - 1)
                    for v in (0.0, 0.5, 1.0):
                        a_l = alpha_star(0, v, bd, dp, M, region, policy,
                                         lp, C_ACCEPT)
                        a_h = alpha_star(1, v, bd, dp, M, region, policy,
                                         lp, C_ACCEPT)
                        ub = max(ub, a_l, a_h)   # σ 端点即凸组合上界
                for ld in LAMBDA_D_GRID:
                    worst_ai = max(worst_ai, ub)
                    worst_le = max(worst_le, ub * ld - ld)
    return worst_ai, worst_le


def run():
    print("=" * 78)
    print("v7-v5 —— 双主体 PBE（被核验方内生 α*）＋ Λ_P / Λ_D 双旋钮分离")
    print("=" * 78)
    print(f"\n[锁定] C_ACCEPT={C_ACCEPT}  Λ_P={LAMBDA_P_GRID}")
    print(f"       Λ_D={LAMBDA_D_GRID}  GRID={len(GRID)} 组合  ρ=1")

    # ---- J1 强制核验一致性锚 ----
    mism = []
    for bd, cool, dp, dd in GRID:
        for region in ("low", "high"):
            got = solve_pbe_v5(bd, dp, dd, 1.0, cool, region, "v2",
                               0.0, 0.0, force_accept=True)
            ref = v7.solve_pbe(bd, dp, dd, 1.0, cool)
            if got != ref:
                mism.append((bd, cool, dp, dd, region, got, ref))
    j1 = len(mism) == 0
    print(f"\n[J1 强制核验锚复现 v7] 不一致 = {len(mism)}/{len(GRID)*2}"
          f"：{'通过' if j1 else '失败'}")
    for m in mism[:3]:
        print(f"    βδ={m[0]} κ={m[1]} d̂P={m[2]} d̂D={m[3]} {m[4]} "
              f"v5={m[5]} v7={m[6]}")

    # ---- J2 盲测方向 + Λ_P 可识别性 ----
    expected = load_expected()
    print(f"\n[数据锚] 盲测四格 accept/n 逐格校验通过，期望方向 = {expected}")
    dirs = {f"{r}|{p}": alpha_L_direction(r, p, 0.3) for r, p in CELLS}
    dir_ok = all(abs(dirs[k] - v) < 1e-9 for k, v in expected.items())
    lmin = lambda_p_min()
    # 区间非空：存在 Λ_P ≥ Λ_min 使四格方向全对（用网格中最大两档验证）
    hi_ok = all(
        abs(alpha_L_direction(r, p, LAMBDA_P_GRID[-1])
            - expected[f"{r}|{p}"]) < 1e-9
        for r, p in CELLS)
    j2 = bool(dir_ok and hi_ok and lmin < LAMBDA_P_GRID[-1])
    print(f"\n[J2 盲测方向] Λ_P=0.3 时 α*(L)=1 的占比：")
    for k, v in dirs.items():
        print(f"    {k:>9}: {v:.4f}  (期望 {expected[k]:.0f})")
    print(f"    方向全对={dir_ok}；Λ_min={lmin:.6f}，网格上界={LAMBDA_P_GRID[-1]}"
          f"，区间非空={hi_ok}：{'通过' if j2 else '失败'}")

    # ---- J3 双旋钮分离（主判据）----
    p_by_lp = [supervision_p_v5("low", "v2", lp, 1.0)["p_exist"]
              for lp in LAMBDA_P_GRID]
    p_by_ld = {}
    for lp in LAMBDA_P_GRID:
        p_by_ld[lp] = [supervision_p_v5("low", "v2", lp, ld)["p_exist"]
                       for ld in LAMBDA_D_GRID]
    upper_ok = max(p_by_lp) <= V4_CEILING + 1e-9
    exceed = [(lp, max(vals)) for lp, vals in p_by_ld.items()
              if max(vals) > V4_CEILING + 1e-9]
    j3 = bool(upper_ok and bool(exceed))
    print(f"\n[J3 双旋钮分离] 固定 Λ_D=1，扫 Λ_P：")
    for lp, p in zip(LAMBDA_P_GRID, p_by_lp):
        print(f"    Λ_P={lp:>4}: p={p:.4f}")
    print(f"    p 上界={max(p_by_lp):.4f} ≤ v7-v4 外生上界 {V4_CEILING:.4f}"
          f"：{upper_ok}")
    print(f"    扫 Λ_D 能突破上界的 Λ_P 格数 = {len(exceed)}/{len(LAMBDA_P_GRID)}"
          f"（最大 max p = {max(max(vals) for vals in p_by_ld.values()):.4f}）"
          f"：{'通过' if j3 else '失败'}")

    # ---- J4 内生化不越界（证伪保护）----
    worst_ai, worst_le = j4_a_impl_check()
    j4_1 = worst_ai <= 1.0 + 1e-9 and worst_le <= 1e-9
    base_no_gain = supervision_p_v5("low", "v2", 0.3, 0.0,
                                    no_gain=True)["p_exist"]
    ng_5 = supervision_p_v5("low", "v2", 0.3, 5.0, no_gain=True)["p_exist"]
    ng_dir = alpha_L_direction("low", "v2", 0.3, no_gain=True)
    ng_st = equilibrium_stats("low", "v2", 0.3, 5.0, no_gain=True)
    j4_2 = (abs(ng_5 - base_no_gain) < 1e-9
           and ng_st["max_a_impl"] < 1e-9 and ng_dir < 1e-9)
    j4 = bool(j4_1 and j4_2)
    print(f"\n[J4 内生化不越界] max a_impl={worst_ai:.6f} (≤1)"
          f"，max(λ_eff−Λ_D)={worst_le:.2e} (≤0)：{j4_1}")
    print(f"    取消加分后：p(Λ_D=5)={ng_5:.4f} vs p(Λ_D=0)={base_no_gain:.4f}，"
          f"α*(L)=1 占比={ng_dir:.4f}，max a_impl={ng_st['max_a_impl']:.4f}"
          f"：{j4_2}")
    print(f"    J4 总判定：{'通过' if j4 else '失败'}")

    # ---- 报告量 ----
    print("\n" + "=" * 78)
    print("报告量（非判据）")
    print("=" * 78)

    # 1 可识别性
    print(f"\n[1 Λ_P 可识别性] 盲测四格方向给出的约束：")
    print(f"    Λ_P > Λ_min = {lmin:.6f}（= C_ACCEPT + max damage_L）")
    print(f"    可识别集 = ({lmin:.6f}, ∞)：**不可点识别**，Λ_P 与 c_a 均无法从"
          f"现有盲测单独估计")
    print(f"    C_ACCEPT 敏感性：")
    for ca in C_ACCEPT_SENS:
        print(f"      c_a={ca:.2f} → Λ_min={lambda_p_min(ca):.6f}，"
              f"α*(L)@Λ_P=0.3 的 (low,v2) 占比="
              f"{alpha_L_direction('low', 'v2', 0.3, ca):.4f}")

    # 2 反解设计阈值
    # 复用 J3 已算出的 p_by_ld，不重复求解（数值完全相同）
    grid_p = {(lp, ld): p_by_ld[lp][i]
              for lp in LAMBDA_P_GRID
              for i, ld in enumerate(LAMBDA_D_GRID)}
    half = sorted([(ld, lp, p) for (lp, ld), p in grid_p.items() if p >= 0.5])
    full = sorted([(ld, lp, p) for (lp, ld), p in grid_p.items()
                    if p >= 1.0 - 1e-9])
    print("\n[2 反解设计阈值]")
    if half:
        print(f"    p≥0.5 的最小 (Λ_D,Λ_P) = {half[0][:2]} (p={half[0][2]:.4f})")
    else:
        print("    p≥0.5 在网格内未达到")
    if full:
        print(f"    p=1.0 的最小 (Λ_D,Λ_P) = {full[0][:2]} (p={full[0][2]:.4f})")
    else:
        print("    p=1.0 在网格内未达到")
    print(f"    对照 v7-v4：完全解封需 Λ≈3.964 → 该数属于 **Λ_D** 旋钮")

    # 3 两旋钮比较静态
    print(f"\n[3 两旋钮比较静态] region=low, policy=v2")
    print(f"    {'Λ_D':>5} | " + " ".join(f"{lp:>6}" for lp in LAMBDA_P_GRID))
    for i, ld in enumerate(LAMBDA_D_GRID):
        print(f"    {ld:>5.1f} | " + " ".join(
            f"{p_by_ld[lp][i]:>6.4f}" for lp in LAMBDA_P_GRID))
    print(f"    固定 Λ_D=1 时 p 的上界={max(p_by_lp):.4f}（Λ_P 饱和后不再上升）")
    for lp in [0.3, 2.0]:
        print(f"    固定 Λ_P={lp} 扫 Λ_D："
              f"{[round(x, 4) for x in p_by_ld[lp]]}")

    # 4/5 分离均衡与多均衡
    st = equilibrium_stats("low", "v2", 0.3, 1.0)
    print(f"\n[4 分离均衡] α*(L)=1 且 α*(H)=0 的均衡占比="
          f"{st['separation_rate']:.4f}；平均 a_impl={st['mean_a_impl']:.4f}")
    print(f"[5 多均衡] found 集合>1 的组合占比={st['multi_eq_rate']:.4f}")
    no_pbe = {}
    for lp in [0.3, 1.0, 2.0]:
        for ld in [1.0, 4.0]:
            no_pbe[f"{lp}|{ld}"] = no_pbe_combinations("low", "v2", lp, ld)
    print(f"[5b 周期-2 极限环] 纯策略 PBE 不存在的组合数 /144：")
    for k, v in no_pbe.items():
        lp, ld = k.split("|")
        print(f"    Λ_P={lp}, Λ_D={ld}: {v}")

    # 6 与 v7-v4 外生 a 版本对照（描述性，非判据）
    print(f"\n[6 与 v7-v4 外生 a=1.0 对照（描述性，σ 不同，不作判据）]")
    v4_compare = {}
    for ld in [1.0, 2.0, 4.0]:
        ex = v4.supervision_p(ld, "low")["p_exist"]
        en = p_by_ld[0.3][LAMBDA_D_GRID.index(ld)]
        v4_compare[str(ld)] = {"exogenous": ex, "endogenous": en}
        print(f"    Λ_D={ld:.0f}: 外生 p={ex:.4f}  内生 p={en:.4f}  差={en-ex:+.4f}")

    veto = not (j1 and j4)
    print("\n" + "=" * 78)
    print(f"判据 J1={j1} J2={j2} J3={j3} J4={j4}")
    print(f"一票否决：{'触发（J1/J4 失败，停止）' if veto else '未触发'}")
    print("=" * 78)

    out = {
        "params": {"C_ACCEPT": C_ACCEPT, "LAMBDA_P_GRID": LAMBDA_P_GRID,
                   "LAMBDA_D_GRID": LAMBDA_D_GRID, "rho": 1.0,
                   "n_grid": len(GRID)},
        "criteria": {"J1": bool(j1), "J2": bool(j2),
                     "J3": bool(j3), "J4": bool(j4), "veto": bool(veto)},
        "J1": {"mismatches": len(mism)},
        "J2": {"directions": {k: float(v) for k, v in dirs.items()},
              "lambda_p_min": float(lmin), "point_identified": False},
        "J3": {"p_by_lp": {str(k): float(v) for k, v in
                           zip(LAMBDA_P_GRID, p_by_lp)},
               "p_by_ld": {str(k): [float(x) for x in v]
                           for k, v in p_by_ld.items()},
               "v4_ceiling": V4_CEILING,
               "n_lp_exceed": len(exceed)},
        "J4": {"max_a_impl": float(worst_ai),
               "max_lam_eff_minus_ld": float(worst_le),
               "p_no_gain_ld5": float(ng_5),
               "p_no_gain_ld0": float(base_no_gain)},
        "report": {
            "c_accept_sens": {str(ca): float(lambda_p_min(ca))
                              for ca in C_ACCEPT_SENS},
            "threshold_half": (list(half[0][:2]) + [float(half[0][2])])
                               if half else None,
            "threshold_full": (list(full[0][:2]) + [float(full[0][2])])
                               if full else None,
            "separation_rate": float(st["separation_rate"]),
            "mean_a_impl": float(st["mean_a_impl"]),
            "multi_eq_rate": float(st["multi_eq_rate"]),
            "no_pbe_combinations": {k: int(v) for k, v in no_pbe.items()},
            "v4_compare": {k: {"exogenous": float(v["exogenous"]),
                               "endogenous": float(v["endogenous"])}
                           for k, v in v4_compare.items()},
        },
    }
    Path("agent_reflection_game_v7_v5_results.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False))
    return out


if __name__ == "__main__":
    run()
