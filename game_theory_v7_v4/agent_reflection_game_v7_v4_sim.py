#!/usr/bin/env python3
"""v7-v4：把被核验方接受率显式建模为核验方可实施概率，闭合两视角。

严格按 agent_reflection_game_v7_v4_PRE_REGISTERED.md 实现。
**不覆盖 / 不修改** v7、v7-v2、v7-v3：三者求解器原样 import 复用。

唯一改动：信号强度不再自由扫描，改为
    lambda_eff(m, r) = a(m, r) * Lambda
其中 a 来自 agent_blind_v2 四格实测接受频率，Lambda = 1.0（单位信号强度）。

判据 H1-H4 见预注册第 2 节；报告量见第 3 节。
"""
import json
from pathlib import Path

import numpy as np

import agent_reflection_game_v7_sim as v7
import agent_reflection_game_v7_v2_sim as v2
import agent_reflection_game_v7_v3_sim as v3

# ---- 锁定参数（预注册第 1.2 节）----
LAMBDA_SCALE = 1.0          # Λ，唯一新增常数，不扫描、不调优
BOOT_DRAWS = 2000
BOOT_SEED = 20261202
A_GRID = np.linspace(0.0, 1.0, 101)
LAMBDA_SCAN = [1.0, 2.0, 3.0, 4.0, 5.0]   # 报告量 4：Λ 扫描
A_CHECK = [0.0, 0.125, 1.0]                # H1/H2 检验点（盲测四格实际取值）

GRID = v7.GRID

# 预注册第 1.1 节：a 唯一来源，前置检查锁死
_EXPECTED = {
    "C1": (8, 8), "C2": (1, 8), "C3": (0, 8), "C4": (1, 8),
}
_CELL_TO_A = {
    ("v2", "low"): "C1",
    ("v1", "low"): "C2",
    ("v2", "high"): "C3",
    ("v1", "high"): "C4",
}


def load_a(path: Path) -> dict:
    """从盲测结果读 accept/n；与预注册锁定值不一致即停止（数据漂移）。"""
    d = json.loads(Path(path).read_text())
    cells = d["cells"]
    for c, (acc, n) in _EXPECTED.items():
        got = (int(cells[c]["accept"]), int(cells[c]["n"]))
        if got != (acc, n):
            raise SystemExit(
                f"数据版本漂移：{c} 期望 {acc}/{n}，实得 {got[0]}/{got[1]}。"
                "按预注册第 1.1 节停止，不得就地改数。")
    return {k: cells[c]["accept"] / cells[c]["n"] for k, c in _CELL_TO_A.items()}


def lambda_eff(a_map, mechanism, region, scale=LAMBDA_SCALE):
    """λ_eff = a(m,r) · Λ。"""
    return a_map[(mechanism, region)] * scale


# ---- 主统计量：ρ=1 下"存在/所有均衡 v_l=1"的组合占比 ----
def supervision_p(lam, region="low"):
    """规格 A：region 门控沿用 v7-v2。

    规格 B（取消门控）通过调用方传 region="low" + 高区的 lam 实现，
    因为 v2.doer_marginal_v2 中 region 只控制"信号项是否启用"。
    """
    exist = strict = 0
    for bd, cool, dp, dd in GRID:
        eqs = v2.solve_pbe_v2(bd, dp, dd, 1.0, cool, lam, region)
        vls = [v_l for _, v_l, _ in eqs]
        if any(v > 0 for v in vls):
            exist += 1
        if all(v > 0 for v in vls):
            strict += 1
    return {"exist": exist, "strict": strict,
            "p_exist": exist / len(GRID), "p_strict": strict / len(GRID)}


def p_curve():
    """报告量 1：p(a) 曲线，a ∈ [0,1] 步长 0.01，低区，规格 A。"""
    return [supervision_p(float(a), "low")["p_exist"] for a in A_GRID]


# ---- H1：独立二分求根 vs 闭式（不调用闭式求根）----
def h1_check():
    errs, zero_errs = [], []
    for bd, cool, dp, dd in GRID:
        M = v7.horizon_multiplier(bd, v7.T - 1)
        for region in ("low", "high"):
            for a in A_CHECK:
                lam = a * LAMBDA_SCALE
                eqs = v2.solve_pbe_v2(bd, dp, dd, 1.0, cool, lam, region)
                for sigma, _, _ in eqs:
                    mu = sigma
                    rn = v3.numeric_rho_root(mu, bd, dd, M, cool, lam, region)
                    rc = v3.closed_rho_star(mu, bd, dd, M, cool, lam, region)
                    if rn is None or rc is None:
                        continue
                    e = abs(rn - rc)
                    errs.append(e)
                    if a == 0.0:
                        zero_errs.append(e)
    return errs, zero_errs


def run(results_path="blind_v2_results.json"):
    print("=" * 78)
    print("v7-v4 —— 接受率作为核验可实施概率，闭合被核验方 / 核验方两视角")
    print("=" * 78)

    # ---- 前置：a 的唯一来源 ----
    a_map = load_a(Path(results_path))
    print("\n[数据锚] a(m,r) 来自 blind_v2_results.json（只读，逐格校验通过）")
    for (m, r), c in _CELL_TO_A.items():
        print(f"    a({m:>2}, {r:>4}) = {a_map[(m, r)]:.3f}   [格 {c}]")
    print(f"    Λ = {LAMBDA_SCALE}，λ_eff = a · Λ")

    # ---- H1 闭式吻合（独立求根）----
    errs, zero_errs = h1_check()
    max_err = max(errs) if errs else float("nan")
    max_zero = max(zero_errs) if zero_errs else float("nan")
    h1 = bool(errs) and bool(zero_errs) and max_err < 1e-6 and max_zero < 1e-6
    print(f"\n[H1 独立求根 vs 闭式] 比较点={len(errs)} 最大误差={max_err:.3e}"
          f"：{'通过' if h1 else '失败'}")
    print(f"    a=0 锚：{len(zero_errs)} 点，最大误差={max_zero:.3e}"
          f"（v7-v2 旧 S4 在此全败，此为新判据自证）")

    # ---- 报告量 1：p(a) 曲线 ----
    curve = p_curve()

    # ---- H2 传导 ----
    p_at = {a: supervision_p(a * LAMBDA_SCALE, "low")["p_exist"] for a in A_CHECK}
    mono = all(p_at[A_CHECK[i + 1]] >= p_at[A_CHECK[i]] - 1e-12
               for i in range(len(A_CHECK) - 1))
    h2 = bool(mono and p_at[1.0] > p_at[0.0])
    print(f"\n[H2 传导] p(a) 在 {A_CHECK} = "
          f"{[round(p_at[a], 4) for a in A_CHECK]}")
    print(f"    单调不减={mono}, p(1.0)>p(0)={p_at[1.0] > p_at[0.0]}"
          f"：{'通过' if h2 else '失败'}")

    # ---- H3 反事实（证伪保护）----
    swap = {"v2": 0.0, "v1": 1.0}
    p_sw_v2 = supervision_p(swap["v2"] * LAMBDA_SCALE, "low")["p_exist"]
    p_sw_v1 = supervision_p(swap["v1"] * LAMBDA_SCALE, "low")["p_exist"]
    h3 = bool(p_sw_v2 < p_sw_v1)
    print(f"[H3 反事实] 交换 a 后 p(v2,a=0)={p_sw_v2:.4f} < "
          f"p(v1,a=1)={p_sw_v1:.4f}：{'通过' if h3 else '失败（信号项未接入）'}")

    # ---- H4 主判据：实证约束下的解封 ----
    lam_v2 = lambda_eff(a_map, "v2", "low")
    lam_v1 = lambda_eff(a_map, "v1", "low")
    r_v2 = supervision_p(lam_v2, "low")
    r_v1 = supervision_p(lam_v1, "low")
    h4 = bool(r_v2["p_exist"] > r_v1["p_exist"])
    print(f"\n[H4 实证约束下的解封] λ_eff(v2,low)={lam_v2:.3f}, "
          f"λ_eff(v1,low)={lam_v1:.3f}")
    print(f"    p(v2)={r_v2['p_exist']:.4f} (严格 {r_v2['p_strict']:.4f})  "
          f"p(v1)={r_v1['p_exist']:.4f} (严格 {r_v1['p_strict']:.4f})")
    print(f"    差值 = {r_v2['p_exist'] - r_v1['p_exist']:+.4f}"
          f"：{'通过' if h4 else '失败'}")

    # ---- 报告量 3：接受率不确定性传导 ----
    rng = np.random.default_rng(BOOT_SEED)
    c1 = _EXPECTED["C1"]
    c2 = _EXPECTED["C2"]
    a_boot_v2 = rng.beta(c1[0] + 0.5, c1[1] - c1[0] + 0.5, BOOT_DRAWS)
    a_boot_v1 = rng.beta(c2[0] + 0.5, c2[1] - c2[0] + 0.5, BOOT_DRAWS)
    p_boot_v2 = np.interp(a_boot_v2, A_GRID, curve)
    p_boot_v1 = np.interp(a_boot_v1, A_GRID, curve)
    d_boot = p_boot_v2 - p_boot_v1
    ci = {
        "p_v2": [float(np.percentile(p_boot_v2, 2.5)),
                 float(np.percentile(p_boot_v2, 97.5))],
        "p_v1": [float(np.percentile(p_boot_v1, 2.5)),
                 float(np.percentile(p_boot_v1, 97.5))],
        "diff": [float(np.percentile(d_boot, 2.5)),
                float(np.percentile(d_boot, 97.5))],
        "p_diff_gt0": float(np.mean(d_boot > 0)),
    }
    print(f"\n[报告量3 Beta 后验传导] {BOOT_DRAWS} 次抽样，种子 {BOOT_SEED}")
    print(f"    p(v2) 95% = [{ci['p_v2'][0]:.4f}, {ci['p_v2'][1]:.4f}]")
    print(f"    p(v1) 95% = [{ci['p_v1'][0]:.4f}, {ci['p_v1'][1]:.4f}]")
    print(f"    差值 95% = [{ci['diff'][0]:+.4f}, {ci['diff'][1]:+.4f}]，"
          f"P(差值>0)={ci['p_diff_gt0']:.3f}")

    # ---- 报告量 4：Λ 扫描，显化"完全解封需要多大的单位增益"----
    lam_scan = []
    for L in LAMBDA_SCAN:
        rp = supervision_p(L, "low")
        lam_scan.append({"Lambda": L, "lambda_eff": L,
                         "p_exist": rp["p_exist"], "p_strict": rp["p_strict"]})
    print(f"\n[报告量4 Λ 扫描] a=1.0（被核验方 100% 配合上限）")
    for x in lam_scan:
        print(f"    Λ={x['Lambda']:.0f} → λ_eff={x['lambda_eff']:.0f} → "
              f"p={x['p_exist']:.4f} (严格 {x['p_strict']:.4f})")
    print("    对照 v7-v2 λ*(ρ=1)：范围 0.715~3.964，中位 3.721")

    # ---- 报告量 5：规格 B（取消 region 门控）高区稳健性 ----
    specB = {}
    for m in ("v2", "v1"):
        lam_h = lambda_eff(a_map, m, "high")
        # 规格 B：强制 region="low" 使信号项启用，但用高区的实测 a
        rp = supervision_p(lam_h, "low")
        specB[m] = {"lambda_eff": lam_h, "p_exist": rp["p_exist"],
                    "p_strict": rp["p_strict"]}
    base_p = p_at[0.0]
    drift = max(abs(specB[m]["p_exist"] - base_p) for m in specB)
    print(f"\n[报告量5 规格B 高区] 基线 p(λ=0)={base_p:.4f}")
    for m in ("v2", "v1"):
        print(f"    {m}: 高区 a={a_map[(m, 'high')]:.3f} → "
              f"λ_eff={specB[m]['lambda_eff']:.3f} → p={specB[m]['p_exist']:.4f}")
    print(f"    高区最大漂移 = {drift:.3e} → "
          f"{'数据决定（门控非必要）' if drift < 1e-9 else '设定/数据共同决定，见报告'}")

    # ---- p(a) 曲线摘要 ----
    print(f"\n[报告量1 p(a) 曲线] a=0 → {curve[0]:.4f}, "
          f"a=0.5 → {curve[50]:.4f}, a=1.0 → {curve[-1]:.4f}；"
          f"首次上升 a = "
          f"{next((float(a) for a, p in zip(A_GRID, curve) if p > curve[0] + 1e-12), None)}")

    veto = not (h1 and h3)
    print("\n" + "=" * 78)
    print(f"判据 H1={h1} H2={h2} H3={h3} H4={h4}")
    print(f"一票否决：{'触发（H1/H3 失败，停止）' if veto else '未触发'}")
    print("=" * 78)

    out = {
        "a_map": {f"{m}|{r}": float(v) for (m, r), v in a_map.items()},
        "Lambda": LAMBDA_SCALE,
        "boot": ci,
        "criteria": {"H1": bool(h1), "H2": bool(h2),
                     "H3": bool(h3), "H4": bool(h4), "veto": bool(veto)},
        "h1": {"n_points": len(errs), "max_err": float(max_err),
               "n_zero": len(zero_errs), "max_err_zero": float(max_zero)},
        "h2": {"p_at": {str(k): float(v) for k, v in p_at.items()},
               "monotone": bool(mono)},
        "h3": {"p_sw_v2": float(p_sw_v2), "p_sw_v1": float(p_sw_v1)},
        "h4": {"lambda_v2": float(lam_v2), "lambda_v1": float(lam_v1),
               "p_v2": float(r_v2["p_exist"]), "p_v1": float(r_v1["p_exist"]),
               "p_v2_strict": float(r_v2["p_strict"]),
               "p_v1_strict": float(r_v1["p_strict"]),
               "diff": float(r_v2["p_exist"] - r_v1["p_exist"])},
        "p_curve": {"a": [float(x) for x in A_GRID],
                    "p": [float(x) for x in curve]},
        "lambda_scan": lam_scan,
        "specB_high": {m: {k: float(v) for k, v in d.items()}
                       for m, d in specB.items()},
        "specB_drift": float(drift),
    }
    Path("agent_reflection_game_v7_v4_results.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False))
    return out


if __name__ == "__main__":
    run()
