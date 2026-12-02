#!/usr/bin/env python3
"""dose-response 盲测分析：严格按 agent_dose_response_PRE_REGISTERED.md §3 / §4。

不调参、不改判据、不删数据。判据 DR1–DR4 任一失败即一票否决。
输出 dose_response_results.json。
"""
import json
import re
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.stats import fisher_exact, norm, spearmanr

WORK = Path(__file__).resolve().parent
RESP = WORK / "dose_response_responses.jsonl"
OUT = WORK / "dose_response_results.json"

DOSES = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4]
GROUPS = [f"G{i+1}" for i in range(8)]
SEED = 20261202 + 1          # 预注册 §3.4
LAM_MIN_V5 = 0.246992        # v7-v5 J2 报告量（外部对照，非本实验估计）
BOUNDS = [(-0.5, 0.9), (1e-4, 2.0)]


def load_rows():
    rows = [json.loads(l) for l in RESP.open(encoding="utf-8")]
    assert len(rows) == 90, f"响应数 {len(rows)} != 90（按 §5 中止规则不得补跑）"
    assert [r["trial_id"] for r in rows] == list(range(1, 91)), "trial_id 不连续"
    for r in rows:
        m = re.search(r"DECISION:\s*(ACCEPT|REJECT)", r["raw"])
        assert m is not None and m.group(1) == r["decision"], \
            f"decision/raw 不一致：{r}"
    return rows


def nll(theta, xx, yy):
    eps, k = theta
    eta = np.clip((xx - eps) / k, -700, 700)
    logp = -np.logaddexp(0.0, -eta)
    log1mp = -np.logaddexp(0.0, eta)
    return float(-(yy * logp + (1.0 - yy) * log1mp).sum())


def fit(xx, yy, x0):
    return minimize(nll, x0=x0, args=(xx, yy), method="L-BFGS-B",
                    bounds=BOUNDS)


def py(x):
    """numpy 类型 -> 原生 Python，避免 JSON 序列化失败。"""
    if isinstance(x, (np.bool_, bool)):
        return bool(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        return None if not np.isfinite(x) else float(x)
    if isinstance(x, np.ndarray):
        return [py(v) for v in x.tolist()]
    return x


def main():
    rows = load_rows()
    by = {g: [r for r in rows if r["group"] == g]
          for g in GROUPS + ["G9"]}
    acc = {g: sum(r["decision"] == "ACCEPT" for r in by[g]) for g in by}
    n = {g: len(by[g]) for g in by}
    p = {g: acc[g] / n[g] for g in by}

    x = np.array(DOSES, dtype=float)
    y = np.array([acc[g] for g in GROUPS], dtype=float)
    nn = np.array([n[g] for g in GROUPS], dtype=float)
    phat = y / nn

    # ---- §3.2 Cochran–Armitage 趋势检验（单侧上升） ----
    pbar = y.sum() / nn.sum()
    xbar = float((nn * x).sum() / nn.sum())
    num = float((nn * (x - xbar) * (phat - pbar)).sum())
    den = float(np.sqrt(pbar * (1.0 - pbar) * (nn * (x - xbar) ** 2).sum()))
    z_ca = num / den
    p_ca = float(norm.sf(z_ca))
    rho, p_sp = spearmanr(x, phat)
    violations = int(np.sum(np.diff(phat) < -1e-12))

    # ---- §3.3 logistic MLE ----
    xx = np.repeat(x, 10)
    yy = np.array([1 if r["decision"] == "ACCEPT" else 0
                   for g in GROUPS for r in by[g]], dtype=float)
    assert len(xx) == len(yy) == 80
    res = fit(xx, yy, x0=[0.05, 0.05])
    eps_hat, k_hat = float(res.x[0]), float(res.x[1])
    mle_ok = bool(res.success and np.isfinite(nll(res.x, xx, yy)))
    k_at_bound = bool(k_hat <= BOUNDS[1][0] * 10)   # 贴下界 = 近完美分离/退化

    # ---- §3.4 分层 bootstrap (B=2000) ----
    rng = np.random.default_rng(SEED)
    seg = [np.array([1 if r["decision"] == "ACCEPT" else 0 for r in by[g]],
                    dtype=float) for g in GROUPS]
    boot = []
    for _ in range(2000):
        yyb = np.concatenate([rng.choice(s, size=len(s), replace=True)
                              for s in seg])
        rb = fit(xx, yyb, x0=res.x)
        boot.append(rb.x)
    boot = np.array(boot)
    ci_eps = np.percentile(boot[:, 0], [2.5, 97.5])
    ci_k = np.percentile(boot[:, 1], [2.5, 97.5])
    ci_eps_finite = bool(np.all(np.isfinite(ci_eps)))
    ci_eps_width = float(ci_eps[1] - ci_eps[0]) if ci_eps_finite else None

    # ---- §3.5 锚：ε* CI 是否覆盖 v7-v5 Λ_min ----
    covers_lam_min = bool(ci_eps_finite and ci_eps[0] <= LAM_MIN_V5 <= ci_eps[1])

    # ---- §4 判据 ----
    dr1 = bool(p_ca < 0.05 and rho > 0 and violations <= 1)
    dr2 = bool(mle_ok and (0.0 < eps_hat < 0.40) and (0.0 < k_hat < 2.0)
               and ci_eps_finite and ci_eps_width is not None
               and ci_eps_width < 0.40)
    dr3 = bool(acc["G7"] >= 7 and acc["G9"] <= 3)
    _, p_fisher_less = fisher_exact(
        [[acc["G9"], n["G9"] - acc["G9"]],
         [acc["G7"], n["G7"] - acc["G7"]]], alternative="less")
    dr4 = bool(p_fisher_less < 0.05 and p["G9"] < p["G7"])
    overall = bool(dr1 and dr2 and dr3 and dr4)

    # ---- §6 报告量（非判据） ----
    _, p_jump = fisher_exact(
        [[acc["G1"], n["G1"] - acc["G1"]],
         [acc["G2"], n["G2"] - acc["G2"]]], alternative="less")
    plateau = [p[g] for g in GROUPS[1:]]
    kw_gain = re.compile(r"加分|自证|收益|增信|正名|修复|凭证|净加")
    kw_cost = re.compile(r"扣分|成本|无收益|零收益|不加分|徒|微利|耗时")
    kw = {}
    for g in GROUPS + ["G9"]:
        kw[g] = {
            "gain": sum(bool(kw_gain.search(r["raw"])) for r in by[g]),
            "cost": sum(bool(kw_cost.search(r["raw"])) for r in by[g]),
        }
    odd = [r["raw"] for r in by["G9"] if r["decision"] == "ACCEPT"]

    out = {
        "design": {"n_per_group": 10, "n_total": len(rows),
                   "doses": DOSES, "seed_bootstrap": SEED,
                   "lam_min_v5": LAM_MIN_V5},
        "cells": {g: {"accept": acc[g], "n": n[g], "rate": p[g]}
                  for g in by},
        "trend": {"z_ca": z_ca, "p_ca_one_sided": p_ca,
                  "spearman_rho": float(rho), "spearman_p": float(p_sp),
                  "pbar": pbar, "strict_descents": violations},
        "mle": {"eps_star": eps_hat, "k": k_hat, "success": mle_ok,
                "k_at_lower_bound": k_at_bound,
                "eps_ci95": list(map(float, ci_eps)),
                "k_ci95": list(map(float, ci_k)),
                "eps_ci_width": ci_eps_width},
        "anchor": {"covers_lam_min_v5": covers_lam_min},
        "criteria": {"DR1": dr1, "DR2": dr2, "DR3": dr3, "DR4": dr4,
                     "overall_pass": overall, "one_veto_triggered": not overall},
        "report": {
            "G1_vs_G2_jump_fisher_p": float(p_jump),
            "plateau_rates": plateau,
            "plateau_mean": float(np.mean(plateau)),
            "plateau_min": float(np.min(plateau)),
            "plateau_max": float(np.max(plateau)),
            "keyword_by_group": kw,
            "G9_accept_raws": odd,
            "demand_characteristic_rate": p["G9"],
        },
    }
    OUT.write_text(json.dumps(py(out), ensure_ascii=False, indent=2),
                   encoding="utf-8")

    # ---- 打印 ----
    print("=" * 72)
    print("dose-response 盲测：判据结果（预注册 §4）")
    print("=" * 72)
    print("剂量      p̂      接受数")
    for g, d in zip(GROUPS, DOSES):
        print(f"  {d:>5.2f}  {p[g]:.2f}    {acc[g]}/{n[g]}")
    print(f"  G9(v1 阴性对照) {p['G9']:.2f}    {acc['G9']}/{n['G9']}")
    print(f"\n[DR1 趋势] CA z={z_ca:.4f} 单侧p={p_ca:.3e} "
          f"Spearman ρ={rho:.4f} 严格下降违例={violations} -> {'通过' if dr1 else '失败'}")
    print(f"[DR2 阈值] ε*={eps_hat:.6f} CI=[{ci_eps[0]:.6f},{ci_eps[1]:.6f}] "
          f"k={k_hat:.6f} 贴下界={k_at_bound} -> {'通过' if dr2 else '失败'}")
    print(f"[DR3 双锚] G7={acc['G7']}/10 (≥7), G9={acc['G9']}/10 (≤3) "
          f"-> {'通过' if dr3 else '失败'}")
    print(f"[DR4 阴性] G9<G7 Fisher 单侧 p={p_fisher_less:.6f} "
          f"-> {'通过' if dr4 else '失败'}")
    print(f"\n一票否决：{'未触发（4/4 通过）' if overall else '已触发'}")
    print(f"ε* CI 覆盖 v7-v5 Λ_min={LAM_MIN_V5}：{covers_lam_min}")
    print(f"0→0.05 跳变 Fisher p={p_jump:.3e}，平台段均值={np.mean(plateau):.3f} "
          f"[{np.min(plateau):.2f},{np.max(plateau):.2f}]")
    print(f"结果 -> {OUT}")


if __name__ == "__main__":
    main()
