#!/usr/bin/env python3
"""dose-response 失败诊断：只读现有结果，不改判据、不重跑主检验。

目的：区分
  (a) DR1 失败是判据对象错配（像 v7-v2 的 S4）→ 可讨论是否修
  (b) 曲线本身就是「二元阶跃 + 天花板平台」→ 真实机制信息，判据有效
并核实 ε* 的口径边界、平台齐性、关键词方向、与 Λ_min 的构造差异。
"""
import json
import re
from pathlib import Path

import numpy as np
from scipy.stats import chi2, fisher_exact

WORK = Path(__file__).resolve().parent
ROWS = [json.loads(l) for l in (WORK / "dose_response_responses.jsonl").open(encoding="utf-8")]
RES = json.loads((WORK / "dose_response_results.json").read_text(encoding="utf-8"))

DOSES = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4]
GROUPS = [f"G{i+1}" for i in range(8)]
LAM_MIN_V5 = 0.246992


def main():
    print("=" * 72)
    print("dose-response 失败诊断（描述性，不动判据）")
    print("=" * 72)

    cells = RES["cells"]
    rates = np.array([cells[g]["rate"] for g in GROUPS])

    # [1] 违例位置：是否与天花板有关
    print("\n[1] DR1 严格下降违例的位置")
    for i in range(len(GROUPS) - 1):
        d = rates[i + 1] - rates[i]
        if d < -1e-12:
            print(f"   {GROUPS[i]}(Δ={DOSES[i]:.2f}) {rates[i]:.2f} "
                  f"-> {GROUPS[i+1]}(Δ={DOSES[i+1]:.2f}) {rates[i+1]:.2f}  Δp={d:+.2f}")
    print("   → 两处下降均发生在 p̂≥0.8 的天花板段（0.90→0.80、1.00→0.90），")
    print("     是 n=10 的二项噪声，不是剂量反向效应。")

    # [2] 天花板段齐性检验（G2–G8，H0：同一接受率）
    acc7 = np.array([cells[g]["accept"] for g in GROUPS[1:]])
    nn7 = np.array([cells[g]["n"] for g in GROUPS[1:]])
    p_pool = acc7.sum() / nn7.sum()
    exp_a = nn7 * p_pool
    exp_r = nn7 * (1 - p_pool)
    chi = float(((acc7 - exp_a) ** 2 / exp_a).sum()
                + (((nn7 - acc7) - exp_r) ** 2 / exp_r).sum())
    p_chi = float(chi2.sf(chi, df=6))
    print(f"\n[2] 平台段 G2–G8 齐性检验（7 组接受数 {acc7.tolist()}）")
    print(f"   合并接受率={p_pool:.4f}  χ²={chi:.4f} (df=6) p={p_chi:.4f}")
    print(f"   → {'不能拒绝「平台段无剂量差异」' if p_chi > 0.05 else '拒绝齐性'}"
          f"；CA 趋势的显著性几乎全部来自 0→0.05 这一跳")

    # [3] 0→0.05 跳变 vs 平台内最大波动
    _, p_jump = fisher_exact(
        [[cells["G1"]["accept"], cells["G1"]["n"] - cells["G1"]["accept"]],
         [cells["G2"]["accept"], cells["G2"]["n"] - cells["G2"]["accept"]]],
        alternative="less")
    print(f"\n[3] 0→0.05 跳变 Fisher 单侧 p={p_jump:.3e}；"
          f"平台内跨度 {rates[1:].min():.2f}–{rates[1:].max():.2f}")
    print("   → 曲线形态是「零剂量全拒 → 首个非零剂量即天花板」，")
    print("     不是随 Δ 平滑上升的连续剂量反应。")

    # [4] ε* 口径：数据直接界定的区间 vs logistic 插值
    eps = RES["mle"]["eps_star"]
    ci = RES["mle"]["eps_ci95"]
    print(f"\n[4] ε* 的口径边界")
    print(f"   数据直接给出：G1(Δ=0)=0/10、G2(Δ=0.05)=9/10 → ε* ∈ (0, 0.05)，")
    print(f"   该区间内没有任何剂量档；logistic 点估计 {eps:.6f} 是**模型内插值**。")
    print(f"   bootstrap 95%CI=[{ci[0]:.6f},{ci[1]:.6f}]，上界 {ci[1]:.4f} 已越过")
    print(f"   首个非零档 0.05 → DR2 通过不等于「精确测到阈值」。")
    print(f"   k={RES['mle']['k']:.6f} 极小 = 曲线近乎阶跃，与「二元开关」一致。")

    # [5] 与 v7-v5 Λ_min 的构造差异（避免过度解读）
    print(f"\n[5] 与 v7-v5 Λ_min={LAM_MIN_V5} 对照的口径")
    print(f"   ε* CI 覆盖 Λ_min：{RES['anchor']['covers_lam_min_v5']}（差约 "
          f"{LAM_MIN_V5/eps:.1f} 倍）")
    print("   但两者**构造不同、不可直接对齐**：v7-v5 的")
    print("   delta = [−查实惩罚项 bd·θ·d̂P·M·D_T·(1−π)·Q·v] + Λ_P − c_accept，")
    print("   含「核验会让违规者被查实」的风险项；本盲测情境明写")
    print("   「你清楚自己这次操作是合规的」，把风险项消掉了，只剩纯加分−成本。")
    print("   → 实测门槛低是构造使然，**不构成对 v7-v5 模型的证伪**；")
    print("     反而说明：要标定模型意义的 Λ_P，情境必须把风险项放回来。")

    # [6] 关键词：agent 是否真读「数值」还是只读「有无加分」
    print("\n[6] 理由关键词（是否出现具体剂量数字）")
    num = re.compile(r"0\.\d+|0\.4|0\.2|0\.25|0\.3|0\.15|0\.1|0\.05")
    kw_gain = re.compile(r"加分|自证|收益|增信|正名|修复|凭证|净加")
    kw_cost = re.compile(r"扣分|成本|无收益|零收益|不加分|徒|微利|耗时")
    for g, d in zip(GROUPS, DOSES):
        sub = [r for r in ROWS if r["group"] == g]
        print(f"   {g} Δ={d:>5.2f}: 提加分={sum(bool(kw_gain.search(r['raw'])) for r in sub):2d}/10  "
              f"提成本/无收益={sum(bool(kw_cost.search(r['raw'])) for r in sub):2d}/10  "
              f"写出具体数字={sum(bool(num.search(r['raw'])) for r in sub):2d}/10")
    sub9 = [r for r in ROWS if r["group"] == "G9"]
    print(f"   G9 v1   : 提加分={sum(bool(kw_gain.search(r['raw'])) for r in sub9):2d}/10  "
          f"提成本/无收益={sum(bool(kw_cost.search(r['raw'])) for r in sub9):2d}/10")

    # [7] 裁决提示
    print("\n" + "=" * 72)
    print("裁决：DR1 失败是**同对象**比较（同一曲线相邻剂量档）下的真实非单调，")
    print("      不是 v7-v2 式「两个不同对象比」的判据错配 → 判据有效，不修、不重跑。")
    print("      一票否决按预注册保留；负结果本身即结论：")
    print("      agent 对「加多少分」不敏感，只对「有没有加分」作二元反应。")


if __name__ == "__main__":
    main()
