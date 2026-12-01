#!/usr/bin/env python3
"""
β-状态化内生因果报应机制：验证双稳态与路径依赖

核心：β 不是固定性格参数，是上一期行为通过转移律改写的状态变量。
      行为 → 改写 s → 改写下一期 β → 改写下一期行为。无需执行者，不空转。

预注册命题（看到结果前锁定）：
  P1 双稳态：存在自律陷阱(s→0)与放纵陷阱(s→1)两个吸收态
  P2 临界点：存在 s* ∈ (0,1) 使 s<s* 收敛自律、s>s* 收敛放纵
  P3 路径依赖：相同参数下，初始 s₀ 决定最终命运
  P4 干预窗口：早期拉低 s 能翻转轨迹，晚期同样力度无效

判定阈值：P1 需两个不同终态；P2 需在 s* 两侧 0.01 处轨迹分离；
          P4 需早期翻转成功且晚期翻转失败。全部预先固定。
"""

import numpy as np

# ========== 预注册参数（看到结果前锁定，不再改）==========
R = 1.0          # 放纵的即时收益
D = 1.2          # 放纵的延迟代价（落在未来，被 β 折现）
BETA_MAX = 1.0   # s=0 时的 β（完全长远）
BETA_MIN = 0.1   # s=1 时的 β（极度短视）
RHO = 0.08       # 放纵使 s 上升的速率
MU = 0.06        # 自律使 s 下降的速率
T = 120          # 模拟期数
N_SEEDS = 200    # 蒙特卡洛样本数

def beta(s):
    """短视程度 s → 当期折现因子 β；s 越高越短视"""
    return BETA_MAX - (BETA_MAX - BETA_MIN) * s

def best_response(s):
    """
    给定继承的 s，二选一：
      a=1 放纵：R > β(s)·D 时选（即时收益压过折现后的延迟代价）
      a=0 自律：否则
    """
    return 1 if R > beta(s) * D else 0

def step(s):
    a = best_response(s)
    s_next = np.clip(s + RHO * a - MU * (1 - a), 0.0, 1.0)
    return s_next, a

def run(s0, periods=T):
    traj = np.empty(periods + 1)
    acts = np.empty(periods)
    traj[0] = s0
    s = s0
    for t in range(periods):
        s, a = step(s)
        traj[t + 1] = s
        acts[t] = a
    return traj, acts

# 解析临界点：β(s*)·D = R  →  s* = (BETA_MAX - R/D) / (BETA_MAX - BETA_MIN)
BETA_STAR = R / D
S_STAR = (BETA_MAX - BETA_STAR) / (BETA_MAX - BETA_MIN)

print("=" * 64)
print("β-状态化内生因果报应机制")
print("=" * 64)
print(f"\n临界点解析解：s* = {S_STAR:.4f}")
print(f"  s < s* → β(s)·D > R → 自律 → s 下降 → 自律陷阱")
print(f"  s > s* → β(s)·D < R → 放纵 → s 上升 → 放纵陷阱")

# ---------- P1 双稳态 + P3 路径依赖 ----------
print("\n【P1/P3】不同初始 s₀ 的轨迹终态")
s0_grid = [0.00, 0.05, 0.10, 0.18, 0.19, 0.25, 0.40, 0.60, 0.80, 1.00]
terminals = []
for s0 in s0_grid:
    traj, acts = run(s0, periods=60)
    terminals.append(round(float(traj[-1]), 4))
    print(f"  s₀={s0:.2f} → s₆₀={traj[-1]:.4f}  放纵比例={acts.mean():.3f}  "
          f"终态={'自律陷阱' if traj[-1] < 0.01 else ('放纵陷阱' if traj[-1] > 0.99 else '中间态')}")

p1_pass = min(terminals) < 0.01 and max(terminals) > 0.99
print(f"  → P1 双稳态: {'通过' if p1_pass else '失败'}")

# ---------- P2 临界点精度 ----------
print("\n【P2】临界点两侧的轨迹分离")
for s0 in [S_STAR - 0.01, S_STAR + 0.01]:
    traj, _ = run(s0, periods=60)
    print(f"  s₀={s0:.4f} ({'低于' if s0 < S_STAR else '高于'} s*) → s₆₀={traj[-1]:.4f}")
lo, _ = run(S_STAR - 0.01, periods=60)
hi, _ = run(S_STAR + 0.01, periods=60)
p2_pass = lo[-1] < 0.01 and hi[-1] > 0.99
print(f"  → P2 临界点分离: {'通过' if p2_pass else '失败'}")

# ---------- P4 干预窗口 ----------
print("\n【P4】干预窗口：早期 vs 晚期拉低 s")
# 从放纵侧 s₀=0.4 出发，本会掉进放纵陷阱
# 在 t=2（早期）或 t=40（晚期）单次强制把 s 拉到 0.05
def intervention(start_s, t_intervene, target=0.05):
    traj, acts = run(start_s, periods=60)
    traj[t_intervene] = target
    s = target
    # 从干预点重新演化
    for t in range(t_intervene, 60):
        s, a = step(s)
        traj[t + 1] = s
        acts[t] = a
    return traj

early = intervention(0.4, 2)
late = intervention(0.4, 40)
print(f"  早干预(t=2, s→0.05)  → s₆₀={early[-1]:.4f} "
      f"{'翻转成功' if early[-1] < 0.01 else '未翻转'}")
print(f"  晚干预(t=40, s→0.05) → s₆₀={late[-1]:.4f} "
      f"{'翻转成功' if late[-1] < 0.01 else '未翻转'}")
p4_pass = early[-1] < 0.01 and late[-1] > 0.99
print(f"  → P4 干预窗口: {'通过' if p4_pass else '失败'}")

# ---------- 蒙特卡洛：初始分布的命运占比 ----------
rng = np.random.default_rng(42)
s0s = rng.uniform(0, 1, N_SEEDS)
finals = np.array([run(s, periods=60)[0][-1] for s in s0s])
share_discipline = np.mean(finals < 0.01)
share_indulge = np.mean(finals > 0.99)
print(f"\n【蒙特卡洛】均匀初始 s₀ 下（N={N_SEEDS}）")
print(f"  落入自律陷阱: {share_discipline * 100:.1f}%")
print(f"  落入放纵陷阱: {share_indulge * 100:.1f}%")
print(f"  理论预测自律占比: {S_STAR * 100:.1f}%（s₀ < s* 的比例）")

# ---------- 总判定 ----------
all_pass = p1_pass and p2_pass and p4_pass
print("\n" + "=" * 64)
print(f"总判定: {'全部命题通过' if all_pass else '有命题失败'}")
print("=" * 64)
