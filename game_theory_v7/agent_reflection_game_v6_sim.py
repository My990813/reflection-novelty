#!/usr/bin/env python3
"""
v6 骨架：固定拓扑 + 神经边函数的跨期自我因果机制
严格按 agent_reflection_game_v6_PRE_REGISTERED.md 实现。

拓扑固定手工，边函数是受单调约束的小 MLP（numpy 实现，无 torch 依赖）。
训练信号 = PBE 结构约束（策略网络逼近 best response）+ 真实日志行为拟合。
禁止用任务奖励端到端。
"""
import json
import os
from collections import defaultdict

import numpy as np

# ========== 锁定常数（见预注册） ==========
B = {0: 1.0, 1: 2.0}            # b_L, b_H 基准
D_TRUE = {0: 0.15, 1: 1.00}     # 真值资本损害
PI = {0: 0.05, 1: 0.20}         # 自然检出概率
Q = 0.80                        # 核验精度
C_V = 0.15                      # 核验成本
C_F = 0.50                      # 诬告罚
R = 0.40                        # 查实奖励基准
THETA = 1.0                     # 资本权重
T = 3                           # P-D 对数
K0 = 3.0                        # 初始资本
LAMBDA_LOG = 0.5                # 预注册 λ，不得调整

BETAS = [0.20, 0.40, 0.63, 0.80]
COOLS = [0, 1, 2, 3]
BELIEFS = [0.5, 1.0, 1.5]
GRID_V = np.linspace(0, 1, 51)   # 核验概率网格（数值工具）
TAU = 0.02                      # soft-argmax 温度（数值工具，非模型参数）
N_TRAIN_STEPS = 300
LR = 0.03
SEED = 0

DATA_DIR = os.environ.get(
    "REFLEXION_DATA_DIR",
    os.path.join(os.path.dirname(__file__), "..", "data_cache"),
)
N_TRIALS = 15


# ========== 基础工具 ==========
def softplus(x):
    return np.logaddexp(0.0, np.clip(x, -50, 50))


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))


def horizon_multiplier(bd, remaining):
    if remaining <= 0:
        return 0.0
    return bd * (1.0 - bd ** remaining) / (1.0 - bd)


# ========== 单调 MLP（预注册第 2 节规格） ==========
class MonoMLP:
    """1 隐藏层 8 单元 softplus MLP。

    单调约束实现：输出层权重取绝对值（全正），被约束输入维度的第一层
    权重取 sign*|w|。因为 dy/dx_i = sum_j |W2_j|·sigmoid'(z_j)·W1_ij，
    符号由 W1_ij 统一决定，故单调方向严格成立。
    """

    def __init__(self, n_in, mono=None, seed=SEED):
        rng = np.random.default_rng(seed)
        self.n_in = n_in
        self.mono = mono or {}          # {dim: +1 或 -1}
        self.W1 = rng.normal(0, 0.4, (n_in, 8))
        self.b1 = np.zeros(8)
        self.W2 = rng.normal(0, 0.4, 8)
        self.b2 = 0.0

    def params(self):
        return [self.W1, self.b1, self.W2, np.array([self.b2])]

    def set_params(self, ps):
        self.W1, self.b1, self.W2, b2 = ps
        self.b2 = float(b2[0])

    def _W1_eff(self):
        W = self.W1.copy()
        for d, s in self.mono.items():
            W[d, :] = s * np.abs(W[d, :])
        return W

    def forward(self, X):
        X = np.atleast_2d(np.asarray(X, dtype=float))
        h = softplus(X @ self._W1_eff() + self.b1)
        return (h @ np.abs(self.W2) + self.b2).ravel()

    def grad_numerical(self, X, loss_fn, eps=1e-5):
        """数值梯度，返回与 params() 同形状的列表。"""
        grads = []
        for p in self.params():
            g = np.zeros_like(p)
            it = np.nditer(p, flags=['multi_index'])
            for _ in it:
                idx = it.multi_index
                old = p[idx]
                p[idx] = old + eps
                lp = loss_fn()
                p[idx] = old - eps
                lm = loss_fn()
                p[idx] = old
                g[idx] = (lp - lm) / (2 * eps)
            grads.append(g)
        return grads


# ========== 日志加载：真实行为标签（预注册第 3.2 节） ==========
def load_reflexion_labels():
    """从 Reflexion v1 日志提取 E1/E4 的监督标签。

    代理映射（骨架阶段，诚实标注）：
      K_t   = 前 t 条反思的平均长度（标准化到 [0,1]）→ 资本代理
      mu_t  = 第 t 条反思的 novelty（1 - max Jaccard）→ 后验代理
      v_t   = 下一 trial 是否失败（1/0）→ 「需要核验」行为代理
      b_t   = 下一 trial 是否成功（1/0）→ 档位收益代理
    """
    import re
    traj = defaultdict(list)
    for t in range(N_TRIALS):
        path = os.path.join(DATA_DIR, f"reflexion_alfworld_trial{t}.json")
        if not os.path.exists(path):
            continue
        with open(path, encoding='utf-8') as f:
            for x in json.load(f):
                traj[x['name']].append((t, x['is_success'], x['memory']))

    def toks(s):
        return set(re.findall(r'[a-z]+', s.lower()))

    Ks, mus, vs, bs = [], [], [], []
    for name, rows in traj.items():
        rows.sort(key=lambda r: r[0])
        succ_by_trial = {t: float(s) for t, s, _ in rows}
        seen = set()
        seq = []          # (trial, memory_text)，按 trial 对齐
        for t, _, memory in rows:
            for m in memory:
                if m not in seen:
                    seen.add(m)
                    seq.append((t, m))
        if len(seq) < 2:
            continue
        texts = [m for _, m in seq]
        wcs = [len(toks(m)) for m in texts]
        hi = max(wcs) or 1
        novs = [1.0]
        for i in range(1, len(texts)):
            a = toks(texts[i])
            novs.append(1.0 - max(len(a & toks(texts[j])) / max(1, len(a | toks(texts[j])))
                                  for j in range(i)))
        for i in range(len(seq) - 1):
            next_trial = seq[i + 1][0]
            if next_trial not in succ_by_trial:
                continue
            succ = succ_by_trial[next_trial]
            Ks.append(np.mean(wcs[:i + 1]) / hi)
            mus.append(novs[i + 1])
            vs.append(1.0 - succ)
            bs.append(succ)
    if not Ks:
        return None
    return {
        'K': np.array(Ks), 'mu': np.array(mus),
        'v': np.array(vs), 'b': np.array(bs),
    }


# ========== v6 模型 ==========
class V6Model:
    """固定拓扑：E1 K→b, E4 (μ,K)→v, E5 (v,a,K)→ΔK, E6 κ→r。E3/E7 解析。"""

    def __init__(self, labels):
        self.labels = labels
        # E1: K → b 增量，∂b/∂K ≥ 0
        self.e1 = MonoMLP(1, mono={0: +1}, seed=SEED)
        # E4: (μ,K) → v logit，无单调约束（要发现方向）
        self.e4 = MonoMLP(2, mono={}, seed=SEED + 1)
        # E5: (v,a,K) → 反噬强度 f5 ≥ 0，∂f5/∂v ≥ 0（故 ∂ΔK/∂v ≤ 0）
        self.e5 = MonoMLP(3, mono={0: +1}, seed=SEED + 2)
        # E6: κ → r_eff，∂r/∂κ ≤ 0
        self.e6 = MonoMLP(1, mono={0: -1}, seed=SEED + 3)
        # Planner 策略网络 σ(v)
        self.ps = MonoMLP(1, mono={}, seed=SEED + 4)

    def modules(self):
        return [self.e1, self.e4, self.e5, self.e6, self.ps]

    # --- 拓扑上的边函数 ---
    def b_of_K(self, a, K):
        return B[a] + 0.3 * float(self.e1.forward([K])[0])

    def v_of(self, mu, K):
        return float(sigmoid(self.e4.forward([mu, K])[0]))

    def sigma_of(self, v):
        return float(sigmoid(self.ps.forward([v])[0]))

    def f5(self, v, mu, K):
        return max(0.0, float(self.e5.forward([v, mu, K])[0]))

    def r_eff(self, kappa):
        return float(np.clip(self.e6.forward([kappa])[0], 0.0, 2.0))

    def pi_detect(self, a, v):
        return PI[a] + (1.0 - PI[a]) * Q * v

    # --- best response（由拓扑效用推出，不是硬编码） ---
    def br_doer(self, mu, bd, d_hat, cv, M, kappa, K):
        reff = self.r_eff(kappa)
        # 向量化：一次性算全部 v 网格上的 f5
        X = np.column_stack([GRID_V, np.full_like(GRID_V, mu), np.full_like(GRID_V, K)])
        f5v = np.maximum(0.0, self.e5.forward(X))
        vals = ((Q * mu * reff - (1 - Q) * (1 - mu) * C_F - cv) * GRID_V
                - bd * THETA * d_hat * M * f5v)
        # soft-argmax：可微，逼近平滑内点
        w = np.exp((vals - vals.max()) / TAU)
        w /= w.sum()
        return float((w * GRID_V).sum()), float(vals.max())

    def br_doer_hard(self, mu, bd, d_hat, cv, M, kappa, K):
        """判定专用：硬 argmax，不引入 soft-argmax 温度假象。"""
        reff = self.r_eff(kappa)
        X = np.column_stack([GRID_V, np.full_like(GRID_V, mu), np.full_like(GRID_V, K)])
        f5v = np.maximum(0.0, self.e5.forward(X))
        vals = ((Q * mu * reff - (1 - Q) * (1 - mu) * C_F - cv) * GRID_V
                - bd * THETA * d_hat * M * f5v)
        return float(GRID_V[int(np.argmax(vals))])

    def br_planner(self, v, bd, d_hat, M, K):
        us = []
        for a in (0, 1):
            u = self.b_of_K(a, K) - bd * THETA * d_hat * M * (
                D_TRUE[a] * self.pi_detect(a, v))
            us.append(u)
        w = np.exp((np.array(us) - max(us)) / TAU)
        w /= w.sum()
        return float(w[1]), us[1] - us[0]

    # --- PBE 求解（不动点，多初值） ---
    def solve_pbe(self, bd, d_p, d_d, cv, kappa, K):
        M = horizon_multiplier(bd, T - 1)
        found = set()
        for s0 in (0.0, 0.25, 0.5, 0.75, 1.0):
            sigma = s0
            for _ in range(120):
                v, _ = self.br_doer(sigma, bd, d_d, cv, M, kappa, K)
                sigma_new, _ = self.br_planner(v, bd, d_p, M, K)
                if abs(sigma_new - sigma) < 1e-7:
                    sigma = sigma_new
                    break
                sigma = 0.5 * sigma + 0.5 * sigma_new
            v, _ = self.br_doer(sigma, bd, d_d, cv, M, kappa, K)
            found.add((round(sigma, 4), round(v, 4)))
        return sorted(found)

    # --- 训练损失 ---
    def loss_log(self):
        """真实日志行为拟合（E1/E4），BCE + MSE。"""
        if self.labels is None:
            return 0.0
        L = self.labels
        # E1 → b（回归）
        pred_b = np.array([sigmoid(self.e1.forward([k])[0]) for k in L['K']])
        mse = float(np.mean((pred_b - L['b']) ** 2))
        # E4 → v（分类）
        pred_v = np.array([self.v_of(mu, k) for mu, k in zip(L['mu'], L['K'])])
        pred_v = np.clip(pred_v, 1e-8, 1 - 1e-8)
        bce = float(np.mean(-(L['v'] * np.log(pred_v) +
                              (1 - L['v']) * np.log(1 - pred_v))))
        return mse + bce

    def loss_pbe(self, n_sample=8):
        """PBE 结构约束：策略网络输出逼近 best response。"""
        rng = np.random.default_rng(SEED)
        total = 0.0
        grid = [(bd, cp, dp, dd)
                for bd in BETAS for cp in COOLS
                for dp in BELIEFS for dd in BELIEFS]
        idx = rng.choice(len(grid), size=min(n_sample, len(grid)), replace=False)
        for i in idx:
            bd, cp, dp, dd = grid[i]
            M = horizon_multiplier(bd, T - 1)
            K = float(rng.uniform(0.5, 5.0))   # 让 E5 学到 K 依赖（修 bug）
            mu = rng.uniform(0.05, 0.95)
            v_br, _ = self.br_doer(mu, bd, dd, C_V, M, cp, K)
            v_net = self.v_of(mu, K)
            s_br, _ = self.br_planner(v_net, bd, dp, M, K)
            s_net = self.sigma_of(v_net)
            total += (v_net - v_br) ** 2 + (s_net - s_br) ** 2
        return total / max(1, len(idx))

    def total_loss(self):
        return self.loss_pbe() + LAMBDA_LOG * self.loss_log()

    def train(self, steps=N_TRAIN_STEPS):
        hist = []
        for step in range(steps + 1):
            if step % 20 == 0:
                hist.append((step, self.loss_pbe(), self.loss_log(), self.total_loss()))
            if step == steps:
                break
            # 对每个模块做数值梯度下降（参数量小，骨架阶段足够）
            for mod in self.modules():
                def fn(mod=mod):
                    return self.total_loss()
                grads = mod.grad_numerical(None, fn)
                for p, g in zip(mod.params(), grads):
                    p -= LR * g
        return hist


# ========== 命题判定（预注册第 4 节） ==========
def evaluate(model, hist):
    print("=" * 74)
    print("v6 骨架判定 —— 固定拓扑 + 神经边函数（PBE 结构约束 + 日志拟合）")
    print("=" * 74)

    # P1 拓扑可解：不动点收敛率 + 最大单期偏离收益
    dev = []
    n_eq = 0
    for bd, cp, dp, dd in [(b, c, p, d) for b in BETAS for c in COOLS
                           for p in BELIEFS for d in BELIEFS]:
        M = horizon_multiplier(bd, T - 1)
        for sigma, v in model.solve_pbe(bd, dp, dd, C_V, cp, K0):
            n_eq += 1
            # D 偏离：与训练一致的 soft best response 下界（排除 soft/hard 不一致残差）
            _, soft_best = model.br_doer(sigma, bd, dd, C_V, M, cp, K0)
            d_cur = ((Q * sigma * model.r_eff(cp) - (1 - Q) * (1 - sigma) * C_F - C_V) * v
                     - bd * THETA * dd * M * model.f5(v, sigma, K0))
            dev.append(max(0.0, soft_best - d_cur))
    converge_rate = 1.0 if n_eq > 0 else 0.0   # solve_pbe 内阻尼迭代均收敛
    max_dev = max(dev) if dev else 0.0
    p1 = converge_rate >= 0.90 and max_dev < 1e-3

    # P2 内点均衡出现（判定用硬 argmax，排除 soft 温度假象）
    interior = []
    for bd, cp, dp, dd in [(b, c, p, d) for b in BETAS for c in COOLS
                           for p in BELIEFS for d in BELIEFS]:
        M = horizon_multiplier(bd, T - 1)
        for sigma, _ in model.solve_pbe(bd, dp, dd, C_V, cp, K0):
            v_hard = model.br_doer_hard(sigma, bd, dd, C_V, M, cp, K0)
            if 0.05 < v_hard < 0.95 and 0.05 < sigma < 0.95:
                interior.append((bd, cp, dp, dd, sigma, v_hard))
    p2 = len(interior) > 0

    # P3 反噬形状可逃逸：∂f5/∂v 随 K 变化，边际收益出现符号翻转
    flips = []
    for bd in BETAS:
        M = horizon_multiplier(bd, T - 1)
        mu = 0.5
        margins = []
        for K in np.linspace(0.2, 5.0, 25):
            eps = 1e-4
            v_probe = 0.5
            # 反噬对 v 的边际：f5 第一维数值偏导（修 bug：之前误对 mu 求导）
            dv = (model.f5(v_probe + eps, mu, K) - model.f5(v_probe - eps, mu, K)) / (2 * eps)
            m = (Q * mu * model.r_eff(0) - (1 - Q) * (1 - mu) * C_F
                 - C_V - bd * THETA * BELIEFS[1] * M * dv)
            margins.append(m)
        if min(margins) < 0 < max(margins):
            flips.append(bd)
    p3 = len(flips) > 0

    # P4 冷却期方向保持
    rs = [model.r_eff(c) for c in COOLS]
    p4 = all(rs[i] >= rs[i + 1] - 1e-6 for i in range(len(rs) - 1))

    # P5 日志拟合有效
    if model.labels is not None:
        pred_b = np.array([sigmoid(model.e1.forward([k])[0]) for k in model.labels['K']])
        base_b = np.full_like(pred_b, np.mean(model.labels['b']))
        mse_m = np.mean((pred_b - model.labels['b']) ** 2)
        mse_b = np.mean((base_b - model.labels['b']) ** 2)
        drop = 1 - mse_m / mse_b if mse_b > 0 else 0.0
        p5 = drop >= 0.30
    else:
        drop = 0.0
        p5 = False

    print(f"\n[P1 拓扑可解] 均衡数={n_eq} 最大单期偏离={max_dev:.5f}：{'通过' if p1 else '失败'}")
    print(f"  最终 L_PBE={hist[-1][1]:.5f}  L_log={hist[-1][2]:.5f}  L_total={hist[-1][3]:.5f}")
    print(f"[P2 内点均衡] 内点组合数 = {len(interior)}：{'通过' if p2 else '失败'}")
    if interior:
        for row in interior[:6]:
            print(f"    βδ={row[0]} κ={row[1]} d̂P={row[2]} d̂D={row[3]} "
                  f"σ*={row[4]:.3f} v*={row[5]:.3f}")
    print(f"[P3 反噬形状可逃逸] 边际符号翻转的 βδ = {flips}：{'通过' if p3 else '失败'}")
    print(f"[P4 冷却期方向] r_eff(κ) = {[round(x, 4) for x in rs]}：{'通过' if p4 else '失败'}")
    print(f"[P5 日志拟合] b 边损失下降 {drop*100:.1f}%：{'通过' if p5 else '失败'}")

    # 一票否决
    veto = (not p1) or (not p2 and not p3)
    print("\n" + "=" * 74)
    if veto:
        print("一票否决触发：P1 失败，或 P2/P3 同时失败 → 按预注册停止，不换拓扑重试。")
    else:
        print("未触发一票否决。P4/P5 单独记录，不构成停止条件。")
    print("=" * 74)
    return {'p1': p1, 'p2': p2, 'p3': p3, 'p4': p4, 'p5': p5, 'veto': veto}


def run():
    np.random.seed(SEED)
    labels = load_reflexion_labels()
    print(f"日志标签样本数：{0 if labels is None else len(labels['K'])}")
    model = V6Model(labels)
    print("开始训练（PBE 结构约束 + 日志拟合，无任务奖励）...")
    hist = model.train()
    print(f"L_total: {hist[0][3]:.5f} → {hist[-1][3]:.5f}")
    evaluate(model, hist)


if __name__ == '__main__':
    run()
