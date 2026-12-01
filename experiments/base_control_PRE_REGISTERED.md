# Base-run 对照实验：novelty 效应是反思机制还是任务难度？（预注册）

写于 2026-12-01，运行对照统计之前。判据在此锁定。

## 一、问题与逻辑

v2 在 Reflexion 组发现：反思新颖度 novelty 与挣扎轮次强负相关（ρ=−0.758），且 novelty 随反思序号 100% 下降。但有一个混杂没排除：

> 134 env 共享同一 LLM，"反思重复 + 挣扎久"可能只反映**任务难度**（任务太难 → 反复失败 → 反思车轱辘话），与"反思机制是否生效"无关。

**对照设计**：Reflexion 原始数据包含两组同任务、同 LLM 的运行：
- `base_run_logs`（Base 组）：反思文本被写入但不作为记忆传给下一轮 → 反思机制关闭
- `reflexion_run_logs`（Reflexion 组）：反思文本作为记忆传给下一轮 → 反思机制开启

两组都写了反思文本（distinct 文本交集仅 49/170，是独立运行），所以 novelty 在两组都能算。

**因果识别逻辑**：如果 novelty 效应主要反映任务难度，两组都该有相近强度的效应；如果它反映反思机制，则只在 Reflexion 组出现（或显著更强）。

## 二、数据与方法（控制不对称）

- Base 组 7 轮（trial0–6），Reflexion 组 15 轮（trial0–14）→ **共同窗口取 trial0–6**（两组都有）
- 每组 134 env，按 env 名对齐（同 env 名 = 同任务难度）
- novelty 计算与 v2 完全相同：1 − max Jaccard(本条, 之前所有条)，第一条=1.0
- 链级量：
  - `nov_mean` = 该 env 所有反思的 novelty 均值
  - `nov_slope` = novelty 随反思序号的线性斜率
  - `n_fail` = trial0–6 内的失败次数

## 三、预注册命题（看到结果前锁定）

- **C1 组间成功率差异**（ sanity check）：Reflexion 组在 trial0–6 的累计成功率 > Base 组。已知 trial6: Base 75% vs Reflexion 92%。
- **C2 novelty 效应在 Reflexion 组存在**：Reflexion 组 `nov_mean` 与 `n_fail` 的 Spearman ρ < −0.25。
- **C3 任务难度混杂检验（核心）**：Base 组 `nov_mean` 与 `n_fail` 的 Spearman ρ 的绝对值 **小于** Reflexion 组，差 > 0.15。
  - 若 Base 组也有强负相关（|ρ| 接近 Reflexion）→ 说明 novelty 主要反映任务难度，混杂未排除
  - 若 Reflexion 组显著更强 → 说明 novelty 效应依赖反思机制，因果识别成立
- **C4 novelty 退化方向**：两组 `nov_slope < 0` 的比例都 > 60%（若 Base 也成立，说明"越反思越重复"是任务难度驱动，不是反思机制驱动）。

## 四、判定与红线

- C2 且 C3 成立 = 因果识别初步支持（novelty 效应依赖反思机制）
- C3 失败 = 混杂未排除，如实报告
- 不事后改窗口、不改阈值、不换指标
- 共同窗口 7 轮比 v2 的 15 轮短，功效有限，结论标注探索性

## 五、局限（预先声明）

- 两组是独立运行，同 env 名同任务但轨迹不同，不能对环境噪声完全配对
- Base 组反思不传下去，但仍写反思——它的"novelty 下降"可能只是重复同一任务内的失败模式
- 7 轮窗口短，n_fail≥4 的 env 少，C4 功效有限
