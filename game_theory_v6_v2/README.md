# v6-v2：接 bev-guard 工具链的参数恢复测试（修正版，4/4 通过）

**证据性质：method feasibility / 参数恢复。δ=0.5 是显式植入的生成参数，
不是实证发现，不构成"信号模型为真/为假"的证据。**

## 结论

按锁定的 C1–C4 判据 **4/4 通过，一票否决未触发**：
低区 τ=−0.2448（95%CI=[−0.3444,−0.1468]），安慰剂 τ=−0.1061（CI 含 0），
高区 τ=−0.0079（CI 含 0）。置换检验恢复组 p<0.0001。

**如实记录**：安慰剂置换检验 p=0.0480 边缘显著（bootstrap CI 仍含 0，
协议判据通过），说明安慰剂并非完全干净，引用时必须写明。

初版曾报一票否决失败，原因是分析脚本把初始 history 写成全 0、
与生成端按 `k_init` 构造的窗口不一致，把低区覆盖从 24.4% 误算为 3.9%。
修复仅改 `analyze()` 的初始化一行 + 传参，未改任何预注册参数或判据。
初版失败记录保留在 `v6_v2_bev_guard_results.md` 第 5 节，供审计。

## 文件

| 文件 | 说明 |
|---|---|
| `agent_reflection_game_v6_v2_BEV_GUARD_PROTOCOL.md` | 接数据协议补记（含 bug 修复补记第 11 节） |
| `v6_v2_bev_guard_recovery.py` | 参数恢复脚本（真实调用 EventLog / R2 / baseline） |
| `v6_v2_bev_guard_diagnose.py` | 只读诊断，不改判据 |
| `v6_v2_bev_guard_recovery_results.json` | 修正版全部数值输出 |
| `v6_v2_bev_guard_results.md` | 完整结果 + 初版失败审计链 |
| `SHA256SUMS.txt` | 两份哈希链日志的校验和（日志不入 git，约 6.1MB/份） |

## 复现

```bash
git clone https://github.com/My990813/agent-bev-guard.git /path/to/agent-bev-guard
export BEV_GUARD_PATH=/path/to/agent-bev-guard
export V6V2_WORK_DIR=/path/to/output
python3 v6_v2_bev_guard_recovery.py
python3 v6_v2_bev_guard_diagnose.py
```

固定种子 20261202；`pregen()` 预生成 Z / θ_i / u，保证 δ=0 与 δ=0.5
使用同一随机序列。显式确定性 `event_id`（不进入分析）保证日志逐字节可复现，
可对 `SHA256SUMS.txt` 核验。

## 与其他工作的关系

- `../game_theory_v7/`：拆账户 ρ 路径，D1–D5 全过，独立工作。
- v6 原版一票否决结论不变；v6-v2 合成参数恢复 4/5 不变。
- 本目录是 v6-v2 从抽象 numpy 数据走向真实审计日志的第一步。
  结果只证明工具可恢复植入参数，不证明机制为真。
