# v6-v2：接 bev-guard 工具链的参数恢复测试（失败）

**证据性质：method feasibility / 参数恢复。δ=0.5 是显式植入的生成参数，
不是实证发现，不构成"信号模型为真/为假"的证据。**

## 结论

一票否决触发（C1 失败）。点估计方向、量级、安慰剂、高区对照均通过，
唯一失败是低区 95%CI 未排除 0。诊断确认原因是**预注册的低区覆盖率估算错误**
（实际 3.9%，预期约 50%；需每组约 863 样本，实际 15/30），
不是实现 bug（reaction 67 次全在低区触发），不是植入机制缺失。

## 文件

| 文件 | 说明 |
|---|---|
| `agent_reflection_game_v6_v2_BEV_GUARD_PROTOCOL.md` | 接数据协议补记，写于看结果之前 |
| `v6_v2_bev_guard_recovery.py` | 参数恢复脚本（真实调用 EventLog / R2 / baseline） |
| `v6_v2_bev_guard_diagnose.py` | 只读失败诊断，不改判据 |
| `v6_v2_bev_guard_recovery_results.json` | 全部数值输出 |
| `v6_v2_bev_guard_results.md` | 完整结果与下一步选项 |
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
- 本目录是 v6-v2 从抽象 numpy 数据走向真实审计日志的第一步，结果失败，如实归档。
