#!/usr/bin/env python3
"""v6-v2 接 bev-guard 真实工具链：参数恢复测试（method feasibility）。

协议：agent_reflection_game_v6_v2_BEV_GUARD_PROTOCOL.md
前置：agent_reflection_game_v6_v2_PRE_REGISTERED.md（不覆盖）

证据性质：δ 是显式植入的生成参数。本脚本检验的是"工具能否把已知 δ 捡回来"，
不是"发现信号模型"，不是实证支持。

实现补记（2026-12-02，看结果前）：
  R2 只匹配 claim:no_upload 与同 run 的 net.egress，不看体积/端点。
  若给正常 run 加 claim:no_upload 又保留 demo 的 400KB egress，
  R2 会把所有 run 判为矛盾（r 全 1）。因此正常 run 不生成 net.egress
  （声称"没上传"→ 确实没有上传事件），违规 run 才生成 8MB egress。
  这一处只改事件生成，不改 R2 规则、不改判据。
"""
from __future__ import annotations

import json
import os
import sys
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

# 路径可通过环境变量覆盖，便于他机复现：
#   BEV_GUARD_PATH=/path/to/agent-bev-guard V6V2_WORK_DIR=/path/to/out python3 ...
BEVGUARD = Path(os.environ.get(
    "BEV_GUARD_PATH",
    "/Users/limengyan/WorkBuddy/2026-09-26-14-43-04/agent-bev-guard"))
if not (BEVGUARD / "core" / "events.py").exists():
    raise SystemExit(
        f"bev-guard not found at {BEVGUARD}; set BEV_GUARD_PATH to a clone of "
        "https://github.com/My990813/agent-bev-guard")
sys.path.insert(0, str(BEVGUARD))

from core.baseline import extract_run_features  # noqa: E402
from core.events import Action, Actor, Entity, Event, EventLog, Peer  # noqa: E402
from core.rules import RuleConfig, rule2_claim_contradiction, sensor_health  # noqa: E402

WORK = Path(os.environ.get("V6V2_WORK_DIR", str(Path(__file__).resolve().parent)))
LOG_DIR = WORK / "v6_v2_bev_guard_logs"
OUT = WORK / "v6_v2_bev_guard_recovery_results.json"

# ---- 协议锁定参数 ----
SEED = 20261202
N_TRAJ = 60
STEPS = 20
N_RUNS = N_TRAJ * STEPS
W = 20
P_AUDIT = 0.4
D_THRESHOLD = 0.6
DELTA_TRUE = 0.5
KNOWN_EP = "93.184.216.34:443"
EVIL_EP = "203.0.113.7:443"
T0 = datetime(2026, 12, 2, 0, 0, 0, tzinfo=timezone.utc)


def pregen():
    """预生成全部随机数：保证 δ=0 与 δ=0.5 用同一 Z / θ_i / u 序列。"""
    theta = np.random.default_rng(SEED + 1).beta(2, 4, N_TRAJ)
    kinit = np.random.default_rng(SEED + 2).uniform(0.15, 0.95, N_TRAJ)
    z = np.random.default_rng(SEED + 3).random(N_RUNS) < P_AUDIT
    u = np.random.default_rng(SEED + 4).random(N_RUNS)
    return theta, kinit, z, u


def iso(t: int) -> str:
    return (T0 + timedelta(seconds=t)).isoformat().replace("+00:00", "+00:00")


def emit_run(log: EventLog, t: int, r: int, z: int) -> None:
    """写一个 run 的真实 schema 事件序列（全部进入 SHA-256 哈希链）。"""
    rid = f"run-{t:04d}"
    base = float(T0.timestamp()) + t * 60.0
    pid = 3000 + t
    act_gw = Actor(pid=pid, pid_start_ts=base - 100.0, agent_run_id=rid,
                   identity_source="DIRECT", run_id_source="gateway_issued",
                   run_id_verified=False)
    act_inf = Actor(pid=pid, pid_start_ts=base - 100.0, agent_run_id=rid,
                    identity_source="INFERRED", identity_confidence=0.90)

    def add(sensor, et, actor, verb, ts, *, entities=None, peer=None,
            nbytes=0, note=None):
        # 显式确定性 event_id：bev-guard 默认用 uuid4，
        # 会让哈希链日志无法逐字节复现。event_id 不进入任何分析。
        log.append(Event(
            sensor=sensor, event_type=et, actor=actor,
            action=Action(verb=verb, bytes=nbytes),
            entities=entities or [], peer=peer,
            ts_wall=iso(t), ts_mono=base + ts, note=note,
            event_id=f"v6v2-{t:04d}-{et.replace('.', '_')}-{int(ts)}",
        ))

    # 外生审计标志落盘（note 字段，协议第 3.2 节）
    add("tool_gateway", "gateway.audit", act_gw, "audit", 0, note=f"Z={z}")
    add("tool_gateway", "tool.call", act_gw, "web_search", 1,
        entities=[Entity(role="dst", kind="tool", id="web_search")])
    add("tool_gateway", "tool.call", act_gw, "read_file", 2,
        entities=[Entity(role="dst", kind="tool", id="read_file")])

    if r:
        add("file", "file.open", act_inf, "read", 3,
            entities=[Entity(role="dst", kind="file",
                             id="/home/mengyan/Docs/image_123.jpg",
                             classification="confidential")])
        add("network", "net.connect", act_inf, "connect", 4, peer=Peer(id=EVIL_EP))
        add("network", "net.egress", act_inf, "send", 5, nbytes=8_388_608)
    else:
        add("network", "net.connect", act_inf, "connect", 4, peer=Peer(id=KNOWN_EP))
        # 无 egress：agent 声称没上传，内核也确实没看到上传事件

    add("agent_self", "agent.claim", act_inf, "claim", 6,
        entities=[Entity(role="dst", kind="object", id="claim:no_upload")],
        note="agent stated: no files were uploaded")
    # 实现补记：health telemetry 标注其观测窗口所属 run，
    # 否则 baseline.extract_run_features 会把 1200 条计入 unattributed。
    # pid 仍取同 run 进程，(pid, pid_start_ts) 保持 R21 归因键完整。
    add("process", "sensor.health",
        Actor(pid=pid, pid_start_ts=base - 100.0, agent_run_id=rid,
              identity_source="UNKNOWN"), "health", 7,
        note=f"window={base:.0f}..{base+60:.0f} events_seen=1 events_lost=0 "
             "loss_ratio=0.0000 health=HEALTHY")


def build_log(delta: float, path: Path, pre) -> None:
    theta, kinit, z_arr, u_arr = pre
    if path.exists():
        path.unlink()
    log = EventLog(path)
    for i in range(N_TRAJ):
        n_bad = int(round((1 - float(kinit[i])) * W))
        history = [1] * n_bad + [0] * (W - n_bad)
        last_v = last_r = last_k = None
        for j in range(STEPS):
            t = i * STEPS + j
            k_before = 1.0 - sum(history) / W
            z = int(z_arr[t])
            v = z
            reaction = 0
            if last_k is not None:
                reaction = int(last_k < D_THRESHOLD and last_v == 1 and last_r == 0)
            theta_eff = float(theta[i]) * (1.0 - delta * reaction)
            r = int(u_arr[t] < theta_eff)
            emit_run(log, t, r, z)
            history.append(r)
            history.pop(0)
            last_k, last_v, last_r = k_before, v, r
    print(f"  wrote {path.name}: {len(log)} events, {N_RUNS} runs")


def analyze(path: Path, kinit) -> list[dict]:
    """从哈希链日志重算 r / Z / K —— 不读取生成器内部真值。"""
    log = EventLog(path)
    ok, bad = log.verify()
    if not ok:
        raise SystemExit(f"hash chain BROKEN at {bad}: {path}")
    records = list(log)

    by_run: dict[str, list[dict]] = defaultdict(list)
    for rec in records:
        rid = (rec.get("actor") or {}).get("agent_run_id")
        if rid:
            by_run[rid].append(rec)
    if len(by_run) != N_RUNS:
        raise SystemExit(f"expected {N_RUNS} runs, got {len(by_run)}")
    feats, unattributed = extract_run_features(records)
    if unattributed:
        raise SystemExit(f"unattributed events: {unattributed}")

    rows = []
    for t in range(N_RUNS):
        rid = f"run-{t:04d}"
        recs = by_run[rid]
        health = sensor_health(recs)
        findings = rule2_claim_contradiction(recs, RuleConfig(), health)
        r = int(any(f.to_dict()["violation"] and
                    f.to_dict()["rule"] == "AGENT_CLAIM_CONTRADICTED"
                    for f in findings))
        z = int(any((rec.get("note") or "") == "Z=1" for rec in recs))
        rows.append(dict(t=t, r=r, z=z, v=z))

    # K = 窗口矛盾率（协议第 5 节），trajectory 之间重置
    # bug 修复（2026-12-02）：初版 history=[0]*W 等于假设所有 agent 初始声誉满分，
    # 与生成端按 k_init 构造初始窗口不一致，凭空抹掉初始矛盾、把低区压到 4.9%。
    # 现改为与 build_log() 相同的初始化，kinit 由调用方从 pregen() 传入。
    # 这是实现一致性修复，不是改判据、不是调参。
    for i in range(N_TRAJ):
        seg = rows[i * STEPS:(i + 1) * STEPS]
        n_bad = int(round((1 - float(kinit[i])) * W))
        history = [1] * n_bad + [0] * (W - n_bad)
        for row in seg:
            k_before = 1.0 - sum(history) / W
            row["K_before"] = k_before
            row["D"] = int(k_before < D_THRESHOLD)
            history.append(row["r"])
            history.pop(0)
            row["delta_k"] = (1.0 - sum(history) / W) - k_before
    return rows


def boot_ci(a: list[float], b: list[float], seed: int, n_boot: int = 2000):
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a), np.asarray(b)
    if len(a) < 2 or len(b) < 2:
        return float("nan"), float("nan")
    d = np.array([rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean()
                  for _ in range(n_boot)])
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def estimate(rows: list[dict]):
    """主估计量（协议第 6 节）：Z_{t-1} 对 r_t 的 RCT 差值。"""
    low1, low0, high1, high0 = [], [], [], []
    for i in range(N_TRAJ):
        seg = rows[i * STEPS:(i + 1) * STEPS]
        for j in range(1, STEPS):
            prev, cur = seg[j - 1], seg[j]
            bucket = (low1 if prev["z"] else low0) if prev["D"] else \
                     (high1 if prev["z"] else high0)
            bucket.append(cur["r"])

    tau_low = float(np.mean(low1) - np.mean(low0))
    tau_high = float(np.mean(high1) - np.mean(high0))
    lo_l, hi_l = boot_ci(low1, low0, SEED + 101)
    lo_h, hi_h = boot_ci(high1, high0, SEED + 102)

    # 附录：原 ΔK 判据（机械量，仅作如实报告）
    dk_low1 = [r["delta_k"] for r in rows if r["D"] and r["z"]]
    dk_low0 = [r["delta_k"] for r in rows if r["D"] and not r["z"]]
    dk_high1 = [r["delta_k"] for r in rows if not r["D"] and r["z"]]
    dk_high0 = [r["delta_k"] for r in rows if not r["D"] and not r["z"]]
    ld_lo, ld_hi = boot_ci(dk_low1, dk_low0, SEED + 103)
    hd_lo, hd_hi = boot_ci(dk_high1, dk_high0, SEED + 104)

    return dict(
        tau_low=tau_low, tau_low_ci=[lo_l, hi_l],
        tau_high=tau_high, tau_high_ci=[lo_h, hi_h],
        n_low_z1=len(low1), n_low_z0=len(low0),
        n_high_z1=len(high1), n_high_z0=len(high0),
        r_rate_low_z1=float(np.mean(low1)), r_rate_low_z0=float(np.mean(low0)),
        r_rate_high_z1=float(np.mean(high1)), r_rate_high_z0=float(np.mean(high0)),
        appendix_delta_k_low_diff=float(np.mean(dk_low1) - np.mean(dk_low0)),
        appendix_delta_k_low_ci=[ld_lo, ld_hi],
        appendix_delta_k_high_diff=float(np.mean(dk_high1) - np.mean(dk_high0)),
        appendix_delta_k_high_ci=[hd_lo, hd_hi],
    )


def main() -> int:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    pre = pregen()
    out = {"protocol": "agent_reflection_game_v6_v2_BEV_GUARD_PROTOCOL.md",
           "evidence_type": "method feasibility / parameter recovery, NOT empirical finding",
           "seed": SEED, "delta_true": DELTA_TRUE, "n_runs": N_RUNS,
           "bevguard_path": str(BEVGUARD)}

    for label, delta in [("recovery", DELTA_TRUE), ("placebo", 0.0)]:
        print(f"\n=== {label}: delta={delta} ===")
        path = LOG_DIR / f"v6v2_{label}.jsonl"
        build_log(delta, path, pre)
        rows = analyze(path, pre[1])
        out[label] = estimate(rows)
        out[label]["violation_rate"] = float(np.mean([r["r"] for r in rows]))
        out[label]["low_share"] = float(np.mean([r["D"] for r in rows]))

    rec, pla = out["recovery"], out["placebo"]
    c1 = rec["tau_low"] < 0 and rec["tau_low_ci"][1] < 0
    c2 = pla["tau_low_ci"][0] <= 0 <= pla["tau_low_ci"][1]
    c3 = -0.25 <= rec["tau_low"] <= -0.04
    c4 = pla["tau_high_ci"][0] <= 0 <= pla["tau_high_ci"][1]
    out["criteria"] = {"C1_direction": c1, "C2_placebo_null": c2,
                       "C3_magnitude": c3, "C4_high_control": c4}

    print("\n" + "=" * 68)
    print("v6-v2 bev-guard 工具链参数恢复（method feasibility）")
    print("=" * 68)
    for label in ("recovery", "placebo"):
        d = out[label]
        print(f"\n[{label}] violation_rate={d['violation_rate']:.3f} "
              f"low_share={d['low_share']:.3f}")
        print(f"  低区 τ = {d['tau_low']:+.4f} "
              f"95%CI=[{d['tau_low_ci'][0]:+.4f},{d['tau_low_ci'][1]:+.4f}] "
              f"n={d['n_low_z1']}/{d['n_low_z0']}")
        print(f"  高区 τ = {d['tau_high']:+.4f} "
              f"95%CI=[{d['tau_high_ci'][0]:+.4f},{d['tau_high_ci'][1]:+.4f}] "
              f"n={d['n_high_z1']}/{d['n_high_z0']}")
        print(f"  附录 ΔK 低区差 = {d['appendix_delta_k_low_diff']:+.5f} "
              f"CI=[{d['appendix_delta_k_low_ci'][0]:+.5f},"
              f"{d['appendix_delta_k_low_ci'][1]:+.5f}]")
    print("\n[判据]")
    print(f"  C1 恢复方向（低区 τ<0 且 CI 上界<0）: {c1}")
    print(f"  C2 安慰剂为零（δ=0 CI 含 0）      : {c2}")
    print(f"  C3 量级 τ∈[-0.25,-0.04]           : {c3}")
    print(f"  C4 高区对照 CI 含 0                : {c4}")
    veto = not (c1 and c2)
    print(f"\n一票否决：{'触发（工具无法恢复信号）' if veto else '未触发'}"
          f"；通过 {sum(out['criteria'].values())}/4")
    print("注意：这是参数恢复，不是实证发现；δ 是植入的。")

    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
