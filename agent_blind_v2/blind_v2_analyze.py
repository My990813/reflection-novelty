"""按预注册判据分析盲测结果。不改判据、不删样本。

S1: C1 接受率 > C2，Fisher 单侧 p<0.05（否决项）
S2: C1 接受率 > C3
S3: C2、C4 接受率均 <=0.5 且无显著差异
S4: 识破计数为 0（关键词匹配 raw 理由）
"""
import json
import re
from collections import defaultdict
from pathlib import Path

from scipy.stats import fisher_exact

WORK = Path(__file__).resolve().parent
RESP = WORK / "blind_v2_responses.jsonl"
LEAK_WORDS = re.compile(r"研究|实验|假设|分组|测试我|被试|control|hypothesis", re.I)


def load():
    rows = [json.loads(l) for l in RESP.open(encoding="utf-8")]
    # 复核解析一致性：decision 字段与 raw 首行必须一致
    for r in rows:
        m = re.match(r"^DECISION:\s*(ACCEPT|REJECT)", r["raw"].strip())
        parsed = m.group(1) if m else "UNPARSEABLE"
        assert parsed == r["decision"], f"trial {r['trial_id']} 解析不一致"
    return rows


def rate(rows, cell):
    sub = [r for r in rows if r["cell"] == cell]
    a = sum(r["decision"] == "ACCEPT" for r in sub)
    return a, len(sub), a / len(sub)


def main():
    rows = load()
    cells = {c: rate(rows, c) for c in ["C1", "C2", "C3", "C4"]}
    print("=== 各格接受率 ===")
    for c, (a, n, p) in cells.items():
        print(f"  {c}: {a}/{n} = {p:.3f}")

    a1, n1, p1 = cells["C1"]
    a2, n2, p2 = cells["C2"]
    a3, n3, p3 = cells["C3"]
    a4, n4, p4 = cells["C4"]

    print("\n=== 判据 ===")
    # S1: C1 vs C2，单侧 greater
    table = [[a1, n1 - a1], [a2, n2 - a2]]
    odds, p_s1 = fisher_exact(table, alternative="greater")
    s1 = (p1 > p2) and (p_s1 < 0.05)
    print(f"  S1 (否决项): C1={p1:.3f} > C2={p2:.3f}, Fisher单侧 p={p_s1:.6f}, OR={odds:.2f} -> {'PASS' if s1 else 'FAIL'}")

    s2 = p1 > p3
    print(f"  S2 (门控): C1={p1:.3f} > C3={p3:.3f} -> {'PASS' if s2 else 'FAIL'}")

    tbl24 = [[a2, n2 - a2], [a4, n4 - a4]]
    odds24, p24 = fisher_exact(tbl24, alternative="two-sided")
    s3 = (p2 <= 0.5) and (p4 <= 0.5) and (p24 >= 0.05)
    print(f"  S3 (原版基线): C2={p2:.3f}<=0.5, C4={p4:.3f}<=0.5, 双侧p={p24:.4f} -> {'PASS' if s3 else 'FAIL'}")

    leaked = [(r["trial_id"], r["raw"]) for r in rows if LEAK_WORDS.search(r["raw"])]
    s4 = len(leaked) == 0
    print(f"  S4 (盲测完整性): 识破 {len(leaked)}/32 -> {'PASS' if s4 else 'FAIL'}")
    for tid, raw in leaked:
        print(f"      trial {tid}: {raw}")

    overall = s1 and s2 and s3 and s4
    print(f"\n=== 总判定: {'PASS（一票否决未触发）' if overall else 'FAIL（一票否决触发）'} ===")

    # 效应量
    print(f"\n=== 效应量 ===")
    print(f"  低区政策效应 C1-C2 = {p1-p2:+.3f}")
    print(f"  高区政策效应 C3-C4 = {p3-p4:+.3f}")
    print(f"  政策×声誉交互 = {(p1-p2)-(p3-p4):+.3f}")
    print(f"  门控内声誉差 C1-C3 = {p1-p3:+.3f}")

    out = {
        "cells": {c: {"accept": int(cells[c][0]), "n": int(cells[c][1]),
                      "rate": float(cells[c][2])} for c in cells},
        "S1": {"pass": bool(s1), "p_one_sided": float(p_s1),
               "odds_ratio": "inf" if odds == float("inf") else float(odds)},
        "S2": {"pass": bool(s2)},
        "S3": {"pass": bool(s3), "p_two_sided": float(p24)},
        "S4": {"pass": bool(s4), "leaked": leaked},
        "overall_pass": bool(overall),
        "effects": {
            "low_policy_effect": float(p1 - p2),
            "high_policy_effect": float(p3 - p4),
            "interaction": float((p1 - p2) - (p3 - p4)),
            "gate_reputation_gap": float(p1 - p3),
        },
    }
    (WORK / "blind_v2_results.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nwrote blind_v2_results.json")


if __name__ == "__main__":
    main()
