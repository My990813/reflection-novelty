"""Demo: replay real Reflexion reflection logs through the novelty detector.

No LLM calls, no API key, CPU-only. Shows:
  1. Per-agent novelty traces (escaped vs stuck agents)
  2. When the stagnation alert fires
  3. Aggregate statistics matching the paper

Usage:
    python demo.py [--data-dir PATH]
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "novelty_detector"))
from novelty_detector import NoveltyDetector, jaccard

DEFAULT_DATA = Path(__file__).resolve().parent.parent / "data_cache"
N_TRIALS = 15


def load_env_reflections(data_dir: Path) -> tuple[dict, dict]:
    """Return {env: (successes, distinct_reflections_in_order)}."""
    traj = defaultdict(list)
    for t in range(N_TRIALS):
        p = data_dir / f"reflexion_alfworld_trial{t}.json"
        if not p.exists():
            raise FileNotFoundError(f"missing {p}; see README for download instructions")
        for x in json.load(open(p)):
            traj[x["name"]].append((t, x["is_success"], x["memory"]))
    out = {}
    for name, v in traj.items():
        v.sort(key=lambda r: r[0])
        seen, seq = set(), []
        for _, _, mem in v:
            for m in mem:
                if m not in seen:
                    seen.add(m)
                    seq.append(m)
        out[name] = (v, seq)
    return out


def ascii_chart(values: list[float], width: int = 50) -> str:
    if not values:
        return "(no data)"
    lines = []
    lo, hi = min(values), max(values)
    span = hi - lo if hi > lo else 1
    for i, v in enumerate(values):
        bar = int((v - lo) / span * width)
        lines.append(f"  r{i}: {'#' * max(1, bar):<{width}} {v:.3f}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--show", type=int, default=3, help="number of example agents to show")
    args = ap.parse_args()

    data = load_env_reflections(args.data_dir)
    print(f"Loaded {len(data)} agents from Reflexion logs\n")

    # Find example agents: one that escaped quickly, one that struggled a lot
    def n_fail(name):
        v, seq = data[name]
        return len(seq)

    sorted_by_fail = sorted(data.keys(), key=n_fail)
    examples = [sorted_by_fail[0], sorted_by_fail[len(sorted_by_fail) // 2], sorted_by_fail[-1]]

    print("=" * 70)
    print("EXAMPLE 1: Agent that escaped immediately (no reflections)")
    print("=" * 70)
    name = examples[0]
    v, seq = data[name]
    d = NoveltyDetector()
    d.add_many(seq)
    print(f"  {name}: {len(seq)} reflections, {sum(1 for _,s,_ in v if s)}/{len(v)} trials won")
    print(f"  detector: {d.summary()['n_reflections']} reflections -> stagnating={d.is_stagnating()}")

    print("\n" + "=" * 70)
    print("EXAMPLE 2: Agent that struggled then escaped")
    print("=" * 70)
    escape = None
    for n in sorted_by_fail:
        v, seq = data[n]
        if 2 <= len(seq) <= 5:
            escape = n
            break
    if escape:
        v, seq = data[escape]
        d = NoveltyDetector()
        d.add_many(seq)
        print(f"  {escape}: {len(seq)} reflections, novelty trace:")
        print(ascii_chart(d.novelties))
        s = d.summary()
        print(f"  mean novelty={s['mean_novelty']:.3f}  recent slope={s['recent_slope']:.3f}  stagnating={s['stagnating']}")

    print("\n" + "=" * 70)
    print("EXAMPLE 3: Heavily struggling agent (detector should fire)")
    print("=" * 70)
    name = examples[-1]
    v, seq = data[name]
    d = NoveltyDetector()
    d.add_many(seq)
    print(f"  {name}: {len(seq)} reflections, novelty trace:")
    print(ascii_chart(d.novelties))
    s = d.summary()
    print(f"  mean novelty={s['mean_novelty']:.3f}  overall slope={s['overall_slope']:.3f}  low streak={s['low_streak']}  stagnating={s['stagnating']}")
    print(f"  -> detector fires: {s['stagnating']} (agent is repeating itself)")

    # Aggregate
    print("\n" + "=" * 70)
    print("AGGREGATE (all 134 agents)")
    print("=" * 70)
    stale_count = 0
    with_multi = 0
    for name, (v, seq) in data.items():
        if len(seq) < 2:
            continue
        with_multi += 1
        d = NoveltyDetector()
        d.add_many(seq)
        if d.is_stagnating():
            stale_count += 1
    print(f"  agents with >=2 reflections: {with_multi}")
    print(f"  detectors fired (stagnating): {stale_count}/{with_multi} = {stale_count/with_multi:.1%}")

    # Escape vs no-escape success stats
    n_escape = sum(1 for v, _ in data.values() if any(s for _, s, _ in v))
    print(f"  agents that eventually succeeded: {n_escape}/{len(data)} = {n_escape/len(data):.1%}")
    print("\nDemo complete. Tool is framework-agnostic: feed it any list of reflection strings.")


if __name__ == "__main__":
    main()
