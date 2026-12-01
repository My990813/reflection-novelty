# Negative Results

Recorded so the positive findings can be read with correct boundary conditions.

## 1. Synthetic agent-reflection experiments (4 rounds, all falsified)

Four pre-registered simulations tested whether a Nishizaki–Sakawa "degree of attainment" equilibrium could model reflection stopping between "today's agent" and "yesterday's agent". All were falsified or collapsed to corner solutions:

- Round 1 (static skill task): attainment AUC 0.7458 vs optimal fixed 0.7614, d = −2.07.
- Round 2 (non-stationary + gains baseline): AUC 0.5961 vs 0.6047, d = −0.53.
- Round 3 (pre-registered opposed preferences): diff = +0.100, d = 0.019, below threshold.
- Round 4 (information-complement + state alternation): diff = −0.700, d = −0.154; Oracle = grid-optimal = 50.45, showing no headroom for dynamic strategies.

Root causes: reward structure did not support the nominal conflict; memory was structurally noisier than direct observation; incentive violated subgame perfection. We stopped after round 4 rather than tuning parameters into a positive result.

## 2. BenchTrace short-horizon test: 0/4

Dataset `huangjh16/BenchTrace` (ACL 2026), 69 five-round chains. Pre-registered test with an external-diagnosis-based depth metric:
- H1 two trajectory classes coexist: 95.7% high-relapse vs 4.3% low-relapse (fail).
- H2/H3/H4 correlations all positive (+0.478, +0.220, +0.165) where negative was predicted (fail).

Diagnosis: 67/69 chains never succeed (no successful side of bistability), and `diagnosis` is written by an external annotator, not the agent. Both issues make it unsuitable for this hypothesis. We did not switch datasets to rescue the result.

## 3. v1 saturated dictionary: 1/4

First Reflexion test used a 7-term binary keyword dictionary for reflection depth. 88.8% of reflections hit ≥4/7 terms → depth = 1.0 with zero variance. Result: H1 pass, H2 ρ = nan, H3 ρ = −0.120, H4 trend ≈ 0. This is a measurement-tool failure, not model disconfirmation, and motivated the continuous novelty metric in v2.

## 4. Model P4: intervention window fails

The one-dimensional deterministic state model cannot produce "early intervention works, late intervention fails": moving s across the critical point flips the trajectory at any time. We did not add a second state variable to rescue this proposition.

## Why we report these

They define the boundary conditions. The positive findings hold only for: continuous novelty metrics, on Reflexion-style self-generated reflection logs, interpreted as exploratory correlations—not for external diagnosis text, not as a game between strategic selves, and not as confirmatory causal evidence.
