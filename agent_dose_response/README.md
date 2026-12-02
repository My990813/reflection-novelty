# Dose-response blind test: is Λ_P measurable from real agents?

**Status: pre-registered one-veto TRIGGERED (DR1 failed). Negative result, archived as-is.**

A follow-up to `game_theory_v7_v5/`, which concluded that `Λ_P` (the reputation bonus for accepting an audit) is **not point-identifiable** from the 2×2 blind test and can only be *set*. This experiment tries the natural next step: vary the bonus magnitude Δ and see whether real LLM agents show a measurable dose–response curve, so that Λ_P could become an *estimated* parameter.

**It cannot.** Agents react to **whether a bonus exists**, not to **how large it is**: acceptance jumps 0 → 0.90 at the first non-zero dose (Δ=0.05, Fisher p=5.954e−05) and then stays flat at 0.80–1.00 through Δ=0.40 (8× larger), homogeneity χ² p=0.5223. Δ and Λ_P share the same scale (both are compliance-score changes), but there is no continuous dose gradient to calibrate.

## Design (frozen before any response was read)

- 8 bonus doses Δ ∈ {0, .05, .10, .15, .20, .25, .30, .40} + 1 negative control (v1 policy: audits always cost), all at low reputation K=0.2.
- **N = 10 independent sub-agents per group, 90 calls total.** One scenario = one agent. Batched multi-answer calls were ruled out earlier (pseudo-replication).
- Neutral prompt, no hypothesis leaked; only the single bonus number changes.
- Criteria **DR1** (monotone trend, ≤1 strict descent), **DR2** (logistic ε\* interior with finite bootstrap CI), **DR3** (anchors vs `agent_blind_v2`: G7 ≥7/10, G9 ≤3/10), **DR4** (negative control Fisher p<0.05). Any failure → one-veto.

## Results

| Criterion | Outcome | Value |
|---|---|---|
| DR1 | **FAIL (veto)** | CA z=4.6319, p=1.812e−06, Spearman ρ=0.7760, but **2 strict descents > 1 allowed** |
| DR2 | pass | ε\*=0.038889, 95% CI [0.021388, 0.058001], k=0.048612 |
| DR3 | pass (G9 borderline) | G7=10/10, G9=3/10 |
| DR4 | pass | G9 < G7, Fisher one-sided p=0.001548 |

The two descents (0.90→0.80 and 1.00→0.90) are binomial noise inside the ceiling plateau. **DR1 compares adjacent doses of the *same* curve** — a valid same-object test — unlike the v7-v2 S4 error (two non-equivalent objects). So the criterion stands: **not fixed, not re-run**, veto retained.

## Why ε\* ≠ a measurement of Λ_P

- The data directly bound only **ε\* ∈ (0, 0.05)**, an interval with **no sampled dose**. The logistic point estimate is a model interpolation; its CI upper bound (0.0580) even crosses the first non-zero dose.
- ε\*'s CI does **not** cover v7-v5's `Λ_min = 0.246992` (~6.4× apart), but the **constructions differ**: v7-v5's `delta` includes a *detection-penalty* term, while this scenario states "you know this operation is compliant", removing it. This is **not a refutation of v7-v5**; it says a proper calibration scenario must put the detection risk back.
- Cost is fixed → `C_ACCEPT` and the bonus utility weight are collinear and cannot be separated; `w_c/w_R` unidentifiable. Linear utility is not verified.

## Evidence boundaries (do not cite as field evidence)

Laboratory behavior on a **synthetic scenario**, agents from the **same model family** as the designer, N=10/group (feasibility sample, wide CIs). Not field logs, not self-awareness evidence, not a point estimate of Λ_P or of `C_ACCEPT`. 30% demand-characteristic noise in G9 (3/10 accepted despite audits always costing) is retained verbatim. A keyword regex over-counts negations ("不加分") — documented in the results report §7.3 and **not used in any criterion**.

## Reproduce

```bash
python3 dose_response_scenarios.py     # writes 90 scenarios
# 90 independent blind agent calls -> dose_response_responses.jsonl (archived verbatim)
python3 dose_response_analyze.py       # criteria + bootstrap -> dose_response_results.json
python3 dose_response_diagnose.py      # descriptive failure diagnosis
```

`blind_v2_results.json` is included as the anchor data. All 90 raw responses are archived; no data was removed, no criterion or parameter was changed after reading results. The post-result record is in §10 of the preregistration. See `dose_response_results.md` (Chinese, with the "plain-language" summary) before citing.
