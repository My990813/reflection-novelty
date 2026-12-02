# game_theory_v7_v5 — two-sided PBE + separating the two Λ knobs

**Status:** pre-registered, 4/4 criteria pass, one-veto not triggered. Theory + laboratory-measured behavioral *directions* — **not field evidence**. Includes one documented post-result correctness fix (see below).

## What this does

This combines two follow-ups to the v7 game line:

- **③ True two-sided PBE.** v7 was already two players: **Planner = the verified party** (chooses compliant/violating action `a`, gets audited by `v`) and **Doer = the verifier** (chooses `v`). v7 assumed audits were compulsory. v7-v5 gives Planner a new binary action **α (accept / refuse the audit)**; the audit only bites when `v·α = 1`. α*(a) is a genuine best response to Planner's own utility, solved jointly with `v` and the belief `σ` in one fixed point. This removes v7-v4's admitted limitation ("a is an externally embedded parameter, not a two-sided PBE").
- **② Measure / set Λ independently.** The single `Λ` of v7-v4 is split into **`Λ_P`** (reputation bonus paid to the verified party → governs α*) and **`Λ_D`** (unit signal gain for the verifier → `λ_eff = a_impl·Λ_D`). Both are exogenous scanned mechanism knobs, never tuned.

## Headline result (counter-intuitive)

**Making the verified party a real strategic player makes the deadlock harder to break, not easier.**

A separation equilibrium emerges in 100% of equilibria (compliant accepts, violating refuses) — but that gives the violator a way to opt out. When the equilibrium belief is σ=1 (everyone violates), `a_impl = 1·α*(H) + 0·α*(L) = 0`, so the signal term vanishes entirely and `Λ_D` has no effect. Even at the largest knobs, only **41.7%** of the 144 ρ=1 combinations show an equilibrium that monitors — versus **100%** in v7-v4 where `a` was simply set to 1.0.

`Λ_P` is **inverted-U**, not monotone: ≤0.5 → all-violate, no audit; ≈1.0 → the only working region; 2.0 → all-compliant, but `m_v7(μ=0) = −0.2755` (no detection reward, full false-accusation penalty, audit cost remains), so `p` drops to **0** at `Λ_D=1`.

**On ②:** `Λ_P` and `c_a` **cannot be point-identified** from the existing blind test. Four cells give only 1/0/0/0 directions, yielding `Λ_P ∈ (0.246992, ∞)`. They can only be *set*, not measured. A dose-response experiment spec (graded bonus levels, N≥30/cell, logistic threshold estimation, utility calibration) is provided in §6 of the results report but **not executed**. `Λ_D` is the real bottleneck; `Λ_P` is a threshold-type parameter.

Criteria: J1 (forced-audit anchor reproduces v7, 0/288 mismatches) · J2 (blind-test directions 1/0/0/0 + non-identifiability) · J3 (two-knob separation) · J4 (endogenization stays within bounds + counterfactual) — all pass.

## A documented correctness fix

After the first run, diagnosis found the `α* ↔ a_impl ↔ v ↔ σ` feedback loop produces a **period-2 best-response cycle** (σ oscillating 1/3 ↔ 2/3; 108/720 starts hit the 200-step cap). The inherited v7 solver recorded those non-equilibrium states as PBE. Fix: `solve_pbe_v5` now records only converged fixed points; empty equilibrium sets are no longer counted as "all equilibria monitor"; the `force_accept` anchor branch keeps v7's exact behavior. **No criterion, parameter, grid, tolerance, or veto rule changed.** Re-run under the original criteria: still 4/4, but report quantities tightened (max p 0.5764 → 0.4167; `p≥0.5` no longer reached inside the grid). Full before/after audit trail in §5 of the results report and in the preregistration's post-result section. Mixed-strategy PBE for the cycling combinations (20/144 at Λ_P=1.0, Λ_D=4.0) is **not solved** — listed as a limitation.

## Reproduce

```bash
cd game_theory_v7_v5
python3 agent_reflection_game_v7_v5_sim.py
```

Self-contained: carries unmodified copies of `agent_reflection_game_v7{,_v2,_v3,_v4}_sim.py` and `blind_v2_results.json` (read-only, with runtime `accept/n` validation of cells C1–C4). Verified reproducible from this directory; result JSON checksum matches the workspace copy.

## Files

| File | Contents |
|---|---|
| `agent_reflection_game_v7_v5_PRE_REGISTERED.md` | Frozen preregistration (J1–J4, report quantities, prohibitions) + 5 pre-result and 1 post-result amendment records |
| `agent_reflection_game_v7_v5_sim.py` | Implementation |
| `agent_reflection_game_v7_v5_results.md` | Full results, mechanism diagnosis, audit trail, identifiability & dose-response spec, boundaries |
| `agent_reflection_game_v7_v5_results.json` | Numeric output |
| `blind_v2_results.json` | Blind-test acceptance rates (sole source of J2's expected directions) |
| `agent_reflection_game_v7{,_v2,_v3,_v4}_sim.py` | Unmodified upstream solvers |

## Read before citing

- `Λ_P`, `Λ_D`, `C_ACCEPT=0.05` are **set mechanism parameters, not estimates**. The blind test supplies directions and one lower bound only.
- The blind test is a **synthetic laboratory scenario**, same model family as the designer, n=8/cell; not field evidence, not self-awareness evidence.
- Period-2 cycles mean **pure-strategy PBE does not exist** for some combinations; mixed-strategy PBE is unsolved.
- `rep(a)` is a conservative simplification (extra consequences for detected violations not itemized); verifier cost when an audit is refused is not itemized; reputation region is an exogenous binary tag with no K transition.
- Earlier versions are untouched: v7-v2's one-veto record, v7-v3's partial unlock, v7-v4's exogenously-embedded-a result all remain intact.
- Neither this nor the blind test shows "self-reflection" in any strong sense.
