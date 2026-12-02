# game_theory_v7_v4 — closing the two viewpoints

**Status:** pre-registered, 4/4 criteria pass, one-veto not triggered. Theory + a laboratory-measured behavioral parameter — **not field evidence**.

## What this does

v7-v2/v7-v3 treated the signal strength `λ` as a **free scan parameter**, which made the claim "full unlock needs λ* ≈ 3.721" unfalsifiable — nothing said λ could reach that value. `agent_blind_v2/` measured a different thing: whether the **verified party** accepts an audit.

v7-v4 closes them by replacing the free parameter with a **measured audit-feasibility probability**:

```
λ_eff(mechanism, region) = a(mechanism, region) · Λ
```

`a` is read only from `blind_v2_results.json` (four cells, C1–C4), `Λ = 1.0` is a fixed unit scale (not an estimate), and `λ_eff` enters the verifier's marginal payoff exactly where v7-v2's `λ` did. The verifier's equilibrium is then re-solved. No new tunable constant, no interpolation over reputation K.

| (mechanism, region) | source cell | measured a |
|---|---|---|
| (v2 self-vindication, low) | C1 | 8/8 = 1.000 |
| (v1 always-cost, low) | C2 | 1/8 = 0.125 |
| (v2, high) | C3 | 0/8 = 0.000 |
| (v1, high) | C4 | 1/8 = 0.125 |

## Headline result

**Willingness to be audited is necessary but is not the bottleneck.** At the measured maximum `a = 1.0` (λ_eff = 1.0), the fraction of ρ=1 combinations with an equilibrium that actually checks rises only from **0.104 to 0.146** (+0.042). Full unlock requires λ_eff ≈ **3.964** — about 4× the measured ceiling. v1's measured a = 0.125 sits entirely inside a flat region of p(a), so the policy change has zero effect there.

Closing the model therefore exposes a previously implicit free parameter: the **unit signal gain Λ**, which blind-test-style experiments do not measure. "Only measuring the verified party's acceptance rate is insufficient to decide whether the monitoring deadlock can be broken."

Criteria: H1 (independent numeric root vs closed form, 846 points, max err 1.776e−15) · H2 (transmission) · H3 (counterfactual reversal) · H4 (p(v2) > p(v1)) — all pass.

Cross-checks: the exact first-rise point of p(a) is **0.715341** = the minimum λ*(ρ=1); the minimum Λ giving p=1 is **3.963831** = the maximum λ*(ρ=1); both differences are exactly 0. And 15 + 129 = 144, consistent with v7-v3.

## Reproduce

```bash
cd game_theory_v7_v4
python3 agent_reflection_game_v7_v4_sim.py
```

This directory is self-contained: it carries copies of `agent_reflection_game_v7_sim.py`, `agent_reflection_game_v7_v2_sim.py`, `agent_reflection_game_v7_v3_sim.py` (used unchanged) and `blind_v2_results.json` (read-only). Running the script rewrites `agent_reflection_game_v7_v4_results.json` deterministically.

## Files

| File | Contents |
|---|---|
| `agent_reflection_game_v7_v4_PRE_REGISTERED.md` | Frozen preregistration (criteria H1–H4, report quantities, prohibitions, evidence boundaries) |
| `agent_reflection_game_v7_v4_sim.py` | Implementation |
| `agent_reflection_game_v7_v4_results.md` | Full results, cross-checks, limitations |
| `agent_reflection_game_v7_v4_results.json` | Numeric output |
| `blind_v2_results.json` | Blind-test acceptance rates (sole source of `a`) |
| `agent_reflection_game_v7{,_v2,_v3}_sim.py` | Unmodified upstream solvers |

## Read before citing

- `a` is an **externally estimated behavioral parameter**; the verified party has no utility function or best response here. This is **not** a two-sided PBE solved simultaneously — see §4 of the results.
- The blind test is a **synthetic laboratory scenario** with agents from the same model family as the designer, n=8 per cell; 8/8 is a ceiling estimate (Beta posterior interval reported).
- `Λ = 1.0` is a unit-scale assumption, **not** a measurement. "Full unlock needs Λ ≈ 3.964" is a mechanism-design requirement, not an empirical finding about any deployed mechanism.
- Earlier versions are untouched: v7-v2's one-veto record and v7-v3's partial-unlock result are retained in `game_theory_v7_v2_v3/`.
- Neither this nor the blind test shows "self-awareness" or field behavior.
