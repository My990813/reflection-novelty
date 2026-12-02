# Signal model back into the game (v7-v2 → v7-v3)

Follow-up to the `game_theory_v7/` working paper. Two **new, separate** pre-registered studies; the v7 paper itself is untouched.

| Version | Status | Main result |
|---|---|---|
| **v7-v2** | **One-veto triggered (S4 failed)** | Closed form `ρ*_low(λ) = ρ*_v7 + λ(1−qμ)/q`; S1/S2/S3 pass. S4 failed because the criterion compared two non-equivalent objects. Veto record is **retained in full**, not amended. |
| **v7-v3** | **4/4 pass, no veto** | Fixes S4 with a same-object, independently falsifiable numeric-root check **and** adds the previously missing quantity: whether monitoring actually occurs *in equilibrium*. |

## v7-v3 headline (what was actually asked)

At ρ=1 (full account sharing — the original deadlock point), the fraction of parameter combinations where some equilibrium has the verifier actually checking (`v_l=1`):

| λ | low region | high region |
|---|---|---|
| 0.00 | 0.104 | 0.104 |
| 0.75 | 0.125 | 0.104 |
| 2.00 | **0.271** | 0.104 |

So the signal **does make monitoring happen in equilibrium**, but it is a **partial unlock**: 72.9% of combinations still show no monitoring at λ=2.0, and the λ grid caps at 2.0 while the median λ* needed for full unlock is 3.721.

The baseline `p(0)=0.104` is verified as exactly `15/144` = the fraction of equilibria with `ρ*_v7 > 1`, with the identity **15 + 129 = 144** (129 = v7-v2's valid λ* combinations). Not a bug.

## Criteria (v7-v3)

| Criterion | Result |
|---|---|
| G1 λ=0 reproduces v7 | 0/288 mismatch |
| G2 numeric root vs closed form | 2278 points, max error **1.776e−15**; λ=0 subset 282/282 pass (old S4 failed 129/129 here) |
| G3 monitoring actually occurs | p(λ) monotone, p(2.0)=0.271 > p(0.0)=0.104 |
| G4 region separation | high-region drift = 0 |

## Reproduce

All scripts are self-contained in this directory (a copy of `agent_reflection_game_v7_sim.py` is included so imports resolve without the parent working directory):

```bash
python3 agent_reflection_game_v7_v2_sim.py   # reproduces the retained veto
python3 agent_reflection_game_v7_v3_sim.py   # reproduces 4/4 pass
```

No API key, no external data. Pure theory / simulation.

## Scope — read before citing

1. **Two different viewpoints, not mutually validating.** The `agent_blind_v2/` experiment measures whether the *verified* party accepts an audit; the λ term here is in the *verifier's* marginal payoff. They connect only as a premise chain (a non-resisting target makes verification feasible), **not** as mutual proof. Do not claim the blind test validates λ or ρ*.
2. λ is a **scanned policy parameter**, not an estimate. This line is theory/simulation, not field evidence.
3. Multi-equilibrium: the main criterion uses "some equilibrium checks"; a strict "all equilibria check" column is reported alongside and diverges at λ≥1.5.
4. Low/high capital regions are exogenous binary labels, not a solved K-transition equation.
5. ρ=1 is the worst case; ρ<1 is easier and was not recomputed here.

See `agent_reflection_game_v7_v3_results.md` for the full evidence chain and open next steps.
