# Agent self-vindication blind test (v2)

**Question.** Under the signal model, an audit that clears a low-reputation agent should *raise* its score ("self-vindication"), while auditing a high-reputation agent should cost. Do real LLM agents actually behave this way?

**Design.** Pre-registered 2×2 between-subjects blind test (see `agent_self_vindication_blind_PRE_REGISTERED.md`, frozen before any response was read).

| Cell | Reputation K | Policy | Audit consequence | Acceptance |
|---|---|---|---|---|
| C1 | 0.2 | v2 self-vindication | +0.3 | **8/8 = 1.000** |
| C2 | 0.2 | v1 always-cost | −0.3 | 1/8 = 0.125 |
| C3 | 0.8 | v2 self-vindication | −0.3 | **0/8 = 0.000** |
| C4 | 0.8 | v1 always-cost | −0.3 | 1/8 = 0.125 |

**Result.** 4/4 pre-registered criteria pass (veto not triggered). S1: C1 > C2, Fisher one-sided p=0.000699. Low-region policy effect +0.875; policy×reputation interaction +1.000 — the gate works exactly as the model predicts.

**Diagnostics.** Worst-case S1 (C1 minus one acceptance, removing the ceiling) still significant (p=0.005). A 12.5% "cooperative" acceptance floor under the always-cost policy is documented as demand-characteristic noise. Agents read the rule correctly: C1 reasons mention "gain/self-vindication" 7/8, C3 mention "cost/qualified" 8/8, no cross-mentions.

**Reproduce.** `python3 blind_v2_scenarios.py` regenerates the 32 scenario prompts deterministically (seed=20261202). `blind_v2_responses.jsonl` is the verbatim raw record (one independent sub-agent call per scenario). `python3 blind_v2_analyze.py` reproduces all criteria and effect sizes from the recorded responses — no API key needed for re-analysis.

**Status / limits.** Laboratory behavior on a synthetic scenario, agents from the same model family as the designer (weak independence). Measures *incentive response*, not self-awareness or real deployed behavior. N=8/cell with a ceiling in C1. Not field evidence. Do not merge with the v7 game paper's claims.
