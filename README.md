# Novelty Decay in LLM Agent Reflection

A research artifact accompanying the working paper: *"Novelty Decay in LLM Agent Reflection: A State-Dependent Self-Control Model and Evidence from Real Reflection Logs"*.

**Core idea:** when an LLM agent's reflections start repeating earlier ones, it has stopped learning. We call this *reflection stagnation* and detect it with a continuous **novelty** metric (one minus max lexical overlap with prior reflections).

## What's here

| Path | Contents |
|---|---|
| `working_paper/` | **Unified working paper**: the whole programme as one pre-registered eight-link evidence chain (`main.tex` / `main.pdf`, 16 pages, 4 figures, with an evidence-tier ledger). Start here. |
| `paper/main.tex` | arXiv-format working paper (LaTeX) |
| `paper/main.pdf` | Compiled PDF (7 pages, four figures included) |
| `paper/figures/` | Four publication figures (vector PDF + 300-dpi PNG) |
| `paper/generate_figures.py` | Reproduce all figures from the raw logs |
| `novelty_detector/` | Reusable Python package + unit tests |
| `demo/demo.py` | Runnable demo on real Reflexion logs (no LLM/API key needed) |
| `experiments/` | Pre-registered experiment scripts and documents |
| `game_theory_v7/` | **Separate working paper**: two-agent PBE game, account-splitting mechanism (theory only) |
| `game_theory_v6_v2/` | **Separate experiment**: parameter recovery on the real bev-guard toolchain, 4/4 pass with a planted parameter (method feasibility, NOT empirical evidence) |
| `agent_blind_v2/` | **Separate experiment**: 2×2 blind test on whether real LLM agents accept a "self-vindication" audit when reputation is low (4/4 pre-registered criteria pass; laboratory behavior, synthetic scenario) |
| `game_theory_v7_v2_v3/` | **Separate follow-ups** to the v7 game: signal model back into the equilibrium. v7-v2 retains a one-veto (S4 criterion written wrong); v7-v3 is a new pre-registration that fixes it and adds the equilibrium-monitoring result (4/4 pass) |
| `game_theory_v7_v4/` | **Closes the two viewpoints**: replaces the free λ with the blind-test acceptance rate as audit-feasibility probability (4/4 pass; shows acceptance is necessary but not the bottleneck) |
| `game_theory_v7_v5/` | **True two-sided PBE** (verified party has its own utility and best response α*) + splitting Λ into Λ_P/Λ_D (4/4 pass; endogenization makes the deadlock *harder*; Λ_P not point-identifiable) |
| `agent_dose_response/` | **Negative result, one-veto triggered**: 90-call dose–response blind test on whether Λ_P can be estimated. Agents react to bonus *presence*, not *size* (flat 0.80–1.00 across 8× dose range) → Λ_P has no continuous behavioral gradient |
| `data_cache/` (not included) | Download instructions in `experiments/README.md` |

## Quick start

```bash
# Unit tests
python3 -m novelty_detector.test_detector

# Demo on real logs (needs data_cache; see experiments/README.md)
python3 demo/demo.py

# Regenerate paper figures (needs data_cache) and compile the PDF
python3 paper/generate_figures.py
cd paper && pdflatex main.tex && pdflatex main.tex
```

Use the detector in your own agent framework:

```python
from novelty_detector import NoveltyDetector

detector = NoveltyDetector()
for reflection in agent.reflection_history:
    detector.add(reflection)

if detector.is_stagnating():
    # e.g., inject new information, switch strategy, or stop spending tokens
    print(detector.to_json())
```

The detector is framework-agnostic: it consumes a list of reflection strings, so it wraps as a callback in Reflexion, LangGraph, AutoGen, or any custom loop.

## Key findings (exploratory)

- On 134 environments from the original Reflexion logs, reflection novelty negatively correlates with number of failures (Spearman ρ = −0.758, p < 10⁻⁴).
- 19/19 heavily-struggling environments show negative novelty slopes (reflections become progressively more repetitive).
- A base-run control shows the novelty–struggle link is stronger when reflections are actually fed forward (|ρ| = 0.962 vs 0.684), but novelty decay itself occurs in both groups—so decay is task-driven, while its behavioral consequence depends on the reflection mechanism.
- **Caveat:** all 134 environments share one LLM; task difficulty is a confound. These are exploratory findings, not confirmatory evidence.

Negative results are documented too (BenchTrace 0/4, saturated v1 dictionary, intervention-window proposition P4)—see the paper.

## Model

A state-dependent self-control model in which present-bias is a state variable updated by behavior, producing bistability (disciplined vs indulgent traps) with an analytic critical point s* = 0.1852. This is a habit-formation variant, not a game between strategic selves. See Section 2 of the paper.

## A second, separate line of work

`game_theory_v7/` contains a **different paper**: a two-agent perfect-Bayesian game on when two temporal selves monitor each other, with a closed-form critical account overlap ρ* and an extinction threshold. It is theory-only (no empirical data) and is not yet suitable for journal submission. See `game_theory_v7/README.md` for the model, reproduction commands, and limitations. The two papers share a theme but are not a single study; do not merge their claims. The unified working paper in `working_paper/` connects every line below as one pre-registered evidence chain, but **unifies the narrative and the audit trail, not the claims** — evidence tiers stay separate (E1 theory / E2 tool feasibility / E3 laboratory behaviour / E4 field, with no E4 evidence anywhere).

`game_theory_v6_v2/` archives a follow-up that recovers a known, planted signal-model parameter from logs produced by the real `agent-bev-guard` toolchain (4/4 pre-registered criteria pass). An earlier "failure" verdict was traced to an analysis bug (initial history window zeroed instead of built from `k_init`), fixed without changing any criterion; both the bug and the fix are documented. It is a method-feasibility test with a planted parameter — **not** empirical evidence for or against the signal model. See its README before citing.

`agent_blind_v2/` is a **third, separate experiment**: a pre-registered 2×2 blind test asking whether real LLM agents accept an audit under the "self-vindication" policy (low reputation → audit that clears you raises score). All four criteria pass: acceptance is 8/8 at low reputation under the self-vindication policy, collapses to 1/8 when audits always cost, and is ~0 at high reputation regardless of policy — i.e. agents follow the gate. This is **laboratory behavior on a synthetic scenario** with agents from the same model family as the designer, not field evidence and not evidence of any "self-awareness." See its README and preregistration before citing.

`game_theory_v7_v2_v3/` continues the v7 game line. **v7-v2** put the signal effect into the verifier's marginal payoff and derived `ρ*_low(λ) = ρ*_v7 + λ(1−qμ)/q`, but its S4 criterion compared two non-equivalent objects and triggered a pre-registered one-veto; that record is retained, not amended. **v7-v3** is a new pre-registration that fixes S4 (a same-object numeric-root check, 2278 points at 1.776e−15) and adds the previously missing question — *does monitoring actually occur in equilibrium?* At ρ=1 the fraction of combinations with an equilibrium that checks rises from 0.104 to 0.271 as λ goes 0→2.0, with the high region unchanged. All four criteria pass. It is a **partial unlock** (72.9% still show no monitoring; the λ grid caps at 2.0 vs a median λ* of 3.721), and it is theory/simulation — the blind test and this model concern **different viewpoints** (verified party vs verifier) and connect only as a premise chain, not mutual proof. See its README before citing.

`game_theory_v7_v4/` closes that gap. It replaces the freely scanned `λ` with `λ_eff = a·Λ`, where `a` is read **only** from the blind-test acceptance rates (`agent_blind_v2`) and `Λ = 1.0` is a fixed unit scale. All four pre-registered criteria pass: at the measured maximum `a = 1.0`, the equilibrium-monitoring fraction rises only from 0.104 to 0.146, while full unlock needs λ_eff ≈ 3.964. So **willingness to be audited is necessary but is not the bottleneck** — the binding constraint is the unit signal gain Λ, which the blind test does not measure. Cross-checks are exact: the first-rise point of p(a) is 0.715341 = min λ*, and the minimum Λ giving p=1 is 3.963831 = max λ*. This is **still not a two-sided PBE** (the verified party has no utility function here) and **not field evidence** — see its README and preregistration before citing.

`game_theory_v7_v5/` removes that limitation and splits Λ in two. v7 was already two players — **Planner = verified party**, **Doer = verifier** — but audits were compulsory; v7-v5 gives Planner its own utility and a best response **α (accept/refuse audit)**, solved jointly with `v` and belief `σ`. The two knobs are `Λ_P` (bonus to the verified party → governs α*) and `Λ_D` (verifier signal gain → `λ_eff = a_impl·Λ_D`). All four criteria pass. **The result is counter-intuitive:** a separation equilibrium (compliant accepts, violator refuses) hands the violator an opt-out, so when σ=1 the audit-feasibility probability is 0 and the signal dies. Even at the largest knobs only 41.7% of ρ=1 combinations monitor (vs 100% in v7-v4 with `a` set to 1.0); `Λ_P` is inverted-U (too large → all-compliant → no detection reward → p=0). **②'s answer:** `Λ_P` and `c_a` are **not point-identifiable** from the blind test (only `Λ_P > 0.246992`); they can only be set, and `Λ_D` is the real bottleneck. A dose-response spec is given but not run. One documented post-result correctness fix (period-2 best-response cycles were being recorded as equilibria) preserved all criteria and tightened the numbers — full audit trail in its results report. Pure-strategy PBE **does not exist** for some cycling combinations; mixed-strategy PBE is unsolved. All parameters are set, not estimated; not field evidence. See its README before citing.

`agent_dose_response/` runs the dose–response experiment that v7-v5 specified but did not execute. Varying the self-vindication bonus Δ ∈ {0 … 0.40} across 8 doses (N=10 independent agents each, plus a v1 negative control), acceptance jumps from 0/10 at Δ=0 to 9/10 at Δ=0.05 and then stays flat (plateau homogeneity χ² p=0.5223) through Δ=0.40 — **agents respond to whether a bonus exists, not how large it is**. The pre-registered DR1 monotone-trend criterion fails on 2 strict descents (both binomial noise in the ceiling plateau), so the **one-veto is triggered**; DR2/DR3/DR4 pass. This is a **same-object** criterion failure (adjacent doses of one curve), unlike v7-v2's S4 object mismatch, so it was **not fixed and not re-run**. ε\*'s CI does not cover v7-v5's `Λ_min = 0.246992`, but the constructions differ: this scenario removes v7-v5's detection-penalty term ("you know this operation is compliant"), so the gap is **not a refutation** of the model — it says a proper calibration scenario must reinstate that risk. Conclusion: **Λ_P cannot be turned from a set parameter into an estimated one by this route**; it is a threshold switch with no continuous behavioral gradient. Laboratory behavior on a synthetic scenario, same model family, N=10/group; not field evidence, not self-awareness evidence, not a point estimate of Λ_P or `C_ACCEPT`. All 90 raw responses, the preregistration (including 4 pre-result corrections and a post-result record), and the descriptive diagnosis are archived. See its README before citing.

## Unified working paper (2026-12-02)

`working_paper/main.tex` and `working_paper/main.pdf` present the entire
programme under one research question — *does today's agent reflect on
yesterday's agent?* — answered by eight pre-registered links (R1–R8) with an
explicit evidence-tier ledger. It covers the novelty measurement, the
single-agent model, the shared-account deadlock, the ρ* phase boundary, the
bev-guard parameter-recovery test, the 2×2 blind test, the two-sided PBE
sequence, and the dose–response negative result.

**Important:** this unifies the *narrative and the audit trail*, **not the
claims**. The two earlier manuscripts remain separate artifacts with their own
claim inventories. The unified paper does not upgrade theory to evidence, tool
feasibility to behaviour, or laboratory behaviour to field evidence; Section 9
lists ten claims the programme does not support and Appendix B is a
claim/evidence ledger. Four one-veto records (v6 P1, v7-v2 S4, dose–response
DR1, and the initial buggy bev-guard run) are retained in full.

Headline: **no spontaneous willingness is observed**. Behaviours that look
like reflection are bought by aligning the account books, occur only in part
of the parameter space, often fail to converge to a pure-strategy PBE, and
respond to the *presence* rather than the *size* of an incentive. Note the
direction of the v7 result: monitoring appears **below** the critical overlap
(ρ < ρ*, median ρ* = 0.0697), i.e. it needs near-complete account
separation — not more overlap.

```bash
cd working_paper
python3 generate_figures.py
/Library/TeX/texbin/pdflatex main.tex && /Library/TeX/texbin/pdflatex main.tex
```

`generate_figures.py` only visualizes numbers transcribed from the archived
result reports; it does not re-run any experiment. See `working_paper/README.md`.

## License

MIT.
