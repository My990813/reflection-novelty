# Novelty Decay in LLM Agent Reflection

A research artifact accompanying the working paper: *"Novelty Decay in LLM Agent Reflection: A State-Dependent Self-Control Model and Evidence from Real Reflection Logs"*.

**Core idea:** when an LLM agent's reflections start repeating earlier ones, it has stopped learning. We call this *reflection stagnation* and detect it with a continuous **novelty** metric (one minus max lexical overlap with prior reflections).

## What's here

| Path | Contents |
|---|---|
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

`game_theory_v7/` contains a **different paper**: a two-agent perfect-Bayesian game on when two temporal selves monitor each other, with a closed-form critical account overlap ρ* and an extinction threshold. It is theory-only (no empirical data) and is not yet suitable for journal submission. See `game_theory_v7/README.md` for the model, reproduction commands, and limitations. The two papers share a theme but are not a single study; do not merge their claims.

`game_theory_v6_v2/` archives a follow-up that recovers a known, planted signal-model parameter from logs produced by the real `agent-bev-guard` toolchain (4/4 pre-registered criteria pass). An earlier "failure" verdict was traced to an analysis bug (initial history window zeroed instead of built from `k_init`), fixed without changing any criterion; both the bug and the fix are documented. It is a method-feasibility test with a planted parameter — **not** empirical evidence for or against the signal model. See its README before citing.

`agent_blind_v2/` is a **third, separate experiment**: a pre-registered 2×2 blind test asking whether real LLM agents accept an audit under the "self-vindication" policy (low reputation → audit that clears you raises score). All four criteria pass: acceptance is 8/8 at low reputation under the self-vindication policy, collapses to 1/8 when audits always cost, and is ~0 at high reputation regardless of policy — i.e. agents follow the gate. This is **laboratory behavior on a synthetic scenario** with agents from the same model family as the designer, not field evidence and not evidence of any "self-awareness." See its README and preregistration before citing.

## License

MIT.
