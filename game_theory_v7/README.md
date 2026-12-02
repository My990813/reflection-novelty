# Account Separation and Mutual Monitoring (v7)

A **separate** line of work from the `novelty_detector` paper at the repository root.
That paper is a single-agent habit-formation model with evidence from real Reflexion logs;
this one is a two-agent perfect-Bayesian game about **when two temporal selves will monitor
each other**. They share a theme (self-reflection, forgetting, monitoring) but have
different models, different claims, and different manuscripts. Do not merge them.

**Working paper:** `paper/main.tex` / `paper/main.pdf` (6 pages, compiled clean).
Status: **theory-only, no empirical data**. See "Scope and limitations" below.

## Core idea

An earlier model (`agent_reflection_game_v5_sim.py`) had a deadlock: the future self can
verify the present self's effort, but a successful verification damages a *shared* reputation
account that both selves own. So the future self is institutionally disarmed — willing but
unable to act without self-harm. The unique equilibrium is zero monitoring.

v7 asks: **what if the shared account is split into two private accounts with an adjustable
overlap ρ?** ρ=1 recovers the old deadlock; ρ=0 is fully separate. The question is whether
monitoring comes alive below a critical overlap ρ*.

Answer: yes. ρ* has a **closed form** in the pure-strategy region,

```
ρ*(κ=0) = 0.17 / [0.64 · βδ · d̂D · M(βδ)],   M(βδ) = βδ(1+βδ)  (T=3)
```

there is a **global extinction threshold** `r_eff < c_v/q = 0.1875` below which no amount
of separation helps, and a **pure-strategy condition** `βδ·d̂P·M < 1.3918` beyond which the
closed form fails. All propositions are stated and proved in `paper/main.tex`.

## Files

| File | Purpose |
|---|---|
| `agent_reflection_game_v5_sim.py` | Baseline shared-account model; v7's D1 check requires it in the same directory |
| `agent_reflection_game_v6_PRE_REGISTERED.md` | Pre-registration for the neural-edge skeleton (one-veto triggered) |
| `agent_reflection_game_v6_sim.py` | Neural-edge skeleton: fixed topology, learned edge functions (negative result) |
| `agent_reflection_game_v7_PRE_REGISTERED.md` | Pre-registration for the account-splitting model (D1–D5 fixed before results) |
| `agent_reflection_game_v7_sim.py` | Core PBE solver + five pre-registered criteria; ρ grid scan |
| `v7_rho_analysis.py` | Exploratory: bisection ρ*, four-parameter marginals, closed-form verification |
| `v7_robustness.py` | Robustness across five reward-decay functions; extinction-boundary check |
| `v7_paper_outline.md` | Manuscript outline (Chinese) with claim inventory and open items |
| `paper/main.tex` | arXiv-style working paper, 4 propositions + 1 lemma + 1 corollary, full proofs |
| `paper/main.pdf` | Compiled PDF |

## Reproducing

No external dependencies beyond `numpy`. Run from this directory (scripts import each other
by bare module name):

```bash
python3 agent_reflection_game_v7_sim.py   # pre-registered D1–D5
python3 v7_rho_analysis.py                # rho* closed-form verification
python3 v7_robustness.py                  # five reward-decay functions
```

`agent_reflection_game_v6_sim.py` additionally needs the Reflexion logs in a `data_cache/`
directory (see the root `experiments/README.md` for download commands), or set the
`REFLEXION_DATA_DIR` environment variable. Its pre-registered one-veto was triggered:
the E4 edge omits the parameters its best response depends on, so P1 cannot be learned.
It is included as a documented negative result, not as a working model.

To rebuild the PDF (macOS TeX Live path shown; adjust for your system):

```bash
cd paper && /Library/TeX/texbin/pdflatex main.tex && /Library/TeX/texbin/pdflatex main.tex
```

## Scope and limitations (read before citing)

- **No empirical test.** This is a pure theory paper. ρ is a normative, unobserved parameter;
  there is no estimate from real logs or experiments. Do not describe the results as
  "validated" or "evidence for".
- **Closed form is the real result.** It is robust across all five reward-decay specifications
  (max error 2.9e-5). The apparent "on/off" effect of the cooling period κ in the baseline is
  an artifact of a hard-coded step function in `r_eff` and was removed from the claim list.
- **Knife-edge baseline.** With κ>0 the baseline reward 0.2000 sits only 0.0125 above the
  extinction threshold 0.1875, so that region is sensitive to small parameter changes.
- **T=3 fixed.** M(βδ)=βδ(1+βδ) depends on the horizon; generalizing requires re-derivation.
- **12 mixed-strategy combinations** (βδ=0.8, d̂P=1.5) have no closed form and require numerics.
- **Not ready for journal submission.** As of this writing it is suitable as a preprint /
  working paper only. See the last section of `v7_paper_outline.md` for an honest assessment.
