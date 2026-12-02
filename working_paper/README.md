# Unified Working Paper

`main.tex` / `main.pdf` (16 pages, 4 figures) — **"Does an Agent Reflect on Its
Earlier Self? A Pre-Registered Evidence Chain from Reflection Logs,
Intertemporal Games, and Blind Agent Experiments"** (2 December 2026).

## What this is

One research question, eight pre-registered links, written up as a single
narrative with an explicit **evidence-tier ledger**. It is the entry point for
the whole repository.

| Link | Question | Main directory | Highest tier |
|---|---|---|---|
| R1 | Does reflection content decay on real logs? | `../paper/`, `../experiments/` | E3 (exploratory) |
| R2 | Can one self trap itself? | `../paper/` | E1 |
| R3 | Is the shared-account monitoring deadlock real? | `../game_theory_v7/` | E1 |
| R4 | Does unbundling accounts restore monitoring? | `../game_theory_v7/` | E1 |
| R5 | Can the signal be recovered from real audit logs? | `../game_theory_v6_v2/` | E2 |
| R6 | Will a real agent accept verification? | `../agent_blind_v2/` | E3 |
| R7 | Do both sides coexist in one equilibrium? | `../game_theory_v7_v2_v3/`, `_v4/`, `_v5/` | E1 + E3 |
| R8 | Is `Lambda_P` estimable from behaviour? | `../agent_dose_response/` | E3 |

Tiers: **E0** set by assumption, **E1** theory/simulation, **E2** tool
feasibility with a planted parameter, **E3** laboratory agent behaviour,
**E4** field evidence. **This programme contains no E4 evidence.**

## Headline conclusion

No spontaneous willingness to reflect is observed. What looks like reflection
is bought by aligning the account books, appears only in part of the parameter
space, often fails to converge to a pure-strategy PBE, and responds to the
*presence* of an incentive rather than to its size. The word "reflect" is
split into three layers — **detect** (check an earlier self), **submit** (accept
being checked), **correct** (change subsequent behaviour) — and only the
first two have any evidence at all. See Table 3 and Section 9 of the paper.

## What this is NOT

- It **does not merge claims across tiers**. The two earlier manuscripts
  (`../paper/main.tex`, `../game_theory_v7/paper/main.tex`) remain separate
  artifacts with their own claim inventories. This paper unifies the
  *narrative and the audit trail*, not the claims.
- It does not upgrade theory to evidence, tool feasibility to behaviour, or
  laboratory behaviour to field evidence.
- It is **not** a journal submission, **not** evidence of self-awareness or
  of genuine self-reflection, and **not** a point estimate of `Lambda_P`,
  `Lambda_D`, `C_ACCEPT` or `rho`.
- Section 10 lists ten claims the programme does not support; Appendix B is
  a claim/evidence ledger.

## Retained negative records

Four one-veto records are kept in full and are reported as results:

| Record | Cause | Disposition |
|---|---|---|
| v6 P1 | E4 edge omits parameters its best response needs | veto retained, not repaired |
| v7-v2 S4 | criterion compared two non-equivalent objects | veto retained; **new** pre-registration (v7-v3) opened |
| dose-response DR1 | same-object criterion, 2 ceiling descents | veto retained; **no re-run**, no criterion change |
| initial bev-guard run | analysis bug (history window zeroed) | correctness fix only; criteria untouched |

One post-result correctness fix (v7-v5: period-2 cycles recorded as
equilibria) is documented with before/after numbers; the verdict did not
change.

## Reproduce

```bash
cd working_paper
python3 generate_figures.py
/Library/TeX/texbin/pdflatex main.tex
/Library/TeX/texbin/pdflatex main.tex
```

`generate_figures.py` does **not** re-run any experiment or simulation: every
number is transcribed verbatim from the archived pre-registered result
reports, and one published measurement figure is copied from
`../paper/figures/`. It only visualizes already-published numbers, so the
figures cannot drift away from the archived record. Each result is traceable
to a directory, a reproduction command, and a commit hash (Section 11 of the
paper).

## Files

| File | Purpose |
|---|---|
| `main.tex` | LaTeX source, arXiv-style article |
| `main.pdf` | Compiled PDF, 16 pages, 0 undefined references, 4 figures |
| `generate_figures.py` | Regenerates `figures/` from archived numbers |
| `figures/fig1_evidence_chain.*` | The eight-link chain and evidence tiers |
| `figures/fig2_reflection_novelty.*` | Measurement-layer scatter (copied from `../paper/figures/`) |
| `figures/fig3_rho_and_pbe.*` | `rho*` closed form and v7-v5 report quantities |
| `figures/fig4_dose_response.*` | Dose plateau, the negative result |
