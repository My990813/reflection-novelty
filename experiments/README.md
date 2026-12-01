# Experiments

This directory contains the pre-registered experiments. All thresholds and metrics were fixed before seeing results.

## Files

| File | Purpose |
|---|---|
| `beta_state_karma_sim.py` | Model-layer simulation: bistability, critical point, path dependence (3/4 propositions pass) |
| `reflexion_karma_v2_test.py` | Main test: continuous novelty metrics on Reflexion logs (3/4 pass) |
| `reflexion_karma_v2_PRE_REGISTERED.md` | Pre-registration for the above |
| `base_control_test.py` | Base-run control: mechanism vs task difficulty (4/4 pass) |
| `base_control_PRE_REGISTERED.md` | Pre-registration for the above |
| `negative_results.md` | Documented negative results (BenchTrace 0/4, v1 saturation, P4) |

## Data

The scripts expect Reflexion raw logs in `../data_cache/`. Download with:

```bash
mkdir -p data_cache
cd data_cache
for t in $(seq 0 14); do
  curl -sSL -o "reflexion_alfworld_trial${t}.json" \
    "https://raw.githubusercontent.com/noahshinn/reflexion/main/alfworld_runs/root/reflexion_run_logs/env_results_trial_${t}.json"
done
for t in $(seq 0 6); do
  curl -sSL -o "reflexion_base_trial${t}.json" \
    "https://raw.githubusercontent.com/noahshinn/reflexion/main/alfworld_runs/root/base_run_logs/env_results_trial_${t}.json"
done
```

 Data source: [noahshinn/reflexion](https://github.com/noahshinn/reflexion), MIT license.

## Reproducing

```bash
python3 beta_state_karma_sim.py
python3 reflexion_karma_v2_test.py   # needs data_cache
python3 base_control_test.py          # needs data_cache
```
