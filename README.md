# Ellipsoidal Exposure Penalties for Congestion-Aware Scenic Route Planning

Replication repository accompanying the manuscript *"Ellipsoidal Exposure Penalties for Congestion-Aware Scenic Route Planning: A Simulation Study of Route-Switching Tradeoffs"*.

## Repository Structure

- `scripts/run_prospective_verification.py`: Five unseen open-loop world generator, validation-only residual calibration, and exact 360-route evaluation for `ERER-Exp` and `ERER-Joint`.
- `scripts/run_m3_revision_experiments.py`: Closed-loop discrete-event simulation (`R = 40` CRN replications across four demand regimes), component ablations, compliance sweep, matched feedback-off counterfactual, structural parameter sensitivity (`R = 20` CRN), and higher-demand forecaster retraining.
- `scripts/run_top3_comparator_check.py`: Matched `R = 40` CRN top-3 randomized route-splitting comparison across `Det. prediction Top-3`, `Current-state Top-3`, and `ERER-Joint Top-3`.
- `scripts/generate_fig6_closed_loop.py`: Generates Figure 6 (`figures/fig6_closed_loop_simulation.pdf`) from `results/m3_revision_experiments_summary.json`.
- `results/`: Summary JSON and replication-level CSV outputs backing the open-loop and closed-loop simulation tables.

## Environment Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Reproduction Commands

```bash
# Re-run full R=40 CRN closed-loop DES suite (single-thread BLAS recommended)
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python3 scripts/run_m3_revision_experiments.py

# Re-run matched Top-3 split comparison
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python3 scripts/run_top3_comparator_check.py

# Re-generate Figure 6 from saved R=40 CRN results
python3 scripts/generate_fig6_closed_loop.py
```

## External Dataset Attribution

The external freeway-occupancy feature check uses the public Caltrans PeMS dataset distributed by Lai et al. (2018) and is not redistributed here.
