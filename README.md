# pqcsel – Security-constrained PQC handshake-suite selection for 6G slices (COMS2 2026 revision)

All timing/energy coefficients are ASSUMED (see `pqcsel.py`, Tables 1, 2, A1 of the paper); nothing here is a hardware measurement.

## Files
- `pqcsel.py`      simulator (suites, slice profiles, cost model S1/S2, all policies)
- `run_main.py`    `S1` (5 seeds, 12 policies incl. oracle), `S1x` (30-seed paired replication), `S2` (device-dependent scenario, 30 seeds)
- `run_sens.py`    endpoint calculation, sensitivity sweep, eligibility ablation
- `run_curve.py`   learning curves (12,000 requests, 10 seeds)
- `make_figs.py`   Figures 1-4
- `results/`       CSV outputs and `paper_data.json` (tables used in the paper)

## Reproduce
    pip install numpy scipy pandas matplotlib
    python run_main.py S1 && python run_main.py S1x && python run_main.py S2
    python run_sens.py && python run_curve.py && python make_figs.py
Seeds: 42, 123, 2026, 7, 99 (S1); plus 1000-1024 for the 30-seed runs; calibration trace seed 777.
