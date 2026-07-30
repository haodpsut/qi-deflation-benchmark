# The Quantum Label: reproduction benchmark

Code and data for the paper **"The Quantum Label: Quantum-Inspired Evolutionary
Search Is Classical Estimation of Distribution"** (P. H. Do).

The paper shows, and proves, that the canonical quantum-inspired (QI) search
operators are classical estimation-of-distribution (EDA) / evolution-strategy
(ES) mechanisms in a different parameterization:

* the **QEA** rotation gate is population-based incremental learning (PBIL) with
  a boundary-vanishing `sqrt(p(1-p))` learning-rate schedule plus a harmful
  sign-only coupling, and
* **QPSO** is a Laplace-EDA whose "quantum" well is a minor tail effect;

and that neither beats CMA-ES / DE once the comparison is param-matched and
multi-seed. Every number, table, and figure in the paper regenerates
deterministically from the scripts here (fixed seeds).

## Install

```bash
pip install -r requirements.txt   # numpy, scipy, cma
```

## Reproduce everything

Run from the `code/` directory (scripts import `harness` from the same folder):

```bash
cd code
python3 g1_experiments.py     # G1 feasibility screen      -> results/g1_*.csv
python3 g2_experiments.py     # main 30-seed benchmark      -> results/g2_*.csv, g3_bipop.csv
python3 g_extra.py            # all deepening experiments   -> results/e_*.csv
python3 check_feasible.py     # param-match checker + positive-control self-test
python3 make_or_break.py      # Theorem 1 reduction check (exact dp vs 2*sqrt(p(1-p))*delta)
```

`g_extra.py` runs `run_all()`, which regenerates every `e_*.csv` in ~1 minute.

## Map: paper result -> script -> data file

| Paper item | Produced by | Data file |
|---|---|---|
| Table (binary benchmark) | `g2_experiments.py` | `results/g2_binary.csv` |
| Table (continuous benchmark) | `g2_experiments.py` | `results/g2_continuous.csv` |
| BIPOP-CMA comparison | `g2_experiments.py` | `results/g3_bipop.csv` |
| Table (per-function significance) | `g_extra.per_function_sig()` | `results/e_sig.csv` |
| Table + Fig (learning-rate sensitivity, best-vs-best) | `g_extra.lr_sensitivity()` | `results/e_lr.csv` |
| Table (matched-center-rate view) | `g_extra.delta_sweep()` | `results/e_delta.csv` |
| Table + Fig (decomposition repair) | `g_extra.repair()` | `results/e_repair.csv` |
| Table + Fig (schedule-shape ablation) | `g_extra.schedule_shape()` | `results/e_shape.csv` |
| Table + Fig (robustness: population/budget) | `g_extra.robustness()` | `results/e_robust.csv` |
| Table (dimension scaling) | `g_extra.dim_scaling()` | `results/e_dim.csv` |
| Fig (mechanism: diversity over time) | `g_extra.mechanism()` | `results/e_mech.csv` |
| Fig (convergence) | `g_extra.convergence()` | `results/e_conv.csv` |
| Fig (Theorem 1 reduction) | `make_or_break.py` | analytic |

## Files

* `code/harness.py` — all algorithms: `qea`, `qea_repaired` (the repair
  experiment), `pbil` (with `sched` flag), `pbil_sign` (probability-space twin),
  `pbil_g` (arbitrary-schedule PBIL for the shape ablation), `umda_bin`, `qpso`
  (Laplace well), `qpso_gaussian` (operator swap), `gaussian_eda`, `cma_es`,
  `pycma_run`, `bipop_cma`, `de_scipy`, and the fitness functions
  (OneMax, Trap, LeadingOnes, NK, Sphere, Rastrigin, Rosenbrock, Ackley,
  Griewank, Schwefel).
* `code/check_feasible.py` — independent param-matching checker (equal
  population, matched budget, center-matched rate) with a positive-control
  self-test that must flag a planted mismatch.
* `results/*.csv` — the released numbers behind every table and figure.
* `paper.pdf` — the compiled manuscript.

Figures in the paper are plotted from these CSVs using an internal styling
toolkit that is not required to reproduce the results; the CSVs are the ground
truth.

## License

MIT (see `LICENSE`).
