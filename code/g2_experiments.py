"""G2 rigor: 30 seeds, Wilcoxon paired + effect size, confound control (PBIL-sign twin isolates the
harmful sign-only coupling), pycma reference baseline, extended suites. Writes results/g2_*.csv.

Claims to statistically back:
  (1) QEA ~= PBIL-sign (twin)         -> reduction (Thm 1) empirically confirmed in p-space
  (2) PBIL-sched > PBIL-const         -> the sqrt(p(1-p)) schedule genuinely helps (positive insight)
  (3) QEA < PBIL-sched                -> the sign-only 'quantum' coupling is harmful
  (4) QPSO-Laplace ~= QPSO-Gaussian   -> the quantum delta-well is a minor, regime-dependent tail effect (Thm 2 deflation)
  (5) QPSO does not dominate pycma/DE  -> QI-not-hero (honest)
"""
import os, numpy as np
from scipy.stats import wilcoxon
import harness as H

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results"); os.makedirs(RES, exist_ok=True)
SEEDS = 30


def cliffs_delta(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.mean(np.sign(a[:, None] - b[None, :])))   # in [-1,1]; >0 => a>b typically


def wtest(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if np.allclose(a, b): return 1.0, 0.0
    p = wilcoxon(a, b).pvalue
    return p, cliffs_delta(a, b)


def binary():
    d, pop, gen, delta = 60, 20, 300, 0.04; alpha = 2*delta
    funcs = {"OneMax": H.onemax, "Trap5": lambda x: H.trap(x, 5), "Trap4": lambda x: H.trap(x, 4),
             "LeadingOnes": H.leadingones,
             "NK-K2": lambda x: H.nk(x, 2, 0), "NK-K4": lambda x: H.nk(x, 4, 0)}
    per = {}                                        # per-seed arrays for paired tests
    with open(os.path.join(RES, "g2_binary.csv"), "w") as fp:
        fp.write("problem,qea,pbil_sign,pbil_const,pbil_sched,umda\n")
        for name, f in funcs.items():
            r = {k: [] for k in ["qea", "sign", "const", "sched", "umda"]}
            for s in range(SEEDS):
                r["qea"].append(H.qea(f, d, s, gen, pop, delta))
                r["sign"].append(H.pbil_sign(f, d, s, gen, pop, delta))
                r["const"].append(H.pbil(f, d, s, gen, pop, alpha, False))
                r["sched"].append(H.pbil(f, d, s, gen, pop, alpha, True))
                r["umda"].append(H.umda_bin(f, d, s, gen, pop))
            per[name] = r
            m = {k: np.mean(v) for k, v in r.items()}
            fp.write(f"{name},{m['qea']:.4f},{m['sign']:.4f},{m['const']:.4f},{m['sched']:.4f},{m['umda']:.4f}\n")
            print(f"  {name:11} QEA {m['qea']:.2f}  PBIL-sign {m['sign']:.2f}  const {m['const']:.2f}  "
                  f"sched {m['sched']:.2f}  umda {m['umda']:.2f}")
    # aggregate paired tests across all problems
    def agg(k1, k2):
        a = np.concatenate([per[n][k1] for n in funcs]); b = np.concatenate([per[n][k2] for n in funcs])
        return wtest(a, b)
    print("  paired Wilcoxon + Cliff's delta (pooled):")
    for lab, k1, k2 in [("QEA vs PBIL-sign (reduction, expect small)", "qea", "sign"),
                        ("PBIL-sched vs const (schedule helps)", "sched", "const"),
                        ("PBIL-sched vs QEA (quantum residual hurts)", "sched", "qea")]:
        p, dlt = agg(k1, k2); print(f"    {lab:<44} p={p:.2e}  delta={dlt:+.2f}")


def continuous():
    d, pop, gen, budget = 10, 20, 250, 5000
    funcs = {"Sphere": (H.sphere, -5, 5), "Rastrigin": (H.rastrigin, -5.12, 5.12),
             "Rosenbrock": (H.rosenbrock, -5, 10), "Ackley": (H.ackley, -32, 32),
             "Griewank": (H.griewank, -600, 600), "Schwefel": (H.schwefel, -500, 500)}
    per = {}
    with open(os.path.join(RES, "g2_continuous.csv"), "w") as fp:
        fp.write("problem,qpso_laplace,qpso_gaussian,pycma,de\n")
        for name, (f, lo, hi) in funcs.items():
            r = {k: [] for k in ["lap", "gau", "cma", "de"]}
            for s in range(SEEDS):
                r["lap"].append(H.qpso(f, d, s, gen, pop, lo, hi))
                r["gau"].append(H.qpso_gaussian(f, d, s, gen, pop, lo, hi))
                r["cma"].append(H.pycma_run(f, d, s, budget, lo, hi))
                r["de"].append(H.de_scipy(f, d, s, budget, lo, hi))
            per[name] = r
            m = {k: np.median(v) for k, v in r.items()}
            fp.write(f"{name},{m['lap']:.6e},{m['gau']:.6e},{m['cma']:.6e},{m['de']:.6e}\n")
            print(f"  {name:11} QPSO-Lap {m['lap']:.3e}  QPSO-Gauss {m['gau']:.3e}  "
                  f"pycma {m['cma']:.3e}  DE {m['de']:.3e}")
    print("  per-problem Wilcoxon (Laplace vs Gaussian well; QPSO vs pycma):")
    for name in funcs:
        p1, d1 = wtest(per[name]["lap"], per[name]["gau"])
        p2, d2 = wtest(per[name]["lap"], per[name]["cma"])
        print(f"    {name:11} Lap-vs-Gauss p={p1:.2e} d={d1:+.2f}  |  QPSO-vs-pycma p={p2:.2e} d={d2:+.2f}")


if __name__ == "__main__":
    print("G2 (30 seeds). BINARY: reduction twin + schedule + quantum-residual:")
    binary()
    print("\nG2 CONTINUOUS: operator-swap (Laplace vs Gaussian well) + vs pycma/DE:")
    continuous()


def bipop_check(seeds=30):
    """G4: script-generated BIPOP-CMA vs single-CMA vs QPSO on the multimodal functions where QPSO
    edged single-run CMA. Writes results/g3_bipop.csv (replaces the earlier hand-typed table)."""
    d, pop, gen, budget = 10, 20, 250, 5000
    funcs = {"Rastrigin": (H.rastrigin, -5.12, 5.12), "Schwefel": (H.schwefel, -500, 500),
             "Griewank": (H.griewank, -600, 600), "Ackley": (H.ackley, -32, 32)}
    with open(os.path.join(RES, "g3_bipop.csv"), "w") as fp:
        fp.write("problem,qpso_laplace_med,single_cma_med,bipop_cma_med\n")
        for name, (f, lo, hi) in funcs.items():
            lap = [H.qpso(f, d, s, gen, pop, lo, hi) for s in range(seeds)]
            sc = [H.pycma_run(f, d, s, budget, lo, hi) for s in range(seeds)]
            bp = [H.bipop_cma(f, d, s, budget, lo, hi) for s in range(seeds)]
            fp.write(f"{name},{np.median(lap):.6e},{np.median(sc):.6e},{np.median(bp):.6e}\n")
            print(f"  {name:11} QPSO {np.median(lap):.3e}  single-CMA {np.median(sc):.3e}  "
                  f"BIPOP {np.median(bp):.3e}")
