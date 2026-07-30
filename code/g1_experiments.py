"""G1 feasibility experiments. Writes results/*.csv. Answers:
  (A) BINARY regime map, effective-LR-matched: is QEA's deficit vs its PBIL-sqrt distillation robust,
      and on which problems does the sqrt-schedule beat constant PBIL (the positive insight)?
  (B) CONTINUOUS: does QPSO match its Gaussian-EDA reduction (operator-swap), and does QI stay BELOW
      the strong classical baselines CMA-ES / DE (the deflationary point, QI-not-hero)?
"""
import os, numpy as np
import harness as H

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results"); os.makedirs(RES, exist_ok=True)
SEEDS = 20

# ---------- (A) binary ----------
def binary():
    d, pop, gen, delta = 60, 20, 300, 0.04
    alpha = 2*delta                                   # effective-LR match: QEA peak step = PBIL peak
    funcs = {"OneMax": H.onemax, "Trap5": H.trap,
             "NK": lambda x: H.nk(x, K=3, seed=0)}
    rows = []
    for name, f in funcs.items():
        r = {"qea": [], "pbil_const": [], "pbil_sched": [], "umda": []}
        for s in range(SEEDS):
            r["qea"].append(H.qea(f, d, s, gen, pop, delta))
            r["pbil_const"].append(H.pbil(f, d, s, gen, pop, alpha, sched=False))
            r["pbil_sched"].append(H.pbil(f, d, s, gen, pop, alpha, sched=True))
            r["umda"].append(H.umda_bin(f, d, s, gen, pop))
        m = {k: np.mean(v) for k, v in r.items()}
        rows.append((name, m))
        print(f"  {name:7} QEA {m['qea']:.2f}  PBIL-const {m['pbil_const']:.2f}  "
              f"PBIL-sched {m['pbil_sched']:.2f}  UMDA {m['umda']:.2f}  (opt {d})")
    with open(os.path.join(RES, "g1_binary.csv"), "w") as fp:
        fp.write("problem,qea,pbil_const,pbil_sched,umda\n")
        for name, m in rows:
            fp.write(f"{name},{m['qea']:.4f},{m['pbil_const']:.4f},{m['pbil_sched']:.4f},{m['umda']:.4f}\n")
    return rows

# ---------- (B) continuous ----------
def continuous():
    d, pop, gen, budget = 10, 20, 250, 5000
    funcs = {"Sphere": (H.sphere, -5, 5), "Rastrigin": (H.rastrigin, -5.12, 5.12),
             "Rosenbrock": (H.rosenbrock, -5, 10), "Ackley": (H.ackley, -32, 32)}
    rows = []
    for name, (f, lo, hi) in funcs.items():
        r = {"qpso_lap": [], "qpso_gauss": [], "cma": [], "de": []}
        for s in range(SEEDS):
            r["qpso_lap"].append(H.qpso(f, d, s, gen, pop, lo, hi))            # Laplace well ("quantum")
            r["qpso_gauss"].append(H.qpso_gaussian(f, d, s, gen, pop, lo, hi)) # operator-swap: Gaussian well
            r["cma"].append(H.cma_restart(f, d, s, budget, lo, hi))           # fair strong baseline (IPOP-lite)
            r["de"].append(H.de_scipy(f, d, s, budget, lo, hi))
        m = {k: np.median(v) for k, v in r.items()}      # median (robust) for continuous
        rows.append((name, m))
        print(f"  {name:11} QPSO-Lap {m['qpso_lap']:.3e}  QPSO-Gauss {m['qpso_gauss']:.3e}  "
              f"CMA-restart {m['cma']:.3e}  DE {m['de']:.3e}")
    with open(os.path.join(RES, "g1_continuous.csv"), "w") as fp:
        fp.write("problem,qpso_laplace,qpso_gaussian_swap,cma_restart,de\n")
        for name, m in rows:
            fp.write(f"{name},{m['qpso_lap']:.6e},{m['qpso_gauss']:.6e},{m['cma']:.6e},{m['de']:.6e}\n")
    return rows


if __name__ == "__main__":
    print("(A) BINARY (effective-LR matched, 20 seeds): does QEA lose to its PBIL-sqrt distillation, "
          "and where does sqrt-schedule help?")
    binary()
    print("\n(B) CONTINUOUS (median MSE-to-opt, 20 seeds): QPSO vs its Gaussian-EDA reduction vs strong "
          "CMA-ES/DE (QI should NOT beat CMA-ES/DE):")
    continuous()
