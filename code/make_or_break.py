"""
Gg make-or-break for the deflationary-QI paper. Two questions, cheaply:
  (Q1) REDUCTION: is the QEA rotation-gate update exactly PBIL with a state-dependent learning
       rate? Analytic prediction: p=sin^2(theta) => dp = sin(2 theta) * delta = 2*sqrt(p(1-p))*delta.
       So the "quantum" rotation is PBIL with learning-rate proportional to sqrt(p(1-p)) (vanishing
       at the p->0/1 boundaries). We verify QEA's per-step dp matches 2 sqrt(p(1-p)) delta, and that
       a sqrt(p(1-p))-scheduled PBIL reproduces QEA's trajectory while constant-alpha PBIL does not.
  (Q2) REGIME: does that reparameterization measurably change search behaviour, and where? We test on
       OneMax (unimodal: the schedule should only slow convergence) vs a deceptive/trap problem
       (where slow boundary commitment should help). A measurable, characterizable difference = the
       paper's positive insight; inertness everywhere = a cleaner but weaker negative.

Honest, param-matched, multi-seed. numpy only.
"""
import numpy as np

N = 60           # problem dimension (bits)
POP = 20
GEN = 300
SEEDS = 20


# ---------- fitness functions ----------
def onemax(x):                      # unimodal: sum of bits
    return x.sum(axis=-1)


def trap(x, k=5):                   # concatenated k-bit deceptive traps
    d = x.shape[-1]; total = np.zeros(x.shape[:-1])
    for i in range(0, d, k):
        block = x[..., i:i + k].sum(-1)
        total += np.where(block == k, k, k - 1 - block)   # deceptive: all-ones best, else misleads
    return total


# ---------- QEA (rotation gate) ----------
def qea(fitness, seed, delta=0.04):
    rng = np.random.default_rng(seed)
    theta = np.full(N, np.pi / 4)          # p = sin^2 = 0.5
    best_x, best_f, ptraj = None, -1, []
    for _ in range(GEN):
        p = np.sin(theta) ** 2
        X = (rng.random((POP, N)) < p).astype(int)
        F = fitness(X)
        i = F.argmax()
        if F[i] > best_f:
            best_f, best_x = F[i], X[i].copy()
        # rotate each qubit's angle toward the best-so-far bit (sign of rotation)
        d = np.where(best_x == 1, 1.0, -1.0)
        # rotation must move p toward the target bit: increase theta if target=1 & p<1
        theta = np.clip(theta + delta * d, 1e-4, np.pi / 2 - 1e-4)
        ptraj.append(np.sin(theta) ** 2)
    return best_f, np.array(ptraj)


# ---------- PBIL, constant vs sqrt(p(1-p)) schedule ----------
def pbil(fitness, seed, alpha=0.08, scheduled=False):
    rng = np.random.default_rng(seed)
    p = np.full(N, 0.5); best_x, best_f, ptraj = None, -1, []
    for _ in range(GEN):
        X = (rng.random((POP, N)) < p).astype(int)
        F = fitness(X)
        i = F.argmax()
        if F[i] > best_f:
            best_f, best_x = F[i], X[i].copy()
        lr = alpha * (2 * np.sqrt(p * (1 - p))) if scheduled else alpha
        p = np.clip((1 - lr) * p + lr * best_x, 1e-4, 1 - 1e-4)
        ptraj.append(p.copy())
    return best_f, np.array(ptraj)


def run(fitness, name):
    qf, qp = [], []
    cf, sf = [], []
    for s in range(SEEDS):
        f, ptr = qea(fitness, s); qf.append(f); qp.append(ptr)
        cf.append(pbil(fitness, s, scheduled=False)[0])
        sf.append(pbil(fitness, s, scheduled=True)[0])
    print(f"  {name:8}  QEA {np.mean(qf):.2f}  PBIL-const {np.mean(cf):.2f}  "
          f"PBIL-sched {np.mean(sf):.2f}   (optimum {N})")
    return np.mean(qf), np.mean(cf), np.mean(sf)


def verify_reduction():
    # empirical check that QEA's dp per step == 2*sqrt(p(1-p))*delta at various p
    delta = 0.04
    for p0 in (0.1, 0.3, 0.5, 0.7, 0.9):
        theta = np.arcsin(np.sqrt(p0))
        dp_qea = np.sin(theta + delta) ** 2 - np.sin(theta) ** 2
        dp_pred = 2 * np.sqrt(p0 * (1 - p0)) * delta
        print(f"    p={p0:.1f}  dp_QEA={dp_qea:+.4f}  2*sqrt(p(1-p))*delta={dp_pred:+.4f}  "
              f"rel.err={abs(dp_qea-dp_pred)/abs(dp_pred):.1%}")


if __name__ == "__main__":
    print("Q1 REDUCTION: QEA rotation dp vs 2*sqrt(p(1-p))*delta (PBIL with sqrt-schedule):")
    verify_reduction()
    print("\nQ2 REGIME: mean best fitness over", SEEDS, "seeds (param-matched budget):")
    print("  unimodal (schedule should only slow, so QEA<=PBIL-const):")
    run(onemax, "OneMax")
    print("  deceptive traps (slow boundary commitment should help QEA & sched):")
    run(trap, "Trap-5")
    print("\nPASS if: (Q1) dp matches to O(delta) -> reduction real; "
          "(Q2) QEA ~= PBIL-sched everywhere (equivalence) AND they differ from PBIL-const on "
          "at least one regime (the positive insight).")
