"""Extra experiments that deepen the paper (mechanism, scaling, sensitivity). Writes results/*.csv.
  E_mech: WHY the sqrt-schedule helps -- track probability-vector variance p(1-p) over generations on
          LeadingOnes for const-PBIL / sched-PBIL / QEA. The schedule preserves diversity (keeps p away
          from the 0/1 boundaries) longer, resisting premature commitment.
  E_dim:  continuous dimension scaling d=10,20,30 -- CMA-ES dominance over QI strengthens with d.
  E_delta: sensitivity of the schedule benefit to the step size delta.
"""
import os, numpy as np
import harness as H

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results"); os.makedirs(RES, exist_ok=True)


def _run_trace(kind, d, seed, gen, pop, delta):
    """Return per-generation mean probability-vector variance p(1-p) (diversity proxy)."""
    rng = np.random.default_rng(seed); f = H.leadingones
    if kind == "qea":
        theta = np.full(d, np.pi/4); bx = None; bf = -1; tr = []
        for _ in range(gen):
            p = np.sin(theta)**2; X = (rng.random((pop, d)) < p).astype(int); F = f(X); i = F.argmax()
            if F[i] > bf: bf, bx = F[i], X[i].copy()
            theta = np.clip(theta + delta*np.where(bx == 1, 1.0, -1.0), 1e-4, np.pi/2-1e-4)
            tr.append(np.mean(p*(1-p)))
        return tr
    p = np.full(d, 0.5); bx = None; bf = -1; tr = []; alpha = 2*delta
    for _ in range(gen):
        X = (rng.random((pop, d)) < p).astype(int); F = f(X); i = F.argmax()
        if F[i] > bf: bf, bx = F[i], X[i].copy()
        lr = alpha*(2*np.sqrt(p*(1-p))) if kind == "sched" else alpha
        p = np.clip((1-lr)*p + lr*bx, 1e-4, 1-1e-4); tr.append(np.mean(p*(1-p)))
    return tr


def mechanism(seeds=20, d=60, gen=300, pop=20, delta=0.04):
    trs = {k: np.mean([_run_trace(k, d, s, gen, pop, delta) for s in range(seeds)], 0)
           for k in ["const", "sched", "qea"]}
    with open(os.path.join(RES, "e_mech.csv"), "w") as fp:
        fp.write("gen,const,sched,qea\n")
        for g in range(gen):
            fp.write(f"{g},{trs['const'][g]:.6e},{trs['sched'][g]:.6e},{trs['qea'][g]:.6e}\n")
    print("E_mech: diversity p(1-p) at gen 50 / 150 / 299:")
    for g in (50, 150, 299):
        print(f"   gen {g:3}  const {trs['const'][g]:.3e}  sched {trs['sched'][g]:.3e}  qea {trs['qea'][g]:.3e}")


def dim_scaling(seeds=15):
    funcs = {"Rastrigin": (H.rastrigin, -5.12, 5.12), "Ackley": (H.ackley, -32, 32)}
    with open(os.path.join(RES, "e_dim.csv"), "w") as fp:
        fp.write("problem,dim,qpso_med,cma_med,ratio\n")
        print("E_dim: QPSO vs CMA-ES median as dimension grows:")
        for name, (f, lo, hi) in funcs.items():
            for d in (10, 20, 30):
                budget = 500*d
                q = np.median([H.qpso(f, d, s, budget//20, 20, lo, hi) for s in range(seeds)])
                c = np.median([H.pycma_run(f, d, s, budget, lo, hi) for s in range(seeds)])
                fp.write(f"{name},{d},{q:.6e},{c:.6e},{q/max(c,1e-30):.3e}\n")
                print(f"   {name:9} d={d:2}  QPSO {q:.3e}  CMA {c:.3e}  QPSO/CMA {q/max(c,1e-30):.2e}")


def lr_sensitivity(seeds=30, d=60, gen=300, pop=20):
    """HONEST learning-rate comparison (fixes the confound of tying alpha=2*delta). We sweep the actual
    PBIL learning rate alpha INDEPENDENTLY for constant and scheduled PBIL on LeadingOnes and report each
    at its OWN optimum, plus the whole curve. This separates two distinct, honest benefits of the schedule:
    (a) a modest intrinsic edge at best-vs-best tuning, and (b) far greater robustness to the learning-rate
    choice (constant PBIL has a sharp optimum; the schedule holds a broad plateau)."""
    from scipy.stats import wilcoxon
    f = H.leadingones
    alphas = [0.005, 0.01, 0.02, 0.04, 0.06, 0.08, 0.12, 0.16, 0.24, 0.32]
    best_c = (-1.0, None); best_s = (-1.0, None)
    with open(os.path.join(RES, "e_lr.csv"), "w") as fp:
        fp.write("alpha,const,sched\n")
        print("E_lr: LeadingOnes vs INDEPENDENT learning rate alpha (const and sched tuned separately):")
        for a in alphas:
            c = np.mean([H.pbil(f, d, s, gen, pop, a, False) for s in range(seeds)])
            sc = np.mean([H.pbil(f, d, s, gen, pop, a, True) for s in range(seeds)])
            fp.write(f"{a},{c:.4f},{sc:.4f}\n")
            print(f"   alpha={a:5.3f}  const {c:5.1f}  sched {sc:5.1f}")
            if c > best_c[0]: best_c = (c, a)
            if sc > best_s[0]: best_s = (sc, a)
    cc = [H.pbil(f, d, s, gen, pop, best_c[1], False) for s in range(seeds)]
    ss = [H.pbil(f, d, s, gen, pop, best_s[1], True) for s in range(seeds)]
    p = wilcoxon(ss, cc).pvalue
    # robustness proxy: fraction of the peak retained across the swept range (higher = flatter/robust)
    import csv as _csv
    rows = list(_csv.DictReader(open(os.path.join(RES, "e_lr.csv"))))
    cvals = [float(r["const"]) for r in rows]; svals = [float(r["sched"]) for r in rows]
    c_ret = np.mean(cvals) / max(cvals); s_ret = np.mean(svals) / max(svals)
    print(f"   BEST const {best_c[0]:.1f} @ a={best_c[1]}  |  BEST sched {best_s[0]:.1f} @ a={best_s[1]}"
          f"  |  best-vs-best {best_s[0]-best_c[0]:+.1f}  (Wilcoxon p={p:.1e})")
    print(f"   robustness (mean/peak over swept alphas): const {c_ret:.2f}  sched {s_ret:.2f}"
          f"  (schedule flatter => less LR-sensitive)")


def delta_sweep(seeds=30, d=60, gen=300, pop=20):
    """Retained for the matched-CENTER-rate view (alpha=2*delta, i.e. QEA delta and PBIL rate matched at
    p=1/2). This shows the schedule's ROBUSTNESS: at a shared rate the constant rule is off its own optimum
    for most delta, so the gap here is a mistuning-tolerance gap, NOT a best-vs-best gap (see lr_sensitivity)."""
    with open(os.path.join(RES, "e_delta.csv"), "w") as fp:
        fp.write("delta,const_leadingones,sched_leadingones,benefit\n")
        print("E_delta: matched-center-rate (alpha=2*delta) view on LeadingOnes:")
        for delta in (0.01, 0.02, 0.04, 0.08, 0.16):
            alpha = 2*delta
            c = np.mean([H.pbil(H.leadingones, d, s, gen, pop, alpha, False) for s in range(seeds)])
            sc = np.mean([H.pbil(H.leadingones, d, s, gen, pop, alpha, True) for s in range(seeds)])
            fp.write(f"{delta},{c:.4f},{sc:.4f},{sc-c:.4f}\n")
            print(f"   delta={delta:.2f}  const {c:.1f}  sched {sc:.1f}  benefit +{sc-c:.1f}")


def per_function_sig(seeds=30):
    """Per-function Wilcoxon p + Cliff's delta for the three key binary comparisons (rigor)."""
    from scipy.stats import wilcoxon
    def cd(a, b):
        a, b = np.asarray(a), np.asarray(b); return float(np.mean(np.sign(a[:, None]-b[None, :])))
    d, pop, gen, delta = 60, 20, 300, 0.04; alpha = 2*delta
    funcs = {"OneMax": H.onemax, "Trap5": lambda x: H.trap(x, 5), "Trap4": lambda x: H.trap(x, 4),
             "LeadingOnes": H.leadingones, "NK-K2": lambda x: H.nk(x, 2, 0), "NK-K4": lambda x: H.nk(x, 4, 0)}
    with open(os.path.join(RES, "e_sig.csv"), "w") as fp:
        fp.write("problem,sched_vs_const_p,sched_vs_const_d,sched_vs_qea_p,sched_vs_qea_d\n")
        print("E_sig per-function Wilcoxon p (Cliff d):")
        for name, f in funcs.items():
            qea = [H.qea(f, d, s, gen, pop, delta) for s in range(seeds)]
            const = [H.pbil(f, d, s, gen, pop, alpha, False) for s in range(seeds)]
            sched = [H.pbil(f, d, s, gen, pop, alpha, True) for s in range(seeds)]
            p1 = wilcoxon(sched, const).pvalue if not np.allclose(sched, const) else 1.0
            p2 = wilcoxon(sched, qea).pvalue if not np.allclose(sched, qea) else 1.0
            fp.write(f"{name},{p1:.2e},{cd(sched,const):+.2f},{p2:.2e},{cd(sched,qea):+.2f}\n")
            print(f"   {name:11} sched>const p={p1:.1e} d={cd(sched,const):+.2f}  sched>qea p={p2:.1e} d={cd(sched,qea):+.2f}")


def robustness(seeds=30):
    """Ablation: is the sqrt-schedule advantage on LeadingOnes robust to population size and budget?
    We sweep pop in {5,10,20,40} at a fixed 6000-eval budget, then sweep budget at pop=20.
    A robust positive claim should show sched>=const across the whole grid, not at one operating point."""
    from scipy.stats import wilcoxon
    def cd(a, b):
        a, b = np.asarray(a), np.asarray(b); return float(np.mean(np.sign(a[:, None]-b[None, :])))
    d, delta = 60, 0.04; alpha = 2*delta; f = H.leadingones
    with open(os.path.join(RES, "e_robust.csv"), "w") as fp:
        fp.write("axis,value,const,sched,benefit,cliff_d,wilcoxon_p\n")
        print("E_robust: LeadingOnes sched-vs-const across population size (budget=6000):")
        for pop in (5, 10, 20, 40):
            gen = 6000 // pop
            c = [H.pbil(f, d, s, gen, pop, alpha, False) for s in range(seeds)]
            sc = [H.pbil(f, d, s, gen, pop, alpha, True) for s in range(seeds)]
            p = wilcoxon(sc, c).pvalue if not np.allclose(sc, c) else 1.0
            fp.write(f"pop,{pop},{np.mean(c):.3f},{np.mean(sc):.3f},{np.mean(sc)-np.mean(c):.3f},{cd(sc,c):+.3f},{p:.2e}\n")
            print(f"   pop={pop:2}  const {np.mean(c):5.1f}  sched {np.mean(sc):5.1f}  +{np.mean(sc)-np.mean(c):4.1f}  d={cd(sc,c):+.2f} p={p:.1e}")
        print("E_robust: LeadingOnes sched-vs-const across budget (pop=20):")
        for budget in (3000, 6000, 12000, 24000):
            gen = budget // 20
            c = [H.pbil(f, d, s, gen, 20, alpha, False) for s in range(seeds)]
            sc = [H.pbil(f, d, s, gen, 20, alpha, True) for s in range(seeds)]
            p = wilcoxon(sc, c).pvalue if not np.allclose(sc, c) else 1.0
            fp.write(f"budget,{budget},{np.mean(c):.3f},{np.mean(sc):.3f},{np.mean(sc)-np.mean(c):.3f},{cd(sc,c):+.3f},{p:.2e}\n")
            print(f"   budget={budget:5}  const {np.mean(c):5.1f}  sched {np.mean(sc):5.1f}  +{np.mean(sc)-np.mean(c):4.1f}  d={cd(sc,c):+.2f} p={p:.1e}")


def convergence(seeds=20):
    """Best-fitness convergence over generations on LeadingOnes for the four core methods."""
    d, pop, gen, delta = 60, 20, 300, 0.04; alpha = 2*delta
    def trace(kind, seed):
        rng = np.random.default_rng(seed); f = H.leadingones
        if kind == "qea":
            th = np.full(d, np.pi/4); bx=None; bf=-1; tr=[]
            for _ in range(gen):
                p=np.sin(th)**2; X=(rng.random((pop,d))<p).astype(int); F=f(X); i=F.argmax()
                if F[i]>bf: bf,bx=F[i],X[i].copy()
                th=np.clip(th+delta*np.where(bx==1,1.,-1.),1e-4,np.pi/2-1e-4); tr.append(bf)
            return tr
        p=np.full(d,0.5); bx=None; bf=-1; tr=[]
        for _ in range(gen):
            X=(rng.random((pop,d))<p).astype(int); F=f(X); i=F.argmax()
            if F[i]>bf: bf,bx=F[i],X[i].copy()
            lr=alpha*(2*np.sqrt(p*(1-p))) if kind=="sched" else alpha
            p=np.clip((1-lr)*p+lr*bx,1e-4,1-1e-4); tr.append(bf)
        return tr
    ks=["sched","const","qea"]
    trs={k:np.mean([trace(k,s) for s in range(seeds)],0) for k in ks}
    with open(os.path.join(RES,"e_conv.csv"),"w") as fp:
        fp.write("gen,sched,const,qea\n")
        for g in range(gen): fp.write(f"{g},{trs['sched'][g]:.4f},{trs['const'][g]:.4f},{trs['qea'][g]:.4f}\n")
    print(f"convergence LeadingOnes final: sched {trs['sched'][-1]:.1f} const {trs['const'][-1]:.1f} qea {trs['qea'][-1]:.1f}")


def repair(seeds=30):
    """Decomposition-repair ablation (validates Prop 1 causally). Ladder on the six binary problems:
    QEA (sign-only) -> QEA-repaired (proportional, same sin^2 state) -> PBIL-sched. If the sign-only
    coupling is the culprit, the single repair should close most of the QEA->sched gap."""
    from scipy.stats import wilcoxon
    def cd(a, b):
        a, b = np.asarray(a), np.asarray(b); return float(np.mean(np.sign(a[:, None]-b[None, :])))
    d, pop, gen, delta = 60, 20, 300, 0.04; alpha = 2*delta
    funcs = {"OneMax": H.onemax, "Trap5": lambda x: H.trap(x, 5), "Trap4": lambda x: H.trap(x, 4),
             "LeadingOnes": H.leadingones, "NK-K2": lambda x: H.nk(x, 2, 0), "NK-K4": lambda x: H.nk(x, 4, 0)}
    with open(os.path.join(RES, "e_repair.csv"), "w") as fp:
        fp.write("problem,qea,qea_repaired,pbil_sched,recovered_frac,rep_vs_qea_p,rep_vs_qea_d\n")
        print("E_repair ladder QEA -> QEA-repaired -> PBIL-sched:")
        for name, f in funcs.items():
            qea = [H.qea(f, d, s, gen, pop, delta) for s in range(seeds)]
            rep = [H.qea_repaired(f, d, s, gen, pop, delta) for s in range(seeds)]
            sch = [H.pbil(f, d, s, gen, pop, alpha, True) for s in range(seeds)]
            mq, mr, ms = np.mean(qea), np.mean(rep), np.mean(sch)
            frac = (mr-mq)/(ms-mq) if abs(ms-mq) > 1e-9 else float('nan')
            p = wilcoxon(rep, qea).pvalue if not np.allclose(rep, qea) else 1.0
            fp.write(f"{name},{mq:.3f},{mr:.3f},{ms:.3f},{frac:.3f},{p:.2e},{cd(rep,qea):+.3f}\n")
            print(f"   {name:11} QEA {mq:5.1f} -> repaired {mr:5.1f} -> sched {ms:5.1f}  recovered {frac*100:4.0f}%  p={p:.1e} d={cd(rep,qea):+.2f}")


def schedule_shape(seeds=30):
    """Deflation deepener: is the QEA-derived sqrt(p(1-p)) schedule privileged, or is any concave,
    boundary-vanishing schedule roughly as good? All schedules are normalized to g(0.5)=1 so they share
    the same peak rate and differ only in boundary decay. If a whole family helps, the specific 'quantum'
    schedule is not magic -- it is one member of a classical family. LeadingOnes, 30 seeds."""
    from scipy.stats import wilcoxon
    def cd(a, b):
        a, b = np.asarray(a), np.asarray(b); return float(np.mean(np.sign(a[:, None]-b[None, :])))
    d, pop, gen, delta = 60, 20, 300, 0.04; alpha = 2*delta; f = H.leadingones
    eps = 1e-12
    scheds = {
        "const": (lambda p: np.ones_like(p)),
        "sqrt_pq_QEA": (lambda p: 2*np.sqrt(p*(1-p))),                # g(.5)=1
        "pq_quadratic": (lambda p: 4*p*(1-p)),                        # g(.5)=1
        "pq_quarter": (lambda p: (p*(1-p))**0.25 / (0.25**0.25)),     # g(.5)=1
        "tent_min": (lambda p: 2*np.minimum(p, 1-p)),                 # g(.5)=1
    }
    base = None
    with open(os.path.join(RES, "e_shape.csv"), "w") as fp:
        fp.write("schedule,mean_best,vs_const_benefit,vs_const_p,vs_const_d\n")
        print("E_shape: LeadingOnes across boundary-vanishing schedule shapes (all g(0.5)=1):")
        const_runs = None
        for name, g in scheds.items():
            runs = [H.pbil_g(f, d, s, gen, pop, alpha, g) for s in range(seeds)]
            if name == "const":
                const_runs = runs; ben, p, dd = 0.0, 1.0, 0.0
            else:
                ben = np.mean(runs) - np.mean(const_runs)
                p = wilcoxon(runs, const_runs).pvalue if not np.allclose(runs, const_runs) else 1.0
                dd = cd(runs, const_runs)
            fp.write(f"{name},{np.mean(runs):.3f},{ben:+.3f},{p:.2e},{dd:+.3f}\n")
            print(f"   {name:20} mean {np.mean(runs):5.1f}  vs const {ben:+5.1f}  p={p:.1e} d={dd:+.2f}")


def run_all():
    """Reproduce every extra CSV the paper cites (deterministic; fixed seeds)."""
    mechanism(); dim_scaling(); delta_sweep(); lr_sensitivity(); per_function_sig(); convergence(seeds=30)
    robustness(); repair(); schedule_shape()


if __name__ == "__main__":
    run_all()
