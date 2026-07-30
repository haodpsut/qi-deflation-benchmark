"""
G1 feasibility harness for the deflationary-QI paper. Tests the two make-or-break questions with
STRONG classical baselines (no strawman): does the reduction hold as an operator-swap, and is the
sqrt-schedule's benefit a real regime effect, while QI never beats CMA-ES / DE (the deflationary
point)?

Binary:    OneMax / Trap-5 / NK-landscape  x { QEA, PBIL-const, PBIL-sqrt-sched, UMDA }
Continuous: sphere/Rastrigin/Rosenbrock/Ackley x { QPSO, Gaussian-EDA(=QPSO's reduction), CMA-ES, DE }
Param-matched (pop, budget, effective LR), multi-seed. numpy + scipy only.
"""
import numpy as np
from scipy.optimize import differential_evolution

# ============================== fitness (all MINIMIZED: we negate the binary maximizers) ==========
def onemax(x): return x.sum(-1)
def trap(x, k=5):
    d = x.shape[-1]; t = np.zeros(x.shape[:-1])
    for i in range(0, d, k):
        s = x[..., i:i+k].sum(-1); t += np.where(s == k, k, k-1-s)
    return t
def nk(x, K=3, seed=0):
    d = x.shape[-1]; rng = np.random.default_rng(seed)
    tables = rng.random((d, 1 << (K+1)))
    idx = np.zeros(x.shape[:-1])
    for i in range(d):
        code = np.zeros(x.shape[:-1], dtype=int)
        for j in range(K+1):
            code = code * 2 + x[..., (i+j) % d].astype(int)
        idx += tables[i][code]
    return idx / d * 30      # scale to ~OneMax range for comparability

def sphere(x): return np.sum(x*x, -1)
def rastrigin(x): return 10*x.shape[-1] + np.sum(x*x - 10*np.cos(2*np.pi*x), -1)
def rosenbrock(x): return np.sum(100*(x[...,1:]-x[...,:-1]**2)**2 + (1-x[...,:-1])**2, -1)
def ackley(x):
    d = x.shape[-1]
    return (-20*np.exp(-0.2*np.sqrt(np.sum(x*x,-1)/d))
            - np.exp(np.sum(np.cos(2*np.pi*x),-1)/d) + 20 + np.e)


# ============================== BINARY algorithms ==================================================
def qea(fit, d, seed, gen, pop, delta):
    rng = np.random.default_rng(seed); theta = np.full(d, np.pi/4); bx, bf = None, -1e18
    for _ in range(gen):
        p = np.sin(theta)**2; X = (rng.random((pop, d)) < p).astype(int); F = fit(X); i = F.argmax()
        if F[i] > bf: bf, bx = F[i], X[i].copy()
        theta = np.clip(theta + delta*np.where(bx == 1, 1.0, -1.0), 1e-4, np.pi/2-1e-4)
    return bf

def qea_repaired(fit, d, seed, gen, pop, delta):
    """QEA's own sin^2(theta) state representation, but with the sign-only rotation replaced by a
    distance-proportional one: theta <- theta + delta*(b - p). This keeps the 'quantum' angle
    parameterization (Prop 1's schedule factor is exactly the d p/d theta of sin^2) and restores the
    proportional coupling that Prop 1 says QEA discards. If the decomposition is right, this single
    intervention should lift QEA to the scheduled-PBIL level -- isolating the sign-only coupling as the
    culprit and clearing the sin^2 representation itself of blame."""
    rng = np.random.default_rng(seed); theta = np.full(d, np.pi/4); bx, bf = None, -1e18
    for _ in range(gen):
        p = np.sin(theta)**2; X = (rng.random((pop, d)) < p).astype(int); F = fit(X); i = F.argmax()
        if F[i] > bf: bf, bx = F[i], X[i].copy()
        theta = np.clip(theta + delta*(bx - p), 1e-4, np.pi/2-1e-4)
    return bf

def pbil(fit, d, seed, gen, pop, alpha, sched):
    rng = np.random.default_rng(seed); p = np.full(d, 0.5); bx, bf = None, -1e18
    for _ in range(gen):
        X = (rng.random((pop, d)) < p).astype(int); F = fit(X); i = F.argmax()
        if F[i] > bf: bf, bx = F[i], X[i].copy()
        lr = alpha*(2*np.sqrt(p*(1-p))) if sched else alpha
        p = np.clip((1-lr)*p + lr*bx, 1e-4, 1-1e-4)
    return bf

def pbil_g(fit, d, seed, gen, pop, alpha, g):
    """PBIL whose per-step learning rate is alpha*g(p) for an arbitrary schedule g. Used to test whether
    the QEA-derived sqrt(p(1-p)) is privileged or just one of a family of concave boundary-vanishing
    schedules. g is normalized by the caller so g(0.5)=1, i.e. all schedules share the same peak rate at
    the center and differ only in how fast the rate decays toward the 0/1 boundaries (a fair comparison)."""
    rng = np.random.default_rng(seed); p = np.full(d, 0.5); bx, bf = None, -1e18
    for _ in range(gen):
        X = (rng.random((pop, d)) < p).astype(int); F = fit(X); i = F.argmax()
        if F[i] > bf: bf, bx = F[i], X[i].copy()
        lr = np.clip(alpha*g(p), 0.0, 1.0)
        p = np.clip((1-lr)*p + lr*bx, 1e-4, 1-1e-4)
    return bf

def umda_bin(fit, d, seed, gen, pop):
    rng = np.random.default_rng(seed); p = np.full(d, 0.5); bf = -1e18
    for _ in range(gen):
        X = (rng.random((pop, d)) < p).astype(int); F = fit(X)
        bf = max(bf, F.max()); sel = X[F.argsort()[-pop//2:]]; p = np.clip(sel.mean(0), 1e-4, 1-1e-4)
    return bf


# ============================== CONTINUOUS algorithms ==============================================
def qpso(fit, d, seed, gen, pop, lo, hi, beta0=1.0):
    rng = np.random.default_rng(seed); X = rng.uniform(lo, hi, (pop, d))
    pbest = X.copy(); pf = fit(X); g = pbest[pf.argmin()].copy(); gf = pf.min()
    for t in range(gen):
        beta = beta0 - 0.5*beta0*t/gen; C = pbest.mean(0)
        phi = rng.random((pop, d)); P = phi*pbest + (1-phi)*g
        u = rng.random((pop, d)); s = np.where(rng.random((pop, d)) < 0.5, 1.0, -1.0)
        X = np.clip(P + s*beta*np.abs(C - X)*np.log(1/np.clip(u,1e-12,1)), lo, hi)
        F = fit(X); imp = F < pf; pbest[imp] = X[imp]; pf[imp] = F[imp]
        if pf.min() < gf: gf = pf.min(); g = pbest[pf.argmin()].copy()
    return gf

def gaussian_eda(fit, d, seed, gen, pop, lo, hi):
    # QPSO's reduction target: sample around mean-best with a distance-shrinking (self-adaptive) scale
    rng = np.random.default_rng(seed); X = rng.uniform(lo, hi, (pop, d)); bf = 1e18
    mean = X.mean(0)
    for _ in range(gen):
        F = fit(X); bf = min(bf, F.min()); sel = X[F.argsort()[:pop//2]]
        mean = sel.mean(0); sig = sel.std(0) + 1e-9
        X = np.clip(mean + rng.normal(0, 1, (pop, d))*sig, lo, hi)
    return bf

def cma_es(fit, d, seed, budget, lo, hi):
    # compact (mu/mu_w, lambda)-CMA-ES (Hansen tutorial), pure numpy
    rng = np.random.default_rng(seed)
    xmean = rng.uniform(lo, hi, d); sigma = 0.3*(hi-lo)
    lam = 4 + int(3*np.log(d)); mu = lam//2
    w = np.log(mu+0.5) - np.log(np.arange(1, mu+1)); w /= w.sum(); mueff = 1/np.sum(w**2)
    cc = (4+mueff/d)/(d+4+2*mueff/d); cs = (mueff+2)/(d+mueff+5)
    c1 = 2/((d+1.3)**2+mueff); cmu = min(1-c1, 2*(mueff-2+1/mueff)/((d+2)**2+mueff))
    damps = 1 + 2*max(0, np.sqrt((mueff-1)/(d+1))-1) + cs
    pc = np.zeros(d); ps = np.zeros(d); C = np.eye(d); chiN = np.sqrt(d)*(1-1/(4*d)+1/(21*d*d))
    bf = 1e18; evals = 0
    while evals < budget:
        try: B, Dg, _ = np.linalg.svd(C); Dsq = np.sqrt(np.maximum(Dg, 1e-20))
        except np.linalg.LinAlgError: break
        Z = rng.normal(0, 1, (lam, d)); Y = (Z*Dsq) @ B.T; X = np.clip(xmean + sigma*Y, lo, hi)
        F = fit(X); evals += lam; bf = min(bf, F.min()); idx = F.argsort()[:mu]
        xold = xmean.copy(); xmean = (w[:, None]*X[idx]).sum(0)
        yw = (xmean - xold)/sigma
        Cinvsqrt = B @ np.diag(1/Dsq) @ B.T
        ps = (1-cs)*ps + np.sqrt(cs*(2-cs)*mueff)*(Cinvsqrt @ yw)
        hsig = np.linalg.norm(ps)/np.sqrt(1-(1-cs)**(2*evals/lam))/chiN < 1.4+2/(d+1)
        pc = (1-cc)*pc + hsig*np.sqrt(cc*(2-cc)*mueff)*yw
        ys = (X[idx]-xold)/sigma
        C = ((1-c1-cmu)*C + c1*(np.outer(pc, pc) + (1-hsig)*cc*(2-cc)*C)
             + cmu*(w[:, None]*ys).T @ ys)
        C = np.triu(C) + np.triu(C, 1).T
        sigma *= np.exp((cs/damps)*(np.linalg.norm(ps)/chiN - 1))
        sigma = min(sigma, hi-lo)
    return bf

def de_scipy(fit, d, seed, budget, lo, hi):
    r = differential_evolution(lambda z: float(fit(z[None])[0]), [(lo, hi)]*d, seed=seed,
                               maxiter=budget//(15*d)+1, popsize=15, polish=False, tol=0)
    return r.fun


def qpso_gaussian(fit, d, seed, gen, pop, lo, hi, beta0=1.0):
    """OPERATOR-SWAP for Thm 2: QPSO with the Laplace delta-well replaced by a Gaussian well of
    matched scale (beta|C-x|). Everything else identical -> isolates the (minor, regime-dependent) quantum Laplace tail."""
    rng = np.random.default_rng(seed); X = rng.uniform(lo, hi, (pop, d))
    pbest = X.copy(); pf = fit(X); g = pbest[pf.argmin()].copy(); gf = pf.min()
    for t in range(gen):
        beta = beta0 - 0.5*beta0*t/gen; C = pbest.mean(0)
        phi = rng.random((pop, d)); P = phi*pbest + (1-phi)*g
        X = np.clip(P + beta*np.abs(C - X)*rng.normal(0, 1, (pop, d)), lo, hi)   # Gaussian well
        F = fit(X); imp = F < pf; pbest[imp] = X[imp]; pf[imp] = F[imp]
        if pf.min() < gf: gf = pf.min(); g = pbest[pf.argmin()].copy()
    return gf


def cma_restart(fit, d, seed, budget, lo, hi, restarts=3):
    """IPOP-lite: independent CMA-ES restarts within the budget (fair strong baseline on multimodal)."""
    best = 1e18
    for k in range(restarts):
        best = min(best, cma_es(fit, d, seed + 1000*k, budget // restarts, lo, hi))
    return best


# ---- extra functions ----
def leadingones(x):
    d = x.shape[-1]; c = np.cumprod(x, axis=-1); return c.sum(-1)   # length of leading 1-prefix
def griewank(x):
    d = x.shape[-1]; i = np.arange(1, d+1)
    return np.sum(x*x, -1)/4000 - np.prod(np.cos(x/np.sqrt(i)), -1) + 1
def schwefel(x):
    d = x.shape[-1]; return 418.9829*d - np.sum(x*np.sin(np.sqrt(np.abs(x))), -1)


# ---- PBIL-SIGN: the exact classical twin of QEA (sqrt-schedule + sign-only coupling in p-space) ----
def pbil_sign(fit, d, seed, gen, pop, delta):
    """QEA rendered in probability space: Delta p = 2 sqrt(p(1-p)) delta sign(b-p). If this matches
    QEA, the reduction (Thm 1) is confirmed AND the harmful component is isolated as the sign-only
    coupling (this twin drops proportionality just like QEA)."""
    rng = np.random.default_rng(seed); p = np.full(d, 0.5); bx, bf = None, -1e18
    for _ in range(gen):
        X = (rng.random((pop, d)) < p).astype(int); F = fit(X); i = F.argmax()
        if F[i] > bf: bf, bx = F[i], X[i].copy()
        step = 2*np.sqrt(p*(1-p))*delta*np.sign(bx - p)
        p = np.clip(p + step, 1e-4, 1-1e-4)
    return bf


def pycma_run(fit, d, seed, budget, lo, hi):
    """Reference CMA-ES (pycma) with bounds + restarts implicit via budget; the definitive baseline."""
    import cma
    rng = np.random.default_rng(seed); x0 = rng.uniform(lo, hi, d)
    es = cma.CMAEvolutionStrategy(list(x0), 0.3*(hi-lo),
                                  {'bounds': [lo, hi], 'seed': int(seed)+1, 'maxfevals': budget,
                                   'verbose': -9, 'verb_disp': 0})
    best = 1e18
    while not es.stop():
        XX = es.ask(); F = [float(fit(np.asarray(x)[None])[0]) for x in XX]
        es.tell(XX, F); best = min(best, min(F))
    return best


def bipop_cma(fit, d, seed, budget, lo, hi):
    """Reference CMA-ES with restarts (BIPOP-lite via pycma's built-in restarts) -- the definitive
    multimodal baseline. Closes the single-run-CMA weakness on Rastrigin/Schwefel."""
    import cma
    rng = np.random.default_rng(seed); x0 = list(rng.uniform(lo, hi, d))
    res = cma.fmin(lambda z: float(fit(np.asarray(z)[None])[0]), x0, 0.3*(hi-lo),
                   {'bounds': [lo, hi], 'seed': int(seed)+1, 'maxfevals': budget,
                    'verbose': -9, 'verb_disp': 0}, restarts=4, bipop=True)
    return float(res[1])
