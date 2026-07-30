"""G1 hard-constraint checker for the deflationary-QI comparison: verifies the comparison is
PARAM-MATCHED (equal population, budget, and matched effective learning rate) so no method is
advantaged by more compute. Positive control (--self-test) injects a budget/LR mismatch and must
catch it. A comparison that is not param-matched invalidates any 'X beats Y' reading.
"""
import sys


def check(cfg, budget_tol=0.0):
    rows = []
    # C1 equal population across the binary methods
    pops = {k: v["pop"] for k, v in cfg.items() if "pop" in v}
    c1 = len(set(pops.values())) <= 1
    rows.append(("C1 equal population", c1, pops))
    # C2 equal evaluation budget (pop*gen or explicit budget) within tolerance
    budg = {k: v.get("budget", v.get("pop", 0) * v.get("gen", 0)) for k, v in cfg.items()}
    b0 = max(budg.values()); c2 = all(abs(b - b0) <= budget_tol * b0 for b in budg.values())
    rows.append(("C2 matched budget", c2, budg))
    # C3 center-rate matched (QEA and PBIL give the same per-step change of p AT p=1/2: delta == alpha/2).
    # NOTE: this matches the rate at the CENTER only; the global-max per-step step differs across rules
    # (the schedule vanishes at the boundaries, a constant rate does not). Best-vs-best tuning is reported
    # separately (lr_sensitivity); center-matching is a robustness view, not an equal-max-step claim.
    qea_lr = cfg.get("qea", {}).get("delta")
    pbil_lr = cfg.get("pbil", {}).get("alpha")
    c3 = (qea_lr is None or pbil_lr is None) or abs(qea_lr - pbil_lr / 2) < 1e-9
    rows.append(("C3 matched center rate at p=1/2 (delta==alpha/2)", c3, {"delta": qea_lr, "alpha": pbil_lr}))

    print(f"{'constraint':<42}{'ok?':>6}  detail")
    for name, ok, det in rows:
        print(f"{name:<42}{('YES' if ok else 'NO VIOLATION'):>6}  {det}")
    feasible = all(r[1] for r in rows)
    print(f"\n=> {'PARAM-MATCHED (fair)' if feasible else 'NOT MATCHED (comparison invalid)'}")
    return feasible


# the actual configuration used by g1_experiments.py
REAL = {
    "qea":  {"pop": 20, "gen": 300, "delta": 0.04},
    "pbil": {"pop": 20, "gen": 300, "alpha": 0.08},
    "umda": {"pop": 20, "gen": 300},
}

if __name__ == "__main__":
    if "--self-test" in sys.argv:
        print("=== POSITIVE CONTROL: inject budget + LR mismatch, checker MUST catch ===")
        bad = {"qea": {"pop": 20, "gen": 300, "delta": 0.04},
               "pbil": {"pop": 40, "gen": 300, "alpha": 0.20}}   # 2x pop, unmatched LR
        ok = check(bad)
        if ok:
            print("!!! checker FAILED to catch the injected mismatch -> broken"); sys.exit(3)
        print("\nPositive control PASS: injected pop/budget/LR mismatch was caught.")
        sys.exit(0)
    else:
        ok = check(REAL)
        sys.exit(0 if ok else 2)
