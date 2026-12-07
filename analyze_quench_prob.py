#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Profile-likelihood analysis of the quenching-probability asymptotics."""

import csv, json, math, os, sys
import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))


def load(ens):
    rows = list(csv.DictReader(open(os.path.join(BASE, f"quench_prob_summary_{ens}.csv"), encoding="utf-8")))
    out = []
    for r in rows:
        d = {}
        for k, v in r.items():
            try:
                d[k] = float(v)
            except ValueError:
                d[k] = v
        out.append(d)
    return out


def fit_fixed_nc(n, kap, err, nc, lo=14.6524, hi=14.685, min_ev=100):
    m = (n > lo) & (n < hi) & (err > 0) & np.isfinite(err)
    n, kap, err = n[m], kap[m], err[m]
    y = np.log(kap)
    w = 1.0 / (err / kap)
    x = np.log(np.maximum(n - nc, 1e-12))
    # weighted linear fit y = a + gamma*x
    W = w * w
    S = np.sum(W)
    Sx = np.sum(W * x); Sy = np.sum(W * y)
    Sxx = np.sum(W * x * x); Sxy = np.sum(W * x * y)
    det = S * Sxx - Sx * Sx
    gamma = (S * Sxy - Sx * Sy) / det
    a = (Sy - gamma * Sx) / S
    pred = a + gamma * x
    chi2 = float(np.sum(((y - pred) * w) ** 2))
    return gamma, math.exp(a), chi2, n.size


def profile(rows, nc_lo=14.65228, nc_hi=14.65235, step=2e-6):
    n = np.array([r["n"] for r in rows])
    kap = np.array([r["kappa"] for r in rows])
    err = np.array([r["kappa_err"] for r in rows])
    nc_grid = np.arange(nc_lo, nc_hi + step / 2, step)
    res = []
    for nc in nc_grid:
        g, C, chi2, N = fit_fixed_nc(n, kap, err, nc)
        res.append((nc, g, C, chi2, N))
    best = min(res, key=lambda x: x[3])
    # 1-sigma interval where chi2 <= chi2_min + 1
    ok = [r for r in res if r[3] <= best[3] + 1.0]
    return res, best, (min(r[0] for r in ok), max(r[0] for r in ok))


def main():
    wide = load("wide"); narrow = load("narrow")
    out = {"note": "profile over fixed n_q; kappa fitted as C*(n-n_q)^gamma in log space"}
    for name, rows in (("wide", wide), ("narrow", narrow)):
        res, best, ci = profile(rows)
        # gamma uncertainty at best n_q from chi2 profile over gamma is obtained
        # from the curvature: recompute chi2(gamma) around the best point.
        n = np.array([r["n"] for r in rows]); kap = np.array([r["kappa"] for r in rows])
        err = np.array([r["kappa_err"] for r in rows])
        g0, C0, chi0, N = fit_fixed_nc(n, kap, err, best[0])
        gs = np.linspace(g0 - 0.06, g0 + 0.06, 601)
        chis = []
        for g in gs:
            pred = C0 * np.maximum(n[(n > 14.6524) & (n < 14.685) & (err > 0)] - best[0], 1e-12) ** g
            kk = kap[(n > 14.6524) & (n < 14.685) & (err > 0)]
            ee = err[(n > 14.6524) & (n < 14.685) & (err > 0)]
            chis.append(float(np.sum(((np.log(kk) - np.log(pred)) / (ee / kk)) ** 2)))
        chis = np.array(chis)
        gok = gs[chis <= chis.min() + 1.0]
        out[name] = {
            "n_q_best": float(best[0]),
            "n_q_1sigma": [float(ci[0]), float(ci[1])],
            "gamma_best": float(best[1]),
            "gamma_1sigma": [float(gok.min()), float(gok.max())],
            "C_best": float(best[2]),
            "chi2": float(best[3]),
            "dof": int(best[4] - 2),
            "gamma_at_nq_1465235": float(fit_fixed_nc(n, kap, err, 14.65235)[0]),
        }
        # local log-log slopes between adjacent n points
        m = (n > 14.6524) & (n < 14.685) & (kap > 0) & (err > 0)
        ns = n[m]; ks = kap[m]
        slopes = []
        for i in range(len(ns) - 2):
            if ns[i + 2] - ns[i] < 1e-9:
                continue
            slopes.append([float(ns[i + 1]), float((np.log(ks[i + 2]) - np.log(ks[i])) / (np.log(ns[i + 2] - best[0]) - np.log(ns[i] - best[0])))])
        out[name]["local_slope_tail"] = slopes[-5:]

    # P(N) scaling at fixed N: fit log P vs log delta
    for key in ("P_20", "P_50", "P_100"):
        n = np.array([r["n"] for r in wide]); p = np.array([r[key] for r in wide])
        m = (n > 14.6524) & (n < 14.685) & (p > 1e-4) & (p < 0.99)
        d = n[m] - out["wide"]["n_q_best"]
        if d.size > 3:
            a = np.polyfit(np.log(d), np.log(p[m]), 1)
            out["wide"][key + "_slope"] = float(a[0])
            out["wide"][key + "_n_points"] = int(d.size)

    json.dump(out, open(os.path.join(BASE, "quench_prob_final.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2))

    # combined scaling figure
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    colors = {"wide": "#1f3b73", "narrow": "#c0392b"}
    for name, rows in (("wide", wide), ("narrow", narrow)):
        n = np.array([r["n"] for r in rows]); kap = np.array([r["kappa"] for r in rows])
        err = np.array([r["kappa_err"] for r in rows])
        d = n - out[name]["n_q_best"]
        m = (d > 0) & (d < 0.05) & (kap > 0)
        ax.errorbar(d[m], kap[m], yerr=err[m], fmt="o", ms=2.5, lw=0.7, capsize=1.5,
                    color=colors[name], label="%s ensemble" % name)
        dd = np.logspace(np.log10(d[m].min()), np.log10(d[m].max()), 200)
        ax.loglog(dd, out[name]["C_best"] * dd ** out[name]["gamma_best"], "-",
                  color=colors[name], lw=1.2,
                  label="%s: gamma=%.3f" % (name, out[name]["gamma_best"]))
    ax.set_xlabel("n - n_q")
    ax.set_ylabel("kappa(n)")
    ax.set_title("Per-granule quenching probability: square-root asymptotics")
    ax.grid(alpha=0.25, which="both")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(BASE, "quench_prob_scaling_combined.png"), dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
