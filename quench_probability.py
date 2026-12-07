#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Probability of quenching per granule near the crisis n_q.

The deterministic map from plot_temper.py / numerical_instability.py is run
for an ensemble of initial temperatures theta0.  For every n we record the
granule L at which the wave first drops below quench_temp.  The asymptotic
per-granule quenching probability is estimated from the exponential tail of
the survival function S(k) = P(L > k):

    kappa(n) = (# events with L > k0) / sum(min(L, cap) - k0)

and the leading asymptotic kappa(n) ~ C (n - n_q)^gamma is fitted and
compared with activated (exponential / stretched-exponential) alternatives.
"""

import argparse
import csv
import json
import math
import os
import sys
import time

import numpy as np

TIG = 0.65
ELL = 0.7
K = 0.01
QUENCH = 1.0 - TIG * math.exp(-ELL)
QUENCH_COEF = TIG * math.exp(-ELL)
EPS = 1e-10


def mapping(n, x):
    v = np.exp(n * (x - 1.0) / (2.0 * x))
    y = x + K * (1.0 - x) / (v * v)
    return 1.0 + QUENCH_COEF * (np.exp((1.0 - np.exp(n * (y - 1.0) / (2.0 * y))) * ELL) - 1.0)


def lifetimes(ns, thetas, cap):
    """Return L[n, sample]; L=0 means survived the cap (censored).

    Active trajectories are compacted every iteration.  This matters close to
    the crisis, where a small stable window can keep a few trajectories alive
    for the whole cap while the vast majority has already quenched.
    """
    ns = np.asarray(ns, dtype=float)
    thetas = np.asarray(thetas, dtype=float)
    n_act = np.repeat(ns, thetas.size)
    th_act = np.tile(thetas, ns.size)
    L = np.zeros(n_act.size, dtype=np.int64)
    idx = np.arange(n_act.size)
    for it in range(1, cap + 1):
        if idx.size == 0:
            break
        with np.errstate(all="ignore"):
            nxt = mapping(n_act, th_act)
        bad = (~np.isfinite(nxt)) | (nxt <= QUENCH + EPS)
        if bad.any():
            L[idx[bad]] = it
        keep = ~bad
        n_act = n_act[keep]
        th_act = nxt[keep]
        idx = idx[keep]
    return L.reshape(ns.size, thetas.size)


def hazard_tail(L, k0):
    """Exponential-tail hazard with right censoring at the simulation cap."""
    L = np.asarray(L)
    beyond = L > k0
    residual = np.where(L > k0, L - k0, 0).astype(float)
    # censored trajectories have L=0 -> residual would be negative; treat cap
    # separately: L=0 is stored as 0 and its full cap is the exposure.
    censored = L == 0
    events = int(np.sum(beyond & ~censored))
    exposure = float(np.sum(residual[beyond & ~censored]))
    # censored exposure is not stored explicitly here; the caller passes cap
    return events, exposure


def survival_curve(L, kmax):
    L = np.asarray(L)
    ks = np.arange(1, kmax + 1)
    # L=0 is censored, counts as survival through kmax
    return ks, np.array([(L > k).mean() for k in ks])


def build_grid():
    parts = [
        np.arange(14.6524, 14.6536, 0.0001),
        np.arange(14.6525, 14.6601, 0.0005),
        np.arange(14.660, 14.6801, 0.001),
        np.arange(14.682, 14.7201, 0.002),
        np.arange(14.725, 14.8001, 0.005),
    ]
    return np.unique(np.round(np.concatenate(parts), 6))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ensemble", choices=["wide", "narrow"], default="wide")
    ap.add_argument("--samples", type=int, default=20000)
    ap.add_argument("--cap", type=int, default=30000)
    ap.add_argument("--k0", type=int, default=20)
    ap.add_argument("--seed", type=int, default=20261204)
    ap.add_argument("--out-dir", default=os.path.dirname(os.path.abspath(__file__)))
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    if args.ensemble == "wide":
        thetas = rng.uniform(0.90, 1.10, args.samples)
        lo, hi = 0.90, 1.10
    else:
        thetas = rng.uniform(0.99, 1.01, args.samples)
        lo, hi = 0.99, 1.01

    ns = build_grid()
    print("ensemble", args.ensemble, "theta0 in [%.2f, %.2f]" % (lo, hi),
          "samples", args.samples, "n points", ns.size, flush=True)

    t0 = time.time()
    L = lifetimes(ns, thetas, args.cap)
    print("simulation time %.1f s" % (time.time() - t0), flush=True)

    rows = []
    curves = []
    selected = [14.6524, 14.6525, 14.6526, 14.6530, 14.6540, 14.6560,
                14.6600, 14.6700, 14.6800, 14.7000, 14.7500, 14.8000]
    for i, n in enumerate(ns):
        li = L[i]
        cens = int(np.sum(li == 0))
        ev = int(np.sum((li > args.k0) & (li > 0)))
        expo = float(np.sum(li[li > args.k0] - args.k0))
        # add censored exposure: (cap-k0) for survived trajectories
        expo += float(cens * max(args.cap - args.k0, 0))
        kappa = ev / expo if expo > 0 else float("nan")
        kerr = kappa / math.sqrt(ev) if ev > 0 else float("nan")
        esc = li[li > 0]
        rows.append({
            "n": n,
            "delta_vs_1466": 14.66 - n,
            "samples": int(li.size),
            "escaped": int(esc.size),
            "censored": cens,
            "mean_L": float(esc.mean()) if esc.size else float("nan"),
            "median_L": float(np.median(esc)) if esc.size else float("nan"),
            "events_after_k0": ev,
            "exposure": expo,
            "kappa": kappa,
            "kappa_err": kerr,
            "P_10": float((li > 0).mean() - (li > 10).mean()),
            "P_20": float(1.0 - (li > 20).mean()),
            "P_50": float(1.0 - (li > 50).mean()),
            "P_100": float(1.0 - (li > 100).mean()),
        })
        if any(abs(n - s) < 1e-9 for s in selected):
            ks, S = survival_curve(li, min(args.cap, 2000))
            for k, s in zip(ks, S):
                if s <= 0:
                    break
                curves.append([n, int(k), float(s)])

    os.makedirs(args.out_dir, exist_ok=True)
    suffix = args.ensemble
    summary_path = os.path.join(args.out_dir, f"quench_prob_summary_{suffix}.csv")
    with open(summary_path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)

    with open(os.path.join(args.out_dir, f"quench_prob_survival_{suffix}.csv"),
              "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["n", "k", "S"])
        w.writerows(curves)

    # ---- fits -----------------------------------------------------------
    n_arr = np.array([r["n"] for r in rows])
    kap = np.array([r["kappa"] for r in rows])
    kerr = np.array([r["kappa_err"] for r in rows])
    ev = np.array([r["events_after_k0"] for r in rows])
    fin = np.isfinite(kap) & (kap > 0) & np.isfinite(kerr) & (kerr > 0)
    n_arr, kap, kerr, ev = n_arr[fin], kap[fin], kerr[fin], ev[fin]
    delta = n_arr - 14.6524  # provisional offset, replaced by fit for power law

    from scipy.optimize import least_squares

    def fit_power(nc0, gamma0, c0, free_nc=True):
        def resid(p):
            C, gamma, nc = p
            pred = C * np.maximum(n_arr - nc, 1e-9) ** gamma
            return (np.log(kap) - np.log(pred)) / (kerr / kap)
        if free_nc:
            p0 = [c0, gamma0, nc0]
            bounds = ([1e-3, 0.05, 14.6520], [50.0, 3.0, 14.6526])
        else:
            p0 = [c0, gamma0]
            bounds = ([1e-3, 0.05], [50.0, 3.0])
        def fun(p):
            if free_nc:
                return resid(p)
            return resid([p[0], p[1], nc0])
        r = least_squares(fun, p0, bounds=bounds, max_nfev=20000)
        if free_nc:
            C, gamma, nc = r.x
        else:
            C, gamma = r.x
            nc = nc0
        pred = C * np.maximum(n_arr - nc, 1e-9) ** gamma
        chi2 = float(np.sum(((np.log(kap) - np.log(pred)) / (kerr / kap)) ** 2))
        d = n_arr - nc
        return {"model": "power", "C": float(C), "gamma": float(gamma),
                "n_q": float(nc), "free_nc": free_nc, "chi2": chi2,
                "dof": int(n_arr.size - (3 if free_nc else 2)),
                "delta_range": [float(d.min()), float(d.max())]}

    def fit_exp(kind, A0, B0, nc0):
        def model(p):
            A, B = p
            d = np.maximum(n_arr - nc0, 1e-9)
            if kind == "exp":
                return A * np.exp(-B / d)
            return A * np.exp(-B / np.sqrt(d))
        def resid(p):
            return (np.log(kap) - np.log(model(p))) / (kerr / kap)
        r = least_squares(resid, [A0, B0], bounds=([1e-6, 1e-6], [1e3, 1e3]),
                          max_nfev=20000)
        pred = model(r.x)
        chi2 = float(np.sum(((np.log(kap) - np.log(pred)) / (kerr / kap)) ** 2))
        return {"model": kind, "A": float(r.x[0]), "B": float(r.x[1]),
                "n_q": float(nc0), "chi2": chi2,
                "dof": int(n_arr.size - 2), "delta_range": [float((n_arr-nc0).min()), float((n_arr-nc0).max())]}

    # use near-threshold window where the asymptotic is meaningful
    sel = (n_arr > 14.6524) & (n_arr < 14.685) & (ev >= 100)
    n_s, kap_s, kerr_s, ev_s = n_arr[sel], kap[sel], kerr[sel], ev[sel]
    n_arr, kap, kerr, ev = n_s, kap_s, kerr_s, ev_s

    fits = []
    power = fit_power(14.65235, 0.5, 0.2, free_nc=True)
    fits.append(power)
    power_fixed = fit_power(14.65235, 0.5, 0.2, free_nc=False)
    fits.append(power_fixed)
    for kind, A0, B0 in (("exp", 1.0, 0.01), ("stretched", 1.0, 0.01)):
        fits.append(fit_exp(kind, A0, B0, 14.65235))

    for f in fits:
        kpar = 3 if f.get("free_nc", False) else 2
        f["aic"] = f["chi2"] + 2 * kpar
        f["aicc"] = f["aic"] + 2 * kpar * (kpar + 1) / max(f["dof"] - 1, 1)

    out = {
        "ensemble": args.ensemble,
        "theta0_range": [lo, hi],
        "samples": args.samples,
        "cap": args.cap,
        "k0": args.k0,
        "n_points_used_in_fit": int(n_arr.size),
        "n_used_range": [float(n_arr.min()), float(n_arr.max())],
        "fit_note": "kappa is the exponential-tail hazard after k0 granules; fits use n in (14.6524, 14.685) with >=100 tail events",
        "fits": fits,
        "best_by_aicc": min(fits, key=lambda f: f["aicc"])["model"],
    }
    with open(os.path.join(args.out_dir, f"quench_prob_fits_{suffix}.json"),
              "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2))

    # ---- plots ----------------------------------------------------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # 1) survival curves
    fig, ax = plt.subplots(figsize=(8, 5))
    for target in [14.6524, 14.6530, 14.6540, 14.6560, 14.6600, 14.6700, 14.6800, 14.7000]:
        best = min(curves, key=lambda r: abs(r[0] - target)) if curves else None
        if best is None:
            continue
        pts = [(k, s) for n, k, s in curves if abs(n - best[0]) < 1e-9]
        if not pts:
            continue
        ks = np.array([p[0] for p in pts])
        ss = np.array([p[1] for p in pts])
        mask = ss > 1e-4
        ax.semilogy(ks[mask], ss[mask], lw=1.0, label="n=%.4f" % best[0])
    ax.set_xlabel("k, granule")
    ax.set_ylabel("S(k) = P(L > k)")
    ax.set_title("Survival of the burning wave (wide theta0 ensemble)")
    ax.legend(fontsize=7, ncol=2)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out_dir, f"quench_prob_survival_{suffix}.png"), dpi=160)
    plt.close(fig)

    # 2) log-log hazard vs distance from the fitted n_q
    d = n_arr - power["n_q"]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.errorbar(d, kap, yerr=kerr, fmt="o", ms=3.5, lw=0.8, capsize=2,
                label="kappa(n), numerical")
    dd = np.logspace(np.log10(d.min()), np.log10(d.max()), 200)
    ax.loglog(dd, power["C"] * dd ** power["gamma"], "-",
              label="power: gamma=%.3f, n_q=%.5f" % (power["gamma"], power["n_q"]))
    ax.set_xlabel("n - n_q")
    ax.set_ylabel("kappa(n)")
    ax.set_title("Per-granule quenching probability near n_q")
    ax.grid(alpha=0.25, which="both")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out_dir, f"quench_prob_scaling_{suffix}.png"), dpi=160)
    plt.close(fig)

    # 3) finite-N probability vs distance
    fig, ax = plt.subplots(figsize=(7, 5))
    for key, lab in (("P_20", "N=20"), ("P_50", "N=50"), ("P_100", "N=100")):
        y = np.array([r[key] for r in rows])
        nn = np.array([r["n"] for r in rows])
        m = (nn > 14.6524) & (nn < 14.700)
        ax.plot(nn[m] - 14.6524, y[m], "o-", ms=2.0, lw=0.8, label=lab)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("n - n_q")
    ax.set_ylabel("P(quench within N granules)")
    ax.set_title("Finite-length quenching probability (wide ensemble)")
    ax.grid(alpha=0.25, which="both")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out_dir, f"quench_prob_finiteN_{suffix}.png"), dpi=160)
    plt.close(fig)

    print("written to", args.out_dir)


if __name__ == "__main__":
    main()
