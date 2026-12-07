#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Иллюстративные графики к отчёту c-e7f7d9b1.

Читает CSV, полученные numerical_instability.py, и строит:
    trajectory_regimes.png  — траектории theta_i для четырёх режимов;
    quench_L.png            — длина до гашения L(n) и L(theta_0) при n = 14,66;
    threshold_onset.png     — размах A(n) у порога устойчивости.
"""

import csv
import io
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
TIG, ELL, K = 0.65, 0.7, 0.01
QUENCH = 1.0 - TIG * math.exp(-ELL)
COEF = TIG * math.exp(-ELL)


def speed(n, s):
    return np.exp(n * (s - 1.0) / (2.0 * s))


def mapping(n, x):
    v = speed(n, x)
    y = x + K * (1.0 - x) / (v * v)
    return 1.0 + COEF * (np.exp((1.0 - speed(n, y)) * ELL) - 1.0)


def trajectory(n, theta0, steps=90):
    values = [theta0]
    x = theta0
    quench_at = None
    for i in range(1, steps + 1):
        x = float(mapping(n, x))
        if not math.isfinite(x) or x <= QUENCH + 1e-10:
            quench_at = i
            values.append(x)
            break
        values.append(x)
    return np.array(values), quench_at


def load_csv(name):
    path = os.path.join(BASE, name)
    with io.open(path, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def plot_trajectories():
    cases = [
        (9.2, "n = 9.2: period 2"),
        (12.0, "n = 12.0: period 2"),
        (13.4, "n = 13.4: aperiodic"),
        (14.66, "n = 14.66: quench"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.5))
    for ax, (n, title) in zip(axes.ravel(), cases):
        values, quench_at = trajectory(n, 1.1)
        idx = np.arange(values.size)
        ax.plot(idx, values, "-o", ms=2.5, lw=0.9, color="#1f3b73")
        ax.axhline(QUENCH, color="#b00020", ls=":", lw=0.9, label="quench_temp")
        ax.axhline(1.0, color="#888888", ls="--", lw=0.6)
        if quench_at is not None:
            ax.axvline(quench_at, color="#b00020", ls="-.", lw=0.8)
            ax.annotate(
                "L = %d" % quench_at,
                xy=(quench_at, QUENCH),
                xytext=(quench_at + 4, QUENCH + 0.12),
                color="#b00020",
                fontsize=9,
            )
        ax.set_title(title)
        ax.set_xlabel("i")
        ax.set_ylabel(r"$\theta_i$")
        ax.set_ylim(min(QUENCH, values.min()) - 0.03, max(1.3, values.max()) + 0.03)
    fig.tight_layout()
    fig.savefig(os.path.join(BASE, "trajectory_regimes.png"), dpi=150)
    plt.close(fig)


def plot_quench_lengths():
    regime = load_csv("regime_map.csv")
    multi = load_csv("multistability.csv")
    ns = []
    ls = []
    for row in regime:
        if row["quench_iteration"] not in ("NA", ""):
            ns.append(float(row["n"]))
            ls.append(int(row["quench_iteration"]))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]
    ax.plot(ns, ls, "o-", ms=3, lw=0.8, color="#1f3b73")
    ax.axvline(14.66, color="#b00020", ls="--", lw=0.8)
    ax.set_xlabel("n")
    ax.set_ylabel("L (granules before quench)")
    ax.set_title("Survival length after the crisis")
    ax.grid(alpha=0.25)

    ax = axes[1]
    points = []
    for row in multi:
        if abs(float(row["n"]) - 14.66) < 1e-9 and row["quench_iteration"] not in ("NA", ""):
            points.append((float(row["theta0"]), int(row["quench_iteration"])))
    for row in regime:
        if abs(float(row["n"]) - 14.66) < 1e-9 and row["quench_iteration"] not in ("NA", ""):
            points.append((1.1, int(row["quench_iteration"])))
    points.sort()
    xs = ["%.4g" % p[0] for p in points]
    ys = [p[1] for p in points]
    ax.bar(range(len(ys)), ys, color="#4c72b0")
    ax.set_xticks(range(len(ys)))
    ax.set_xticklabels(xs, rotation=30)
    ax.set_xlabel(r"$\theta_0$")
    ax.set_ylabel("L at n = 14.66")
    ax.set_title(r"Quench length versus $\theta_0$")
    for i, y in enumerate(ys):
        ax.text(i, y + 1, str(y), ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(BASE, "quench_L.png"), dpi=150)
    plt.close(fig)


def plot_threshold_onset():
    rows = load_csv("threshold_scan.csv")
    selected = [
        (float(r["n"]), float(r["amplitude"]))
        for r in rows
        if r["theta0"] == "1.1" and 8.9 <= float(r["n"]) <= 9.1
    ]
    selected.sort()
    xs = [p[0] for p in selected]
    ys = [max(p[1], 1e-16) for p in selected]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.semilogy(xs, ys, "-", lw=0.9, color="#1f3b73")
    ax.axvline(8.941071, color="#b00020", ls="--", lw=0.8, label="n_crit = 8.941")
    ax.set_xlabel("n")
    ax.set_ylabel("amplitude A(n)")
    ax.set_title("Onset of the period-2 oscillation near threshold")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(BASE, "threshold_onset.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    plot_trajectories()
    plot_quench_lengths()
    plot_threshold_onset()
    print("figures written to", BASE)
