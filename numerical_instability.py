#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Численное исследование отображения температур цепочки гранул.

Отображение и постоянные параметры взяты из plot_temper.py:
    v(n, s) = exp(n (s - 1) / (2 s))
    f(n, x) = 1 + tig exp(-l) [exp((1 - v(n, x + k (1-x)/v(n,x)^2)) l) - 1]
    quench_temp = 1 - tig exp(-l)

Режимы классифицируются по последним 500 итерациям после переходного
процесса (см. отчёт карточки c-e7f7d9b1, §2):
    гашение, если theta_i <= quench_temp + eps или theta_i не конечно;
    стационарный при p = 1;
    периодический при 2 <= p <= 64;
    непериодический, если период не найден.

Скрипт векторизован по n: одна и та же итерация выполняется сразу для всей
сетки параметра, поэтому полный прогон занимает секунды-минуты.
"""

import argparse
import csv
import json
import math
import os

import numpy as np

TIG = 0.65
ELL = 0.7
K = 0.01
QUENCH = 1.0 - TIG * math.exp(-ELL)
QUENCH_COEF = TIG * math.exp(-ELL)
EPS = 1e-10
PERIOD_TOL = 1e-8
DERIV_H = 1e-6
PERIOD_MAX = 64
HISTORY = 500
CONV_TOL = 1e-6
N_CRIT = 2.0 * math.exp(ELL) / (ELL * TIG * (1.0 - K))


def speed(n, s):
    return np.exp(n * (s - 1.0) / (2.0 * s))


def mapping(n, x):
    v = speed(n, x)
    y = x + K * (1.0 - x) / (v * v)
    return 1.0 + QUENCH_COEF * (np.exp((1.0 - speed(n, y)) * ELL) - 1.0)


def run_trajectories(n_arr, theta0, transient, iterations, history=HISTORY):
    """Прогон отображения для массива n при одном начальном условии."""
    n_arr = np.asarray(n_arr, dtype=float)
    if iterations - transient < history:
        raise ValueError("iterations - transient must be >= history")
    theta = np.full(n_arr.shape, float(theta0), dtype=float)
    active = np.ones(n_arr.shape, dtype=bool)
    first_quench = np.zeros(n_arr.shape, dtype=np.int64)
    hist = np.full((history,) + n_arr.shape, np.nan, dtype=float)
    start_hist = iterations - history + 1
    for it in range(1, iterations + 1):
        with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
            nxt = mapping(n_arr, theta)
        finite = np.isfinite(nxt)
        bad = active & ((~finite) | (nxt <= QUENCH + EPS))
        if np.any(bad):
            first_quench[bad] = it
            active[bad] = False
            theta[bad] = 1.0
        if np.any(active):
            theta[active] = nxt[active]
        if it >= start_hist:
            hist[it - start_hist] = theta
    return theta, active, first_quench, hist


def classify_full(n_arr, theta, active, hist):
    n_arr = np.asarray(n_arr, dtype=float)
    n_columns = hist.shape[1]
    period = np.full(n_columns, PERIOD_MAX + 1, dtype=int)
    for q in range(1, min(PERIOD_MAX, hist.shape[0] - 1) + 1):
        diff = np.max(np.abs(hist[q:] - hist[:-q]), axis=0)
        newly = (period == PERIOD_MAX + 1) & (diff < PERIOD_TOL)
        period[newly] = q
    amplitude = np.max(hist, axis=0) - np.min(hist, axis=0)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        upper = mapping(n_arr, hist + DERIV_H)
        lower = mapping(n_arr, hist - DERIV_H)
        derivative = (upper - lower) / (2.0 * DERIV_H)
        lyapunov = np.mean(np.log(np.abs(derivative)), axis=0)
    regime = np.empty(n_columns, dtype=object)
    for i in range(n_columns):
        if not active[i]:
            regime[i] = "гашение"
        elif period[i] == 1:
            regime[i] = "стационарный"
        elif period[i] <= PERIOD_MAX:
            regime[i] = "периодический"
        else:
            regime[i] = "непериодический"
    converged = active & (period == 1) & (np.abs(theta - 1.0) < CONV_TOL)
    return {
        "regime": regime,
        "period": period,
        "amplitude": amplitude,
        "lyapunov": lyapunov,
        "abs_dev": np.abs(theta - 1.0),
        "converged": converged,
    }


def fmt(value, kind):
    if kind == "period":
        if value is None or value > PERIOD_MAX:
            return "NA"
        return str(int(value))
    if value is None:
        return "NA"
    if isinstance(value, (float, np.floating)):
        if math.isnan(value):
            return "NA"
        if math.isinf(value):
            return "-inf" if value < 0 else "inf"
        return "%.10g" % value
    return str(value)


def write_rows(path, header, rows):
    with open(path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def build_grid(n_min, n_max, n_step):
    count = int(round((n_max - n_min) / n_step))
    return np.round(n_min + np.arange(count + 1) * n_step, 6)


def scan(n_arr, theta0, transient, iterations):
    theta, active, first_quench, hist = run_trajectories(
        n_arr, theta0, transient, iterations
    )
    data = classify_full(n_arr, theta, active, hist)
    data["theta_final"] = theta
    data["active"] = active
    data["first_quench"] = first_quench
    data["hist"] = hist
    return data


def rows_from_scan(n_arr, theta0, data, source):
    rows = []
    for i, n in enumerate(n_arr):
        quenched = not data["active"][i]
        rows.append(
            [
                "%.6f" % n,
                "%.10g" % theta0,
                source,
                data["regime"][i],
                fmt(None if quenched else data["period"][i], "period"),
                fmt(None if quenched else float(data["amplitude"][i]), "num"),
                int(data["first_quench"][i]) if quenched else "NA",
                fmt(None if quenched else float(data["lyapunov"][i]), "num"),
                fmt(float(data["abs_dev"][i]), "num"),
                "да" if data["converged"][i] else "нет",
            ]
        )
    return rows


def convergence_speed(n_arr, theta0=1.0 + 1e-6, steps=50):
    n_arr = np.asarray(n_arr, dtype=float)
    theta = np.full(n_arr.shape, float(theta0), dtype=float)
    ratios = []
    for _ in range(steps):
        with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
            nxt = mapping(n_arr, theta)
        denom = np.abs(theta - 1.0)
        ratio = np.full(n_arr.shape, np.nan)
        mask = denom >= 1e-15
        ratio[mask] = np.abs(nxt[mask] - 1.0) / denom[mask]
        ratios.append(ratio)
        theta = nxt
    return np.nanmean(np.vstack(ratios), axis=0)


def run_threshold(args):
    main_n = build_grid(args.n_min, args.n_max, args.n_step)
    thetas = [1.1, 1.0 + 1e-6, 1.0 - 1e-6]
    merged = {}
    scans = {}
    for theta0 in thetas:
        data = scan(main_n, theta0, args.transient, args.iterations)
        scans[theta0] = (main_n, data)
        for row in rows_from_scan(main_n, theta0, data, "main"):
            merged[(row[0], row[1])] = row

    control_n = build_grid(8.9, 9.0, 0.001)
    control_iter = max(args.iterations, 100000)
    control_transient = max(args.transient, 20000)
    for theta0 in thetas:
        data = scan(control_n, theta0, control_transient, control_iter)
        scans[("control", theta0)] = (control_n, data)
        for row in rows_from_scan(control_n, theta0, data, "control"):
            merged[(row[0], row[1])] = row

    header = [
        "n",
        "theta0",
        "source",
        "regime",
        "period",
        "amplitude",
        "quench_iteration",
        "lyapunov",
        "abs_thetaN_minus_1",
        "converged_to_1",
    ]
    rows = [merged[key] for key in sorted(merged, key=lambda k: (float(k[0]), float(k[1])))]
    write_rows(os.path.join(args.out_dir, "threshold_scan.csv"), header, rows)

    # n*: первое n, где траектория из 1+1e-6 перестаёт сходиться к 1.
    # Ряды берём из merged, чтобы контроль гарантированно заменял основной
    # прогон в 8,9-9,0.
    conv = {}
    regimes = {}
    quench = {}
    for row in rows:
        n = float(row[0])
        theta0 = float(row[1])
        conv[(n, theta0)] = row[9] == "да"
        regimes[(n, theta0)] = row[3]
        quench[(n, theta0)] = row[6]

    plus = 1.0 + 1e-6
    minus = 1.0 - 1e-6
    grid_sorted = sorted({float(row[0]) for row in rows})
    n_star = None
    for n in grid_sorted:
        if not conv[(n, plus)]:
            n_star = n
            break
    n_star_minus = None
    for n in grid_sorted:
        if not conv[(n, minus)]:
            n_star_minus = n
            break

    speed_n = [8.5, 8.8]
    speeds = convergence_speed(np.array(speed_n))
    speed_rows = []
    for n, s in zip(speed_n, speeds):
        m = abs(n * ELL * TIG * math.exp(-ELL) * (1.0 - K) / 2.0)
        rel = abs(s - m) / m if m else float("nan")
        speed_rows.append(
            ["%.4f" % n, "%.10g" % s, "%.10g" % m, "%.10g" % (100.0 * rel),
             "да" if rel < 0.10 else "нет"]
        )
    write_rows(
        os.path.join(args.out_dir, "threshold_speed.csv"),
        ["n", "s", "abs_M", "rel_diff_percent", "below_10_percent"],
        speed_rows,
    )

    summary = {
        "n_crit": N_CRIT,
        "n_star_plus": n_star,
        "n_star_minus": n_star_minus,
        "n_star_consistent": n_star == n_star_minus,
        "relative_deviation_percent": (
            100.0 * abs(n_star - N_CRIT) / N_CRIT if n_star else None
        ),
        "in_closed_interval_8_89_8_99": (
            bool(8.89 <= n_star <= 8.99) if n_star is not None else None
        ),
        "quench_temp": QUENCH,
        "speed_rows": speed_rows,
        "control_iterations": control_iter,
        "control_transient": control_transient,
    }
    with open(os.path.join(args.out_dir, "threshold_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def contiguous_intervals(n_values, step):
    if not n_values:
        return []
    n_values = sorted(float(x) for x in n_values)
    intervals = []
    start = prev = n_values[0]
    count = 1
    for value in n_values[1:]:
        if value - prev <= step * 1.5 + 1e-9:
            prev = value
            count += 1
        else:
            intervals.append((start, prev, count))
            start = prev = value
            count = 1
    intervals.append((start, prev, count))
    return intervals


def run_sweep(args):
    n_arr = build_grid(args.n_min, args.n_max, args.n_step)
    data = scan(n_arr, 1.1, args.transient, args.iterations)
    header = [
        "n",
        "regime",
        "period",
        "amplitude",
        "quench_iteration",
        "lyapunov",
        "abs_thetaN_minus_1",
        "converged_to_1",
    ]
    rows = []
    for i, n in enumerate(n_arr):
        quenched = not data["active"][i]
        rows.append(
            [
                "%.6f" % n,
                data["regime"][i],
                fmt(None if quenched else data["period"][i], "period"),
                fmt(None if quenched else float(data["amplitude"][i]), "num"),
                int(data["first_quench"][i]) if quenched else "NA",
                fmt(None if quenched else float(data["lyapunov"][i]), "num"),
                fmt(float(data["abs_dev"][i]), "num"),
                "да" if data["converged"][i] else "нет",
            ]
        )
    write_rows(os.path.join(args.out_dir, "regime_map.csv"), header, rows)

    # Бифуркационная диаграмма: последние 500 итераций каждого устойчивого
    # (не погасшего) значения n. Расхождение 100/500 в постановке решено в
    # пользу 500 как более плотной выборки, совпадающей с окном классификации.
    b_rows = []
    xs = []
    ys = []
    for i, n in enumerate(n_arr):
        if not data["active"][i]:
            continue
        for k in range(data["hist"].shape[0]):
            theta = float(data["hist"][k, i])
            b_rows.append(["%.6f" % n, k + 1, "%.10g" % theta])
            xs.append(n)
            ys.append(theta)
    write_rows(os.path.join(args.out_dir, "bifurcation.csv"),
               ["n", "iteration", "theta"], b_rows)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(11, 6))
    ax.scatter(xs, ys, s=0.35, c="#1f3b73", linewidths=0)
    ax.axhline(1.0, color="#999999", lw=0.7, ls="--")
    ax.axhline(QUENCH, color="#b00020", lw=0.8, ls=":")
    ax.set_xlabel("n")
    ax.set_ylabel(r"$\theta$ (last 500 iterations)")
    ax.set_title("Bifurcation diagram of the temperature map")
    ax.set_xlim(float(n_arr[0]), float(n_arr[-1]))
    fig.tight_layout()
    fig.savefig(os.path.join(args.out_dir, "bifurcation.png"), dpi=150)
    plt.close(fig)

    # Первое гашение из theta0 = 1.1.
    quench_idx = np.where(~data["active"])[0]
    if quench_idx.size:
        iq = int(quench_idx[0])
        n_q = float(n_arr[iq])
        l_q = int(data["first_quench"][iq])
    else:
        n_q = None
        l_q = None
    write_rows(
        os.path.join(args.out_dir, "quench_summary.csv"),
        ["n_q", "L_nq", "note"],
        [[
            "NA" if n_q is None else "%.6f" % n_q,
            "NA" if l_q is None else str(l_q),
            "гашение не найдено в диапазоне сетки" if n_q is None else "первое гашение на сетке",
        ]],
    )

    # Мультистабильность: n = 14,66 и n_q +- 0,05.
    targets = [14.66]
    if n_q is not None:
        targets.extend([round(n_q - 0.05, 6), round(n_q, 6), round(n_q + 0.05, 6)])
    targets = sorted(set(targets))
    theta_controls = [1.0 + 1e-6, 1.0 - 1e-6, 0.74, 0.8, 0.9]
    multi_rows = []
    for theta0 in theta_controls:
        d = scan(np.array(targets), theta0, args.transient, args.iterations)
        for i, n in enumerate(targets):
            quenched = not d["active"][i]
            multi_rows.append([
                "%.6f" % n,
                "%.10g" % theta0,
                d["regime"][i],
                fmt(None if quenched else d["period"][i], "period"),
                fmt(None if quenched else float(d["amplitude"][i]), "num"),
                int(d["first_quench"][i]) if quenched else "NA",
                fmt(None if quenched else float(d["lyapunov"][i]), "num"),
                fmt(float(d["abs_dev"][i]), "num"),
            ])
    multi_rows.sort(key=lambda r: (float(r[0]), float(r[1])))
    write_rows(
        os.path.join(args.out_dir, "multistability.csv"),
        ["n", "theta0", "regime", "period", "amplitude", "quench_iteration",
         "lyapunov", "abs_thetaN_minus_1"],
        multi_rows,
    )

    # Измеренные интервалы n для периодов 1, 2, 4, 8, 16 и прочих режимов.
    interval_rows = []
    groups = {1: [], 2: [], 4: [], 8: [], 16: []}
    other_periodic = []
    aperiodic = []
    stationary = []
    for i, n in enumerate(n_arr):
        if not data["active"][i]:
            continue
        if data["period"][i] == 1:
            stationary.append(n)
        elif data["period"][i] <= PERIOD_MAX:
            p = int(data["period"][i])
            if p in groups:
                groups[p].append(n)
            else:
                other_periodic.append(n)
        else:
            aperiodic.append(n)
    for p, values in groups.items():
        for lo, hi, count in contiguous_intervals(values, args.n_step):
            interval_rows.append(["period_%d" % p, "%.6f" % lo, "%.6f" % hi, count])
    for lo, hi, count in contiguous_intervals(other_periodic, args.n_step):
        interval_rows.append(["period_other", "%.6f" % lo, "%.6f" % hi, count])
    for lo, hi, count in contiguous_intervals(aperiodic, args.n_step):
        interval_rows.append(["aperiodic", "%.6f" % lo, "%.6f" % hi, count])
    write_rows(
        os.path.join(args.out_dir, "period_intervals.csv"),
        ["category", "n_start", "n_end", "n_points"],
        interval_rows,
    )

    from collections import Counter

    active_ns = [float(n_arr[i]) for i in range(n_arr.size) if data["active"][i]]
    quench_ns = [float(n_arr[i]) for i in range(n_arr.size) if not data["active"][i]]
    summary = {
        "n_q": n_q,
        "L_nq": l_q,
        "n_q_found_in_range": n_q is not None,
        "regime_at_14_66": None,
        "regime_at_9_2": None,
        "n_points": int(n_arr.size),
        "bifurcation_points_per_n": int(data["hist"].shape[0]),
        "period_intervals": interval_rows,
        "multistability_targets": targets,
        "regime_counts": dict(Counter(data["regime"].tolist())),
        "quench_count": len(quench_ns),
        "n_last_nonquench": max(active_ns) if active_ns else None,
    }
    for i, n in enumerate(n_arr):
        if abs(n - 14.66) < 1e-9:
            summary["regime_at_14_66"] = data["regime"][i]
        if abs(n - 9.2) < 1e-9:
            summary["regime_at_9_2"] = data["regime"][i]
    with open(os.path.join(args.out_dir, "sweep_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def run_control(args):
    with open(args.n_list, encoding="utf-8") as fh:
        values = [float(line.strip()) for line in fh if line.strip()]
    n_arr = np.array(values, dtype=float)
    data = scan(n_arr, args.theta0, args.transient, args.iterations)
    header = [
        "n",
        "theta0",
        "regime",
        "period",
        "amplitude",
        "quench_iteration",
        "lyapunov",
        "abs_thetaN_minus_1",
        "converged_to_1",
    ]
    rows = []
    for i, n in enumerate(n_arr):
        quenched = not data["active"][i]
        rows.append([
            "%.6f" % n,
            "%.10g" % args.theta0,
            data["regime"][i],
            fmt(None if quenched else data["period"][i], "period"),
            fmt(None if quenched else float(data["amplitude"][i]), "num"),
            int(data["first_quench"][i]) if quenched else "NA",
            fmt(None if quenched else float(data["lyapunov"][i]), "num"),
            fmt(float(data["abs_dev"][i]), "num"),
            "да" if data["converged"][i] else "нет",
        ])
    write_rows(os.path.join(args.out_dir, "control_scan.csv"), header, rows)
    print("control scan written:", os.path.join(args.out_dir, "control_scan.csv"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["threshold", "sweep", "control", "all"], default="all")
    parser.add_argument("--n-min", type=float, default=8.0)
    parser.add_argument("--n-max", type=float, default=16.0)
    parser.add_argument("--n-step", type=float, default=0.001)
    parser.add_argument("--transient", type=int, default=5000)
    parser.add_argument("--iterations", type=int, default=20000)
    parser.add_argument("--n-list", default=None)
    parser.add_argument("--theta0", type=float, default=1.1)
    parser.add_argument("--out-dir", default=os.path.dirname(os.path.abspath(__file__)))
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    if args.mode in ("threshold", "all"):
        if args.mode == "threshold":
            args.n_min, args.n_max, args.n_step = 8.0, 9.5, 0.001
        run_threshold(args)
    if args.mode in ("sweep", "all"):
        if args.mode == "sweep":
            args.n_min, args.n_max, args.n_step = 9.0, 16.0, 0.01
        run_sweep(args)
    if args.mode == "control":
        if not args.n_list:
            parser.error("--mode control requires --n-list")
        run_control(args)


if __name__ == "__main__":
    main()
