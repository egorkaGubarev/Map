"""Численная проверка линейного анализа устойчивости отображения из plot_temper.py.

Запуск: python linear_stability_check.py
"""

import math
from decimal import Decimal, getcontext

TIG = 0.65
L = 0.7
K = 0.01
N_CONTROL = 14.66


def v(n, s):
    return math.exp(n * (s - 1) / (2 * s))


def f(n, x):
    vx = v(n, x)
    y = x + K * (1 - x) / vx ** 2
    return 1 + TIG * math.exp(-L) * (math.exp((1 - v(n, y)) * L) - 1)


def m_formula(n):
    return -n * L * TIG * math.exp(-L) * (1 - K) / 2


def n_crit():
    return 2 * math.exp(L) / (L * TIG * (1 - K))


def central_difference(n, h):
    return (f(n, 1 + h) - f(n, 1 - h)) / (2 * h)


def scan_fixed_points(n, lo, hi, steps=2_000_001):
    """Корни f(x) - x на [lo, hi] по смене знака с уточнением бисекцией."""
    roots = []
    prev_x = lo
    prev_g = f(n, lo) - lo
    for i in range(1, steps + 1):
        x = lo + (hi - lo) * i / steps
        g = f(n, x) - x
        if g == 0.0:
            roots.append(x)
        elif g * prev_g < 0:
            a, b = prev_x, x
            ga = prev_g
            for _ in range(200):
                mid = (a + b) / 2
                gm = f(n, mid) - mid
                if ga * gm <= 0:
                    b = mid
                else:
                    a, ga = mid, gm
            roots.append((a + b) / 2)
        prev_x, prev_g = x, g
    return roots


def near_quench_gap(n, digits=120):
    """f(quench_temp) - quench_temp в длинной арифметике."""
    getcontext().prec = digits
    tig = Decimal(str(TIG))
    l = Decimal(str(L))
    k = Decimal(str(K))
    nd = Decimal(str(n))
    q = 1 - tig * (-l).exp()

    def vd(s):
        return (nd * (s - 1) / (2 * s)).exp()

    vq = vd(q)
    y = q + k * (1 - q) / vq ** 2
    vy = vd(y)
    return q, tig * (-l).exp() * ((1 - vy) * l).exp()


def main():
    q = 1 - TIG * math.exp(-L)
    nc = n_crit()
    print(f"n_crit = {nc:.12f}")
    print(f"quench_temp = {q:.12f}")
    print(f"M(14.66) = {m_formula(N_CONTROL):.12f}")
    print()

    print("| n | M_formula | M_num | rel_error |")
    print("|---|---|---|---|")
    for n in (0.0, nc / 2, nc, N_CONTROL, 20.0):
        mf = m_formula(n)
        mn = central_difference(n, 1e-6)
        if abs(mf) > 1e-15:
            rel = abs(mn - mf) / abs(mf)
            print(f"| {n:.5f} | {mf:.9f} | {mn:.9f} | {rel:.3e} |")
        else:
            print(f"| {n:.5f} | {mf:.9f} | {mn:.9f} | abs {abs(mn - mf):.3e} |")
    print()

    print("Сходимость при n = 14.66")
    for h in (1e-4, 1e-5, 1e-6, 1e-7):
        mn = central_difference(N_CONTROL, h)
        mf = m_formula(N_CONTROL)
        print(
            f"h={h:.0e}: M_num={mn:.12f}, "
            f"abs={abs(mn - mf):.3e}, rel={abs(mn - mf) / abs(mf):.3e}"
        )
    print()

    print("Неподвижные точки на (quench_temp, 1)")
    for n in (nc, N_CONTROL):
        roots = scan_fixed_points(n, q, 1.0)
        print(f"n={n:.12f}: {[round(r, 12) for r in roots]}")
    print()

    print("Разрыв f(quench_temp) - quench_temp в длинной арифметике")
    for n in (nc, N_CONTROL):
        qd, gap = near_quench_gap(n)
        print(f"n={n:.12f}: quench={qd}, gap={gap}")


if __name__ == "__main__":
    main()
