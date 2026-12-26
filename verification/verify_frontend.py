"""Front-end verification (stage 2a): the metric-callable
front end (tensorproof.frontend) on two standard
spacetimes with known answers, through BOTH derivative
paths.

* Schwarzschild (M = 1, spherical coordinates) at
  (t, r, theta, phi) = (0, 5, pi/3, 1): vacuum, so
  G = T = 0 and every margin is 0 -- the same anchor
  behaviour the tcov route shows on its Schwarzschild
  profiles (VERIFICATION.md section 1).
* FLRW (Cartesian) at t = 0.8, dust (a = t^(2/3)) and
  radiation (a = t^(1/2)): margins against the analytic
  values of the V-b1 banked form (VERIFICATION.md
  section 3).

Checks per spacetime:
  supplied path -- G against einstein_mp fed the same
    derivative tensors directly (the core's own numbers),
    and margins against the analytic values;
  differenced path -- the reported Richardson error
    estimates against the ACTUAL max deviation of the
    differenced derivative tensors from the supplied
    ones (the estimate must bracket the deviation), and
    the audit-level deviations (max |dG|, margin
    deviations) between the two paths.

System python3 is fine (no phase-tree imports).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
from mpmath import mp  # noqa: E402

from tensorproof import einstein, frontend  # noqa: E402

mp.dps = 50
Z = mp.mpf(0)


def nested(A, depth):
    if depth == 3:
        return [[[mp.mpf(A[e][i][j]) for j in range(4)]
                 for i in range(4)] for e in range(4)]
    return [[[[mp.mpf(A[e][f][i][j]) for j in range(4)]
              for i in range(4)] for f in range(4)]
            for e in range(4)]


def maxabs_nested(A, B, depth):
    if depth == 3:
        return max(abs(A[e][i][j] - B[e][i][j])
                   for e in range(4) for i in range(4)
                   for j in range(4))
    return max(abs(A[e][f][i][j] - B[e][f][i][j])
               for e in range(4) for f in range(4)
               for i in range(4) for j in range(4))


def maxabs_G(G):
    return max(abs(G[i][j]) for i in range(4)
               for j in range(4))


# ---------------- Schwarzschild ----------------

M = mp.mpf(1)


def g_sch(x):
    t, r, th, ph = x
    f = 1 - 2 * M / r
    return [[-f, Z, Z, Z],
            [Z, 1 / f, Z, Z],
            [Z, Z, r ** 2, Z],
            [Z, Z, Z, r ** 2 * mp.sin(th) ** 2]]


def dg_sch(x):
    t, r, th, ph = x
    f = 1 - 2 * M / r
    dg = [[[Z] * 4 for _ in range(4)] for _ in range(4)]
    dg[1][0][0] = -2 * M / r ** 2
    dg[1][1][1] = -(2 * M / r ** 2) / f ** 2
    dg[1][2][2] = 2 * r
    dg[1][3][3] = 2 * r * mp.sin(th) ** 2
    dg[2][3][3] = 2 * r ** 2 * mp.sin(th) * mp.cos(th)
    return dg


def ddg_sch(x):
    t, r, th, ph = x
    f = 1 - 2 * M / r
    d2 = [[[[Z] * 4 for _ in range(4)] for _ in range(4)]
          for _ in range(4)]
    d2[1][1][0][0] = 4 * M / r ** 3
    d2[1][1][1][1] = (4 * M / r ** 3) / f ** 2 \
        + 2 * (2 * M / r ** 2) ** 2 / f ** 3
    d2[1][1][2][2] = mp.mpf(2)
    d2[1][1][3][3] = 2 * mp.sin(th) ** 2
    d2[2][2][3][3] = 2 * r ** 2 * (mp.cos(th) ** 2
                                   - mp.sin(th) ** 2)
    v = 4 * r * mp.sin(th) * mp.cos(th)
    d2[1][2][3][3] = v
    d2[2][1][3][3] = v
    return d2


# ---------------- FLRW ----------------

def flrw_family(kind):
    if kind == 'dust':
        pw = mp.mpf(2) / 3
    else:
        pw = mp.mpf(1) / 2

    def a_of(t):
        t = mp.mpf(t)
        return (t ** pw, pw * t ** (pw - 1),
                pw * (pw - 1) * t ** (pw - 2))
    return a_of


def flrw_callables(kind):
    a_of = flrw_family(kind)

    def g(x):
        a, _, _ = a_of(x[0])
        return [[-1, Z, Z, Z],
                [Z, a * a, Z, Z],
                [Z, Z, a * a, Z],
                [Z, Z, Z, a * a]]

    def dg(x):
        a, ad, _ = a_of(x[0])
        out = [[[Z] * 4 for _ in range(4)]
               for _ in range(4)]
        for i in range(1, 4):
            out[0][i][i] = 2 * a * ad
        return out

    def ddg(x):
        a, ad, add = a_of(x[0])
        out = [[[[Z] * 4 for _ in range(4)]
                for _ in range(4)] for _ in range(4)]
        for i in range(1, 4):
            out[0][0][i][i] = 2 * (ad * ad + a * add)
        return out
    return g, dg, ddg


def flrw_expected(kind, t):
    if kind == 'dust':
        rho = 1 / (6 * np.pi * t * t)
        return rho, {'nec': rho, 'wec': rho, 'sec': rho,
                     'dec': rho}
    rho = 3 / (32 * np.pi * t * t)
    return rho, {'nec': 4 * rho / 3, 'wec': rho,
                 'sec': 4 * rho / 3, 'dec': 2 * rho / 3}


def run_case(name, g, dg, ddg, x, expected_margins):
    print(f'--- {name}')
    rs = frontend.audit_metric(g, x, dg=dg, ddg=ddg)
    # core reference: einstein_mp on the same tensors
    gm = frontend._mp_matrix(g(list(x)))
    dg_t = nested(dg(list(x)), 3)
    d2_t = nested(ddg(list(x)), 4)
    G_core = einstein.einstein_mp(
        gm,
        [frontend._mp_matrix(dg_t[e]) for e in range(4)],
        [[frontend._mp_matrix(d2_t[e][f]) for f in range(4)]
         for e in range(4)])
    dev_core = max(abs(rs['G'][i][j] - G_core[i][j])
                   for i in range(4) for j in range(4))
    print(f'supplied: max|G| {mp.nstr(maxabs_G(rs["G"]), 3)}'
          f', dev vs core {mp.nstr(dev_core, 3)}'
          f', frame_err {mp.nstr(rs["frame_error"], 2)}'
          f', typeI {rs["typeI"]}')
    if expected_margins is not None:
        worst = 0.0
        for k, v in expected_margins.items():
            got = rs['margins'][k]
            rel = abs(got - v) / max(abs(v), 1e-300)
            worst = max(worst, rel)
        print(f'supplied: margins vs analytic, worst rel '
              f'err {worst:.3e}')
    else:
        print(f'supplied: margins '
              f'{ {k: float(f"{v:.3e}") for k, v in rs["margins"].items()} }')
    rd = frontend.audit_metric(g, x)
    dg_d, d2_d, errs = frontend.metric_derivatives(g, x)
    dev_dg = maxabs_nested(dg_d, dg_t, 3)
    dev_d2 = maxabs_nested(d2_d, d2_t, 4)
    print(f'differenced: max|G| '
          f'{mp.nstr(maxabs_G(rd["G"]), 3)}'
          f', frame_err {mp.nstr(rd["frame_error"], 2)}')
    print(f'differenced: est dg {mp.nstr(errs["dg"], 3)}'
          f' vs actual dev {mp.nstr(dev_dg, 3)}'
          f' -- bracketed: {dev_dg <= errs["dg"]}')
    print(f'differenced: est d2 {mp.nstr(errs["d2"], 3)}'
          f' vs actual dev {mp.nstr(dev_d2, 3)}'
          f' -- bracketed: {dev_d2 <= errs["d2"]}')
    dev_G = max(abs(rd['G'][i][j] - rs['G'][i][j])
                for i in range(4) for j in range(4))
    print(f'paths: max|dG| {mp.nstr(dev_G, 3)}'
          f' (max est {mp.nstr(max(errs["dg"], errs["d2"]), 3)})')
    if rs['margins'] is not None and rd['margins']:
        dm = max(abs(rd['margins'][k] - rs['margins'][k])
                 for k in rs['margins'])
        print(f'paths: max margin deviation {dm:.3e}')
    print(f'differenced: diff_error {rd["diff_error"]}'
          f', warning {rd["diff_warning"]}')
    return rs, rd


x_sch = [mp.mpf(0), mp.mpf(5), mp.pi / 3, mp.mpf(1)]
run_case('Schwarzschild M=1 at (0, 5, pi/3, 1)',
         g_sch, dg_sch, ddg_sch, x_sch, None)

for kind in ('dust', 'radiation'):
    g, dg, ddg = flrw_callables(kind)
    _, exp = flrw_expected(kind, 0.8)
    run_case(f'FLRW {kind} at t=0.8 (Cartesian)',
             g, dg, ddg,
             [mp.mpf('0.8'), mp.mpf('0.3'), mp.mpf('-0.2'),
              mp.mpf('0.5')], exp)
