"""Example: audit points through the metric-callable
front end (stress_audit.frontend) -- hand over a metric
as a callable, get the audit at a point.

1. Schwarzschild (M = 1) at (t, r, theta, phi) =
   (0, 5, pi/3, 1), through BOTH derivative paths.  With
   analytic derivatives supplied, no differencing
   happens anywhere and the vacuum read is exact to
   working precision.  With derivatives differenced
   from the metric alone, the read carries the
   differencing error estimate with it -- printed, not
   hidden.
2. FLRW dust (a = t^(2/3)) at t = 0.8, differenced:
   the margins against the analytic rho = 1/(6 pi t^2).

Run: python3 examples/example_frontend.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(
    os.path.abspath(__file__)), '..'))

from mpmath import mp  # noqa: E402

from stress_audit import frontend  # noqa: E402

mp.dps = 50
M = mp.mpf(1)
Z = mp.mpf(0)


def g_schwarzschild(x):
    t, r, th, ph = x
    f = 1 - 2 * M / r
    return [[-f, Z, Z, Z],
            [Z, 1 / f, Z, Z],
            [Z, Z, r ** 2, Z],
            [Z, Z, Z, r ** 2 * mp.sin(th) ** 2]]


def dg_schwarzschild(x):
    t, r, th, ph = x
    f = 1 - 2 * M / r
    dg = [[[Z] * 4 for _ in range(4)] for _ in range(4)]
    dg[1][0][0] = -2 * M / r ** 2
    dg[1][1][1] = -(2 * M / r ** 2) / f ** 2
    dg[1][2][2] = 2 * r
    dg[1][3][3] = 2 * r * mp.sin(th) ** 2
    dg[2][3][3] = 2 * r ** 2 * mp.sin(th) * mp.cos(th)
    return dg


def ddg_schwarzschild(x):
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


def maxabs(G):
    return max(abs(G[i][j]) for i in range(4)
               for j in range(4))


x = [mp.mpf(0), mp.mpf(5), mp.pi / 3, mp.mpf(1)]

rs = frontend.audit_metric(g_schwarzschild, x,
                           dg=dg_schwarzschild,
                           ddg=ddg_schwarzschild)
print('Schwarzschild, supplied derivatives:')
print('  max|G| =', mp.nstr(maxabs(rs['G']), 3),
      ' (vacuum: zero to working precision)')
print('  margins:', rs['margins'])

rd = frontend.audit_metric(g_schwarzschild, x)
print('Schwarzschild, differenced derivatives:')
print('  max|G| =', mp.nstr(maxabs(rd['G']), 3),
      ' (vacuum up to differencing error)')
print('  differencing error estimate:', rd['diff_error'])
print('  warning:', rd['diff_warning'])


def g_flrw_dust(x):
    a = mp.mpf(x[0]) ** (mp.mpf(2) / 3)
    return [[-1, Z, Z, Z],
            [Z, a * a, Z, Z],
            [Z, Z, a * a, Z],
            [Z, Z, Z, a * a]]


rf = frontend.audit_metric(
    g_flrw_dust, [mp.mpf('0.8'), mp.mpf('0.3'),
                  mp.mpf('-0.2'), mp.mpf('0.5')])
rho = 1 / (6 * mp.pi * mp.mpf('0.8') ** 2)
print('FLRW dust at t = 0.8, differenced:')
print('  margins:', rf['margins'])
print('  analytic rho = 1/(6 pi t^2) =',
      mp.nstr(rho, 6), '-- all four margins equal it')
print('  differencing error estimate:', rf['diff_error'])
