"""Independent cross-check (not a banked record): the
packaged tcov_mp on generic polynomial profiles vs a
from-scratch sympy Einstein tensor of the same metric
in Cartesian coordinates.  Guards against an error
shared by the whole lineage the instrument was
transcribed from.  System python3.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import sympy as sp  # noqa: E402
from mpmath import mp  # noqa: E402

from tensorproof import tcov  # noqa: E402

mp.dps = 50

# Profiles (functions of r): a = 0.03 r^2, m = 0.1 r^3 /
# (1 + r^2) is not polynomial -- use jets via sympy
# lambdify of the functions and their derivatives.
r_s = sp.symbols('r', positive=True)
A = sp.Rational(3, 100) * r_s ** 2
Mf = sp.Rational(1, 10) * r_s ** 3 / (1 + r_s ** 2)
Sf = sp.Rational(1, 20) * r_s ** 2
SG = sp.Rational(1, 50) * r_s ** 2 / (1 + r_s)


def jet_of(expr):
    d1 = sp.diff(expr, r_s)
    d2 = sp.diff(d1, r_s)
    fv = sp.lambdify(r_s, expr, 'mpmath')
    f1 = sp.lambdify(r_s, d1, 'mpmath')
    f2 = sp.lambdify(r_s, d2, 'mpmath')
    return lambda r: (mp.mpf(fv(r)), mp.mpf(f1(r)),
                      mp.mpf(f2(r)))


PROFILES = {'a': jet_of(A), 'm': jet_of(Mf),
            'S': jet_of(Sf), 'sigma': jet_of(SG)}
beta = sp.Rational(7, 10)

# Build the metric in Cartesian coordinates with sympy.
t, x, y, z = sp.symbols('t x y z')
cs = [t, x, y, z]
rr = sp.sqrt(x ** 2 + y ** 2 + z ** 2)
nn = [x / rr, y / rr, z / rr]
E = sp.exp(2 * A.subs(r_s, rr))
psi = 1 / (1 - 2 * Mf.subs(r_s, rr) / rr) - 1
Phi = sp.exp(2 * SG.subs(r_s, rr))
Sv = Sf.subs(r_s, rr)
gsp = sp.zeros(4, 4)
gsp[0, 0] = -Phi * E
for i in range(3):
    # the shift is along the radial direction n, not x
    gsp[0, i + 1] = gsp[i + 1, 0] = -Phi * beta * Sv * nn[i]
for i in range(3):
    for j in range(3):
        gsp[i + 1, j + 1] = Phi * (
            (1 if i == j else 0) + psi * nn[i] * nn[j])

pt = {t: 0, x: sp.Rational(13, 10), y: sp.Rational(7, 10),
      z: sp.Rational(1, 5)}
ginv = gsp.inv()
Gam = [[[sum(ginv[a, dd] * (gsp.diff(cs[b])[dd, c]
                            + gsp.diff(cs[c])[dd, b]
                            - gsp.diff(cs[dd])[b, c])
             for dd in range(4)) / 2
         for c in range(4)] for b in range(4)]
       for a in range(4)]
Ric = [[sum(Gam[a][b][dd].diff(cs[a])
            - Gam[a][b][a].diff(cs[dd])
            + sum(Gam[a][a][e] * Gam[e][b][dd]
                  - Gam[a][dd][e] * Gam[e][b][a]
                  for e in range(4))
            for a in range(4))
        for dd in range(4)] for b in range(4)]
Rsc = sum(ginv[i, j] * Ric[i][j]
          for i in range(4) for j in range(4))
Gsp = sp.Matrix(4, 4, lambda i, j:
                Ric[i][j] - Rsc * gsp[i, j] / 2)
G_ref = np.array(Gsp.subs(pt).tolist(), dtype=float) \
    / (8 * np.pi)

T, g, loc = tcov.tcov_mp(
    PROFILES, float(beta),
    [float(pt[x]), float(pt[y]), float(pt[z])])
T_np = np.array([[float(T[i, j]) for j in range(4)]
                 for i in range(4)])
scale = max(np.max(np.abs(G_ref)), 1e-300)
dev = np.max(np.abs(T_np - G_ref)) / scale
print(f'tcov_mp vs sympy (generic profiles, beta=0.7): '
      f'max rel dev {dev:.3e}')
assert dev < 1e-9, dev
print('PASS')
