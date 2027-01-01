"""Standard-spacetime gallery: Minkowski and de Sitter
through the metric-callable front end
(tensorproof.frontend), each checked against its
analytic values.

1. Minkowski in Cartesian coordinates: the Einstein
   tensor is zero and all four energy-condition margins
   are zero.
2. De Sitter with H = 1 in static coordinates,
   g = diag(-(1 - r^2), 1/(1 - r^2), r^2,
            r^2 sin^2(theta)),
   at (t, r, theta, phi) = (0, 0.5, pi/3, 1), with
   analytic derivatives supplied (no differencing).
   The stress-energy is a vacuum-energy fluid with
   rho = 3/(8 pi) and p = -rho, so the front end's
   margins are printed next to the margins
   tensorproof.spectrum reports for that perfect fluid
   -- the comparison is the point of the gallery.

Run: python3 examples/example_gallery.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(
    os.path.abspath(__file__)), '..'))

from mpmath import mp  # noqa: E402

from tensorproof import frontend, spectrum  # noqa: E402

mp.dps = 50
Z = mp.mpf(0)


def maxabs(G):
    return max(abs(G[i][j]) for i in range(4)
               for j in range(4))


# --- Minkowski, Cartesian coordinates ----------------

def g_minkowski(x):
    return [[-1, Z, Z, Z],
            [Z, 1, Z, Z],
            [Z, Z, 1, Z],
            [Z, Z, Z, 1]]


def zero_dg(x):
    return [[[Z] * 4 for _ in range(4)]
            for _ in range(4)]


def zero_ddg(x):
    return [[[[Z] * 4 for _ in range(4)]
             for _ in range(4)] for _ in range(4)]


rm = frontend.audit_metric(g_minkowski,
                           [Z, Z, Z, Z],
                           dg=zero_dg, ddg=zero_ddg)
print('Minkowski (Cartesian), supplied derivatives:')
print('  max|G| =', mp.nstr(maxabs(rm['G']), 3),
      ' (analytic: 0)')
print('  margins:', rm['margins'],
      ' (analytic: all zero)')

# --- De Sitter, static coordinates, H = 1 ------------

def g_de_sitter(x):
    t, r, th, ph = x
    f = 1 - r ** 2
    return [[-f, Z, Z, Z],
            [Z, 1 / f, Z, Z],
            [Z, Z, r ** 2, Z],
            [Z, Z, Z, r ** 2 * mp.sin(th) ** 2]]


def dg_de_sitter(x):
    t, r, th, ph = x
    f = 1 - r ** 2
    dg = [[[Z] * 4 for _ in range(4)] for _ in range(4)]
    dg[1][0][0] = 2 * r
    dg[1][1][1] = 2 * r / f ** 2
    dg[1][2][2] = 2 * r
    dg[1][3][3] = 2 * r * mp.sin(th) ** 2
    dg[2][3][3] = 2 * r ** 2 * mp.sin(th) * mp.cos(th)
    return dg


def ddg_de_sitter(x):
    t, r, th, ph = x
    f = 1 - r ** 2
    d2 = [[[[Z] * 4 for _ in range(4)]
           for _ in range(4)] for _ in range(4)]
    d2[1][1][0][0] = 2
    d2[1][1][1][1] = 2 / f ** 2 + 8 * r ** 2 / f ** 3
    d2[1][1][2][2] = 2
    d2[1][1][3][3] = 2 * mp.sin(th) ** 2
    d2[2][2][3][3] = 2 * r ** 2 * (mp.cos(th) ** 2
                                   - mp.sin(th) ** 2)
    v = 4 * r * mp.sin(th) * mp.cos(th)
    d2[1][2][3][3] = v
    d2[2][1][3][3] = v
    return d2


x_ds = [mp.mpf(0), mp.mpf('0.5'), mp.pi / 3, mp.mpf(1)]
rds = frontend.audit_metric(g_de_sitter, x_ds,
                            dg=dg_de_sitter,
                            ddg=ddg_de_sitter)

# Analytic comparison: vacuum-energy perfect fluid,
# rho = 3/(8 pi), p = -rho, in an orthonormal frame.
rho = 3 / (8 * mp.pi)
that = mp.diag([rho, -rho, -rho, -rho])
analytic = spectrum.margins_mp(that)

print('De Sitter (H = 1, static coordinates), '
      'supplied derivatives:')
print('  analytic rho = 3/(8 pi) =', mp.nstr(rho, 6),
      ', p = -rho')
for key in spectrum.EC_KEYS:
    print('  %s margin: front end %r, analytic %r'
          % (key.upper(), rds['margins'][key],
             analytic[key]))
