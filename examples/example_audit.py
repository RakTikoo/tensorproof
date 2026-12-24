"""Example: audit two points of a radial-profile
spacetime with stress_audit.

1. Schwarzschild (vacuum): the packaged mp route must
   return zero stress-energy.
2. The same spatial profile with a flat lapse (a = 0)
   is NOT vacuum -- the family separates lapse from
   mass profile, and the audit shows the difference.

Run: python3 examples/example_audit.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(
    os.path.abspath(__file__)), '..'))

from mpmath import mp  # noqa: E402

from stress_audit import tcov  # noqa: E402

mp.dps = 50
ZERO = lambda r: (mp.mpf(0), mp.mpf(0), mp.mpf(0))  # noqa: E731
M = mp.mpf(1)


def schwarzschild_lapse(r):
    w = 1 - 2 * M / r
    a1 = (M / r ** 2) / w
    a2 = a1 * (-2 / r - (2 * M / r ** 2) / w)
    return mp.log(w) / 2, a1, a2


mass = lambda r: (M, mp.mpf(0), mp.mpf(0))  # noqa: E731
pt = [4.0, 1.0, 0.5]

vac = {'a': schwarzschild_lapse, 'm': mass,
       'S': ZERO, 'sigma': ZERO}
T, g, _ = tcov.tcov_mp(vac, 0.0, pt)
print('Schwarzschild (a = lapse, m = M):  max|T| =',
      mp.nstr(max(abs(T[i, j]) for i in range(4)
                  for j in range(4)), 3))

flat = {'a': ZERO, 'm': mass, 'S': ZERO, 'sigma': ZERO}
T, g, _ = tcov.tcov_mp(flat, 0.0, pt)
print('Flat lapse   (a = 0,     m = M):  max|T| =',
      mp.nstr(max(abs(T[i, j]) for i in range(4)
                  for j in range(4)), 3))

rec = tcov.point_read_mp(vac, 0.0, 6.0, 0.3)
print('Point read at (r=6, theta=0.3) on Schwarzschild:',
      {k: rec[k] for k in ('typeI', 'vac', 'D3n')})
