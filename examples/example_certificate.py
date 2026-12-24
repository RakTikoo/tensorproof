"""Example: the margin-variation cell certificate over
an analytic read (no spacetime needed -- the certificate
works on any point-read callable with the documented
shape).

A gentle positive margin field certifies over a cell;
the same field with a negative sample does not.

Run: python3 examples/example_certificate.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(
    os.path.abspath(__file__)), '..'))

from stress_audit import certificate  # noqa: E402


def read_of(mfun):
    def read(beta, r, theta):
        return {'min_margin': mfun(r, theta),
                'D3n': 0.5, 'vac': False}
    return read


gentle = read_of(lambda r, th: 1.0 + 0.1 * r)
cert = certificate.cell_certificate(
    gentle, 1.0, 0.0, 1.0, 0.0, 0.5)
print('gentle field: certified =', cert['certified'],
      '| margin leg sampled =',
      cert['legs']['m']['sampled'],
      'B =', round(cert['legs']['m']['B'], 4))

dipping = read_of(lambda r, th: 0.1 - r)
cert = certificate.cell_certificate(
    dipping, 1.0, 0.0, 1.0, 0.0, 0.5)
print('dipping field: certified =', cert['certified'],
      '| margin leg sampled =',
      cert['legs']['m']['sampled'])
