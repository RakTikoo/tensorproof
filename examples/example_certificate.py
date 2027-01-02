"""Example: the margin-variation sampled cell
assessment over an analytic read (no spacetime needed
-- the assessment works on any point-read callable
with the documented shape).

A gentle positive margin field is SAMPLED_POSITIVE
over a cell; the same field with a negative sample is
SAMPLED_NEGATIVE.  The status is a statement about the
samples under the stated assumptions, not a
certificate about the continuum (see AUDIT_v0.1.0.md,
TP-003).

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
print('gentle field: status =', cert['status'],
      '| margin leg sampled =',
      cert['legs']['m']['sampled'],
      'B =', round(cert['legs']['m']['B'], 4))

dipping = read_of(lambda r, th: 0.1 - r)
cert = certificate.cell_certificate(
    dipping, 1.0, 0.0, 1.0, 0.0, 0.5)
print('dipping field: status =', cert['status'],
      '| margin leg sampled =',
      cert['legs']['m']['sampled'])
