"""stress-audit: numerical and symbolic auditing tools
for energy conditions in general-relativistic spacetimes.

Instruments (each module documents its provenance in the
warp programme's phase record):

* frontend   -- a metric-callable front end: hand over a
                metric g(x) (and optionally its analytic
                derivative callables) and get the point
                audit -- Einstein tensor, true frame,
                spectrum margins, Type read.  Without
                supplied derivatives it differences in
                arbitrary precision and reports the
                differencing error estimate with the
                result, flagged when over tolerance.
* frames     -- adapted orthonormal frames (float64 and
                arbitrary precision), including the fully
                metric-orthonormal "true" frame.
* spectrum   -- Hawking-Ellis Type-I classification and
                NEC/WEC/SEC/DEC margins from a framed
                stress-energy tensor, plus the D3
                discriminant read.
* einstein   -- the Einstein tensor from a metric and
                its derivative tensors (float64 batched,
                time-dependent; mpmath single-point).
* tcov       -- arbitrary-precision stress-energy for
                the radial-profile metric family (lapse,
                mass, shift and conformal profiles as
                radial jets), through the corrected
                "sound" route.
* certificate-- the margin-variation sampled cell
                assessment: from point reads to a
                sampled status over a cell of
                (r, theta) space, under assumptions
                carried in the result (v0.2.0; the
                v0.1.0 'certified' semantics were
                withdrawn by audit finding TP-003).

These are auditing instruments.  They assert nothing
about any particular spacetime; they measure.
"""

from . import (certificate, einstein, frames, frontend,
               spectrum, tcov)

__version__ = '0.1.0'

__all__ = ['frontend', 'frames', 'spectrum', 'einstein',
           'tcov', 'certificate', '__version__']
