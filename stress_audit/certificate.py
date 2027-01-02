"""The margin-variation sampled cell assessment: from
point reads on and around a cell of (r, theta) space
to a sampled minimum and a HEURISTIC variation
allowance for how far the read might move across the
cell, under stated smoothness assumptions.

This instrument does NOT certify the continuum.  It
assesses the samples it took.  The v0.1.0 version of
this module returned a boolean named ``certified``;
the external audit of v0.1.0 (finding TP-003, see
AUDIT_v0.1.0.md) falsified that semantics with a
smooth margin field that is 1.0 at every sample and
stencil point of a cell yet dips to -1.0 in the
interior: the assessment returned certified=True with
allowance B = 0.  No finite sampling plus heuristic
derivative estimates can rule out such interior
variation for an arbitrary read.  v0.2.0 therefore
returns a sampled STATUS, never a certification:

* ``SAMPLED_POSITIVE`` -- the sampled minimum exceeds
  the heuristic variation allowance, UNDER the
  assumptions carried in the result's ``assumptions``
  block.  This is a statement about the samples and
  the stated assumptions, not about the continuum.
* ``SAMPLED_NEGATIVE`` -- a sampled value itself is
  <= 0 (for the margin leg: an actual sampled
  violation; this direction IS decisive -- a negative
  sample is a negative sample).
* ``INDETERMINATE`` -- the read was undefined on the
  samples/stencil, or the allowance covers the
  sampled margin: the assessment cannot settle the
  cell either way.

The assessment covers two scalar legs of a point
read: the minimum energy-condition margin ('m') and
the normalised D3 discriminant ('D').  Method
(registered in phase 986, re-issued through the sound
route in phase 987, where it retrodicted 1,534/1,534
banked breaks with 0 falsifications -- an empirical
performance record on that corpus, not a proof):

* Samples: the read is evaluated on the cell's shared
  3x3 grid; `sampled` is the grid minimum per leg.
* Variation allowance B = max(SAFETY * Taylor
  estimate, secant floor), SAFETY = 2:
  - the Taylor estimate sums first-derivative terms
    Lr*d_r + Lt*d_t and second-derivative terms
    (1/2 Lrr d_r^2 + Lrt d_r d_t + 1/2 Ltt d_t^2),
    where each L is a Richardson-allowance stencil
    estimate at the cell centre: central differences
    at h and h/2, L = max(|D_h|, |D_h/2|) +
    2 |D_h - D_h/2| (the allowance prices the
    stencil's own truncation estimate);
  - the secant floor is the largest slope between
    adjacent grid samples, times the quarter-cell
    size, per axis -- an estimate that does not trust
    the stencil.
  Both ingredients are heuristic estimates from
  finite differences; neither is a bound.
* A leg whose read is undefined anywhere on its
  stencil (margin at a non-Type-I point, D3 at a
  vacuum point) gets B = +inf and an INDETERMINATE
  status.

The point read is supplied by the caller:
``read(beta, r, theta) -> {'min_margin': float|None,
'D3n': float, 'vac': bool}`` -- stress_audit.tcov's
``point_read_mp`` has exactly this shape.  The
assessment is only as sound as the read and the
smoothness assumptions stated in the result; it is a
sampled diagnostic under those assumptions, not a
proof about the continuum.  Provenance: phase 986's
``stencil_bounds`` / ``cell_certificate`` in p986_lib,
with the phase-specific point read replaced by the
caller's callable (the algebra is otherwise verbatim);
v0.2.0 changed the output semantics (TP-003), not the
sampling algebra.
"""

__all__ = ['stencil_bounds', 'cell_certificate', 'SAFETY',
           'ASSUMPTIONS']

SAFETY = 2.0

#: The assumptions every assessment is made under,
#: carried as data in every result (TP-003): a
#: consumer must never have to read a docstring to
#: learn what a status does and does not say.
ASSUMPTIONS = {
    'scope': 'sampled assessment only: the status '
             'describes the sampled points and the '
             'heuristic allowance, under the '
             'assumptions below; it is not a statement '
             'about unsampled points of the cell',
    'read_smoothness': 'the read is assumed smooth at '
                       'the stencil scale; variation '
                       'between sample and stencil '
                       'points is NOT ruled out (see '
                       'AUDIT_v0.1.0.md, TP-003)',
    'variation_allowance': 'B is a heuristic estimate '
                           '(Richardson-allowance '
                           'stencil estimates plus a '
                           'secant floor, times the '
                           'safety factor), not a bound',
    'safety_factor': SAFETY,
    'bound_status': 'heuristic_estimate_not_bound',
}


def _fvals(read, beta, r, theta):
    rec = read(beta, r, theta)
    return rec['min_margin'], rec['D3n'], rec


def stencil_bounds(read, beta, rc, thc, dr, dth):
    """Richardson-allowance derivative ESTIMATES at the
    cell centre (rc, thc) for cell size (dr, dth), per
    leg ('m', 'D'); a leg's entry is None where the read
    is undefined on the stencil (or, for 'D', where any
    stencil point is vacuum).  These are heuristic
    estimates from finite differences, not bounds."""
    hr = dr / 4.0
    ht = dth / 4.0
    pts = {}
    offs = [(0, 0),
            (hr, 0), (-hr, 0), (hr / 2, 0), (-hr / 2, 0),
            (0, ht), (0, -ht), (0, ht / 2), (0, -ht / 2),
            (hr, ht), (hr, -ht), (-hr, ht), (-hr, -ht)]
    for (a, b) in offs:
        pts[(a, b)] = _fvals(read, beta, rc + a, thc + b)
    out = {}
    for leg, ix in (('m', 0), ('D', 1)):
        vals = {k: v[ix] for k, v in pts.items()}
        if any(v is None for v in vals.values()):
            out[leg] = None
            continue
        if leg == 'D' and any(
                pts[k][2]['vac'] for k in pts):
            out[leg] = None
            continue
        c = vals[(0, 0)]
        Dr_h = (vals[(hr, 0)] - vals[(-hr, 0)]) \
            / (2 * hr)
        Dr_h2 = (vals[(hr / 2, 0)]
                 - vals[(-hr / 2, 0)]) / hr
        Dt_h = (vals[(0, ht)] - vals[(0, -ht)]) \
            / (2 * ht)
        Dt_h2 = (vals[(0, ht / 2)]
                 - vals[(0, -ht / 2)]) / ht
        Lr = max(abs(Dr_h), abs(Dr_h2)) \
            + 2 * abs(Dr_h - Dr_h2)
        Lt = max(abs(Dt_h), abs(Dt_h2)) \
            + 2 * abs(Dt_h - Dt_h2)
        Drr = (vals[(hr, 0)] - 2 * c
               + vals[(-hr, 0)]) / hr ** 2
        Dtt = (vals[(0, ht)] - 2 * c
               + vals[(0, -ht)]) / ht ** 2
        Drr2 = (vals[(hr / 2, 0)] - 2 * c
                + vals[(-hr / 2, 0)]) / (hr / 2) ** 2
        Dtt2 = (vals[(0, ht / 2)] - 2 * c
                + vals[(0, -ht / 2)]) / (ht / 2) ** 2
        Lrr = max(abs(Drr), abs(Drr2)) \
            + 2 * abs(Drr - Drr2)
        Ltt = max(abs(Dtt), abs(Dtt2)) \
            + 2 * abs(Dtt - Dtt2)
        Drt = (vals[(hr, ht)] - vals[(hr, -ht)]
               - vals[(-hr, ht)]
               + vals[(-hr, -ht)]) \
            / (4 * hr * ht)
        Lrt = 2 * abs(Drt)
        out[leg] = {'Lr': float(Lr), 'Lt': float(Lt),
                    'Lrr': float(Lrr), 'Ltt': float(Ltt),
                    'Lrt': float(Lrt)}
    return out


def cell_certificate(read, beta, r_lo, r_hi, th_lo, th_hi):
    """The sampled assessment for one cell.  (The
    historical name is kept for API stability; what it
    returns is an assessment, not a certificate.)
    Samples on the shared 3x3 grid; B per the module
    docstring.  Returns {beta, r_lo, r_hi, th_lo,
    th_hi, legs, status, assumptions} with per-leg
    {sampled, B, status, reason}: status is
    'SAMPLED_POSITIVE', 'SAMPLED_NEGATIVE' or
    'INDETERMINATE' per leg, and the cell status is
    SAMPLED_POSITIVE only if both legs are, SAMPLED_
    NEGATIVE if any leg is, else INDETERMINATE.  There
    is deliberately no 'certified' key or value
    anywhere in the result (TP-003)."""
    dr = r_hi - r_lo
    dth = th_hi - th_lo
    rs = [r_lo, 0.5 * (r_lo + r_hi), r_hi]
    ts = [th_lo, 0.5 * (th_lo + th_hi), th_hi]
    samples = {}
    for r in rs:
        for t in ts:
            samples[(r, t)] = read(beta, r, t)
    sb = stencil_bounds(read, beta, rs[1], ts[1],
                        dr, dth)
    d_r = dr / 4.0
    d_t = dth / 4.0
    legs = {}
    for leg, key in (('m', 'min_margin'), ('D', 'D3n')):
        vals = [samples[(r, t)][key]
                for r in rs for t in ts]
        if any(v is None for v in vals):
            legs[leg] = {'sampled': None, 'B': None,
                         'status': 'INDETERMINATE',
                         'reason': 'sample_undefined'}
            continue
        sampled = float(min(vals))
        # secant lower estimate of variation, per axis
        sec = 0.0
        grid = {(r, t): samples[(r, t)][key]
                for r in rs for t in ts}
        for t in ts:
            for a, b in ((0, 1), (1, 2)):
                sec = max(sec, abs(
                    grid[(rs[b], t)] - grid[(rs[a], t)])
                    / (rs[b] - rs[a]) * d_r)
        for r in rs:
            for a, b in ((0, 1), (1, 2)):
                sec = max(sec, abs(
                    grid[(r, ts[b])] - grid[(r, ts[a])])
                    / (ts[b] - ts[a]) * d_t)
        L = sb[leg]
        if L is None:
            B = float('inf')
        else:
            tay = (L['Lr'] * d_r + L['Lt'] * d_t
                   + 0.5 * L['Lrr'] * d_r ** 2
                   + L['Lrt'] * d_r * d_t
                   + 0.5 * L['Ltt'] * d_t ** 2)
            B = max(SAFETY * tay, sec)
        if sampled <= 0:
            status = 'SAMPLED_NEGATIVE'
            reason = 'sampled_value_nonpositive'
        elif sampled - B > 0:
            status = 'SAMPLED_POSITIVE'
            reason = 'ok'
        else:
            status = 'INDETERMINATE'
            reason = 'allowance_covers_margin'
        legs[leg] = {'sampled': sampled,
                     'B': float(B),
                     'status': status,
                     'reason': reason}
    leg_statuses = [legs[leg]['status']
                    for leg in ('m', 'D')]
    if all(s == 'SAMPLED_POSITIVE' for s in leg_statuses):
        status = 'SAMPLED_POSITIVE'
    elif any(s == 'SAMPLED_NEGATIVE' for s in leg_statuses):
        status = 'SAMPLED_NEGATIVE'
    else:
        status = 'INDETERMINATE'
    return {'beta': float(beta),
            'r_lo': float(r_lo), 'r_hi': float(r_hi),
            'th_lo': float(th_lo),
            'th_hi': float(th_hi),
            'legs': legs,
            'status': status,
            'assumptions': dict(ASSUMPTIONS)}
