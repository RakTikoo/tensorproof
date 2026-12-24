"""The margin-variation cell certificate: from point
reads on and around a cell of (r, theta) space to a bound
on how far the read can move ANYWHERE in the cell, and
hence a certificate that the read stays positive on the
whole cell when sampled_min - B > 0.

The certificate covers two scalar legs of a point read:
the minimum energy-condition margin ('m') and the
normalised D3 discriminant ('D').  Method (registered in
phase 986, re-issued through the sound route in phase
987, where it retrodicted 1,534/1,534 banked breaks with
0 falsifications):

* Samples: the read is evaluated on the cell's shared
  3x3 grid; `sampled` is the grid minimum per leg.
* Variation bound B = max(SAFETY * Taylor bound, secant
  floor), SAFETY = 2:
  - the Taylor bound sums first-derivative terms
    Lr*d_r + Lt*d_t and second-derivative terms
    (1/2 Lrr d_r^2 + Lrt d_r d_t + 1/2 Ltt d_t^2),
    where each L is a Richardson-allowance stencil bound
    at the cell centre: central differences at h and h/2,
    L = max(|D_h|, |D_h/2|) + 2 |D_h - D_h/2| (the
    allowance prices the stencil's own truncation);
  - the secant floor is the largest slope between
    adjacent grid samples, times the quarter-cell size,
    per axis -- a bound that does not trust the stencil.
* A leg whose read is undefined anywhere on its stencil
  (margin at a non-Type-I point, D3 at a vacuum point)
  gets B = +inf and cannot certify.

The point read is supplied by the caller:
``read(beta, r, theta) -> {'min_margin': float|None,
'D3n': float, 'vac': bool}`` -- stress_audit.tcov's
``point_read_mp`` has exactly this shape.  The
certificate is only as sound as the read and the
stencil's smoothness assumptions; it is a bound under
those assumptions, not a proof about the continuum
independent of them.  Provenance: phase 986's
``stencil_bounds`` / ``cell_certificate`` in p986_lib,
with the phase-specific point read replaced by the
caller's callable (the algebra is otherwise verbatim).
"""

__all__ = ['stencil_bounds', 'cell_certificate', 'SAFETY']

SAFETY = 2.0


def _fvals(read, beta, r, theta):
    rec = read(beta, r, theta)
    return rec['min_margin'], rec['D3n'], rec


def stencil_bounds(read, beta, rc, thc, dr, dth):
    """Richardson-allowance derivative bounds at the
    cell centre (rc, thc) for cell size (dr, dth), per
    leg ('m', 'D'); a leg's entry is None where the read
    is undefined on the stencil (or, for 'D', where any
    stencil point is vacuum)."""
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
    """The certificate for one cell.  Samples on the
    shared 3x3 grid; B per the module docstring.
    Returns {beta, r_lo, r_hi, th_lo, th_hi, legs,
    certified} with per-leg {sampled, B, certified,
    reason}."""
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
                         'certified': False,
                         'reason': 'sample_undefined'}
            continue
        sampled = float(min(vals))
        # secant lower bound on variation, per axis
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
        legs[leg] = {'sampled': sampled,
                     'B': float(B),
                     'certified': bool(
                         sampled - B > 0),
                     'reason': 'ok'}
    certified = bool(legs['m']['certified']
                     and legs['D']['certified'])
    return {'beta': float(beta),
            'r_lo': float(r_lo), 'r_hi': float(r_hi),
            'th_lo': float(th_lo),
            'th_hi': float(th_hi),
            'legs': legs,
            'certified': certified}
