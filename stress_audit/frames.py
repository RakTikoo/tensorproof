"""Adapted orthonormal frames for a metric in ADM-like form.

Given a 4x4 metric ``g`` (signature -+++, with a timelike
``g[0, :]`` row) and a spatial direction ``n`` (unit 3-vector),
these build a tetrad ``F`` whose columns are the frame legs
``e_a`` (a = 0..3: Eulerian timelike leg, radial leg along
``n``, and two tangential legs), such that ``F.T @ g @ F``
is the Minkowski metric.  A stress-energy tensor ``Tcov`` is
read in the frame as ``That = F.T @ Tcov @ F``.

Three variants, in increasing strictness:

* ``frame_true`` (float64) and ``frame_mp_metric`` (mpmath)
  use the ADM split of ``g`` itself for the timelike and
  radial legs, but leave the tangential legs normalised in
  the Euclidean sense.  This is exact whenever the spatial
  metric's tangential eigenvalue is 1 (e.g. no conformal
  wrap).  Provenance: phase 944's ``_frame_np`` construction,
  carried by phase 993 (``_frame_mp_metric``) and phase 1003
  (``frame_true``).

* ``frame_mp_true`` (mpmath) normalises EVERY leg in the
  metric ``g`` itself, tangential legs included.  It
  coincides with the metric frame iff the conformal factor
  of ``g``'s spatial block is 1 at the point, and is the
  deciding frame wherever the two differ.  Provenance:
  phase 993's ``_frame_mp_true``, banked as the reference
  frame in phase 998 after incident I-993-1 (a lineage frame
  whose radial leg was orthonormal only in an unwrapped
  metric misread wrapped points).

v0.2.0 (TP-002): the v0.1.0 ``frame_mp_true`` normalised
the tangential legs in ``g`` but never orthogonalised
them against the radial leg or each other in ``g``, so
for a general metric its legs were not mutually
orthonormal (measured defect 0.3536 on the audit's
cross-term construction) -- and the front end computed
the defect without gating on it.  The construction is
now metric Gram-Schmidt over the spatial block, with
conditioning checks on every orthogonalisation step,
and it REFUSES (raises :class:`FrameError`) rather than
returning an unsafe frame: a leg whose surviving norm
is a tiny fraction of its seed's norm, a non-positive
or cancellation-swamped lapse, or a finished frame
whose own orthonormality defect exceeds the gate all
raise.  ``frame_mp_true_checked`` returns the frame
plus its diagnostics; the front end converts a
FrameError into a FRAME_INVALID result with no margins.

The tangential legs are built from the fixed seed direction
(1, 0, 0) projected orthogonal to ``n`` (falling back to
(0, 1, 0) / (0, 0, 1) near the seed axis), then
``e_out = e_in x n``.  Inside the exactly degenerate
tangential eigenspace of a spherically symmetric spatial
metric this choice is a convention; frame-invariant reads
(spectrum, margins, D3) do not depend on it.
"""

import numpy as np

__all__ = ['frame_true', 'frame_mp_metric', 'frame_mp_true',
           'frame_mp_true_checked', 'check_frame_mp',
           'FrameError']


class FrameError(ValueError):
    """A g-orthonormal frame could not be constructed
    safely: the metric's spatial block is degenerate,
    indefinite or too ill-conditioned for the
    Gram-Schmidt construction at the working precision,
    the lapse is non-positive or cancellation-swamped,
    or the finished frame fails its own orthonormality
    check.  Raised instead of returning a frame whose
    legs are not mutually orthonormal in g (TP-002)."""


def frame_true(g0, n):
    """float64 adapted frame.  ``g0`` is (4, 4), ``n`` a unit
    3-vector.  Returns ``(F, meta)`` with ``F`` (4, 4) whose
    columns are the legs, and meta carrying alpha (lapse),
    B = gamma(n, n) and beta_up (shift)."""
    g0 = np.asarray(g0, dtype=float)
    n = np.asarray(n, dtype=float)
    gamma = g0[1:, 1:]
    beta_cov = g0[0, 1:]
    gamma_inv = np.linalg.inv(gamma)
    beta_up = gamma_inv @ beta_cov
    alpha2 = -g0[0, 0] + float(beta_cov @ beta_up)
    alpha = np.sqrt(alpha2)
    B = float(n @ gamma @ n)
    e0 = np.zeros(4)
    e0[0] = 1.0 / alpha
    e0[1:] = -beta_up / alpha
    e1 = np.zeros(4)
    e1[1:] = n / np.sqrt(B)
    xh = np.array([1.0, 0.0, 0.0])
    w = xh - (xh @ n) * n
    nw = float(np.linalg.norm(w))
    if nw < 1e-12:
        cand = np.array([0.0, 1.0, 0.0])
        if abs(cand @ n) > 0.9:
            cand = np.array([0.0, 0.0, 1.0])
        w = cand - (cand @ n) * n
        nw = float(np.linalg.norm(w))
    eins = w / nw
    eout = np.cross(eins, n)
    e2 = np.zeros(4)
    e2[1:] = eins
    e3 = np.zeros(4)
    e3[1:] = eout
    F = np.stack([e0, e1, e2, e3], axis=1)
    return F, {'alpha': alpha, 'B': B, 'n': n,
               'beta_up': beta_up}


def frame_mp_metric(g, n):
    """mpmath version of the metric frame (phase 993's
    ``_frame_mp_metric``).  ``g`` is a 4x4 mp matrix, ``n`` a
    list of 3 mpf.  Returns the 4x4 mp frame matrix."""
    from mpmath import mp
    gamma = mp.matrix(3, 3)
    beta_cov = mp.matrix(3, 1)
    for i in range(3):
        beta_cov[i] = g[0, i + 1]
        for j in range(3):
            gamma[i, j] = g[i + 1, j + 1]
    gamma_inv = gamma ** -1
    beta_up = gamma_inv * beta_cov
    alpha2 = -g[0, 0] + sum(beta_cov[i] * beta_up[i]
                            for i in range(3))
    alpha = mp.sqrt(alpha2)
    B = mp.mpf(0)
    for i in range(3):
        for j in range(3):
            B += n[i] * gamma[i, j] * n[j]
    F = mp.zeros(4, 4)
    F[0, 0] = 1 / alpha
    for i in range(3):
        F[i + 1, 0] = -beta_up[i] / alpha
    sqB = mp.sqrt(B)
    for i in range(3):
        F[i + 1, 1] = n[i] / sqB
    eins, eout = _tangential_mp(n)
    for i in range(3):
        F[i + 1, 2] = eins[i]
        F[i + 1, 3] = eout[i]
    return F


def check_frame_mp(F, g, mp):
    """Max |F^T g F - eta| for an mpmath frame: 0 (to
    working precision) iff F is exactly g-orthonormal.
    The metric frame FAILS this check exactly when the
    spatial metric's tangential eigenvalue differs from
    1 -- run it before trusting a metric-frame read on
    an unfamiliar metric (the I-993-1 trap)."""
    eta = mp.diag([mp.mpf(-1), mp.mpf(1), mp.mpf(1),
                   mp.mpf(1)])
    M = F.T * g * F - eta
    return max(abs(M[i, j]) for i in range(4)
               for j in range(4))


def frame_mp_true(g, n):
    """The fully g-orthonormal adapted frame in mpmath:
    every leg, tangential included, is orthonormalised
    in the metric ``g`` itself (metric Gram-Schmidt,
    v0.2.0 -- see the module docstring and TP-002).
    ``g`` is a 4x4 mp matrix, ``n`` a list of 3 mpf.
    Returns the 4x4 mp frame.  Raises FrameError when
    the construction is unsafe at the working precision
    (v0.1.0 silently returned non-orthonormal legs for
    a general metric)."""
    F, _info = frame_mp_true_checked(g, n)
    return F


def frame_mp_true_checked(g, n, cond_tol=None,
                          frame_tol=None):
    """frame_mp_true with diagnostics: returns
    (F, info) with info = {'frame_error', 'leg_ratios',
    'alpha2', 'status': 'OK'}, or raises FrameError.
    ``leg_ratios`` are the Gram-Schmidt conditioning
    ratios: each leg's surviving squared norm as a
    fraction of its seed's squared norm -- a leg that
    survives only by cancellation (ratio at or below
    ``cond_tol``, default 10**(-dps/3)) makes the
    construction unsafe.  The finished frame is
    verified against ``frame_tol`` (default
    10**(-dps/2)) with check_frame_mp before it is
    returned."""
    from mpmath import mp
    if cond_tol is None:
        cond_tol = mp.mpf(10) ** (-(mp.dps // 3))
    if frame_tol is None:
        frame_tol = mp.mpf(10) ** (-(mp.dps // 2))
    gamma = [[g[i + 1, j + 1] for j in range(3)]
             for i in range(3)]
    beta_cov = [g[0, i + 1] for i in range(3)]

    def gdot(u, v):
        return sum(u[i] * gamma[i][j] * v[j]
                   for i in range(3) for j in range(3))

    def ginv_apply(v):
        gm = mp.matrix(3, 3)
        for i in range(3):
            for j in range(3):
                gm[i, j] = gamma[i][j]
        try:
            gi = gm ** -1
        except Exception as exc:
            raise FrameError(
                'spatial metric block is not invertible: '
                f'{exc}') from exc
        return [sum(gi[i, j] * v[j] for j in range(3))
                for i in range(3)]

    beta_up = ginv_apply(beta_cov)
    alpha2 = -g[0, 0] + sum(beta_cov[i] * beta_up[i]
                            for i in range(3))
    scale_a = abs(g[0, 0]) + sum(
        abs(beta_cov[i] * beta_up[i]) for i in range(3))
    if alpha2 <= 0:
        raise FrameError(
            f'lapse squared is not positive: {alpha2}')
    if alpha2 <= scale_a * frame_tol:
        raise FrameError(
            'lapse squared is positive but '
            'cancellation-swamped at the working '
            f'precision: alpha2={alpha2} against a '
            f'cancellation scale of {scale_a} '
            '(the timelike leg is approaching null as '
            'far as this construction can tell)')
    alpha = mp.sqrt(alpha2)
    eins, eout = _tangential_mp(n)
    seeds = [list(n), list(eins), list(eout)]
    basis = []   # (u_j, gdot(u_j, u_j))
    ratios = []
    for s in seeds:
        seed_norm = gdot(s, s)
        if seed_norm <= 0:
            raise FrameError(
                'a frame seed direction is not spacelike '
                f'in g (squared norm {seed_norm}): the '
                'spatial block is indefinite or the '
                'direction is null in g -- an isotropic '
                'pivot cannot be normalised')
        u = list(s)
        for uj, qj in basis:
            coef = gdot(u, uj) / qj
            u = [u[i] - coef * uj[i] for i in range(3)]
        q = gdot(u, u)
        ratio = q / seed_norm if seed_norm else mp.mpf(0)
        if q <= 0 or ratio <= cond_tol:
            raise FrameError(
                'Gram-Schmidt leg is degenerate or '
                'ill-conditioned: surviving squared norm '
                f'{q} from seed norm {seed_norm} '
                f'(ratio {ratio} <= cond_tol {cond_tol}) '
                '-- the spatial legs are nearly parallel '
                'in g or the spatial block is nearly '
                'singular')
        basis.append((u, q))
        ratios.append(ratio)
    F = mp.zeros(4, 4)
    F[0, 0] = 1 / alpha
    for i in range(3):
        F[i + 1, 0] = -beta_up[i] / alpha
    for a, (u, q) in enumerate(basis):
        sq = mp.sqrt(q)
        for i in range(3):
            F[i + 1, a + 1] = u[i] / sq
    fe = check_frame_mp(F, g, mp)
    if fe > frame_tol:
        raise FrameError(
            'constructed frame fails its own '
            f'orthonormality check: defect {fe} > gate '
            f'{frame_tol}')
    info = {'frame_error': fe, 'leg_ratios': ratios,
            'alpha2': alpha2, 'status': 'OK'}
    return F, info


def _tangential_mp(n):
    """(e_in, e_out) as mpf lists: the seed-projection
    tangential pair shared by the mp frames (Euclidean
    normalised; frame_mp_true renormalises in g)."""
    from mpmath import mp
    xh = [mp.mpf(1), mp.mpf(0), mp.mpf(0)]
    xn = sum(xh[i] * n[i] for i in range(3))
    w = [xh[i] - xn * n[i] for i in range(3)]
    nw = mp.sqrt(sum(v * v for v in w))
    if nw < mp.mpf('1e-20'):
        cand = [mp.mpf(0), mp.mpf(1), mp.mpf(0)]
        cn = sum(cand[i] * n[i] for i in range(3))
        if abs(cn) > mp.mpf('0.9'):
            cand = [mp.mpf(0), mp.mpf(0), mp.mpf(1)]
            cn = sum(cand[i] * n[i] for i in range(3))
        w = [cand[i] - cn * n[i] for i in range(3)]
        nw = mp.sqrt(sum(v * v for v in w))
    eins = [v / nw for v in w]
    eout = [eins[1] * n[2] - eins[2] * n[1],
            eins[2] * n[0] - eins[0] * n[2],
            eins[0] * n[1] - eins[1] * n[0]]
    return eins, eout
