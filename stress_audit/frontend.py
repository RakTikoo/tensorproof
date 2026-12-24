"""A metric-callable front end: hand over a metric, get
the audit at a point.

``audit_metric(g, x)`` takes a metric as a callable
``g(x) -> 4x4`` (x a list of 4 coordinates; the returned
entries may be floats, numpy values, or mpmath numbers)
and returns the point audit: the Einstein tensor ``G``,
the stress-energy ``T = G / (8 pi)`` (geometrized units),
``T`` read in the fully g-orthonormal TRUE frame of
:mod:`stress_audit.frames`, the Hawking-Ellis Type-I
read and NEC/WEC/SEC/DEC margins of
:mod:`stress_audit.spectrum`, and the D3 read.  It is a
thin orchestration of the existing instruments --
:func:`stress_audit.einstein.einstein_mp` does the
tensor work -- and changes none of them.

Derivatives, two paths, and the difference matters:

* **Supplied derivatives (preferred).**  Pass ``dg`` and
  ``ddg`` callables with

      dg(x)[e][i][j]    = d_e g_ij        at x
      ddg(x)[e][f][i][j] = d_e d_f g_ij   at x

  They are used exactly as given: no differencing
  anywhere on this path, and the Einstein core itself
  never differences.  Supply both or neither; supplying
  exactly one is an error.

* **Differenced derivatives.**  With neither supplied,
  the derivative tensors are computed from ``g`` alone
  by arbitrary-precision central differencing with
  Richardson extrapolation and step halving
  (:func:`metric_derivatives`).  A differenced result is
  NOT exact, and this front end never presents it as
  one: the returned dict carries ``diff_error`` -- the
  error estimate on each derivative tensor (max |entry|
  Richardson residual, floored by the stencil's
  roundoff amplification, with the programme's
  customary safety factor 2) -- and, when the larger
  estimate exceeds ``diff_tol``, a plain-language
  ``diff_warning`` and ``within_tol = False``.  The verdict is flagged, never
  silently passed.  Note the estimate can only be as
  good as the callable: a ``g`` returning float64 values
  has a float64 noise floor, and the estimate will show
  it.

The point ``x`` is passed to the callables as a list of
mpmath numbers at the working precision (``dps``,
default 50, set by this module).  Callables that return
floats still work; their own rounding is part of what
the differencing estimate measures.
"""

from mpmath import mp

from . import einstein, frames, spectrum

__all__ = ['audit_metric', 'metric_derivatives']

_SAFETY = 2  # the programme's customary safety factor


def _entry(A, i, j):
    try:
        return A[i, j]
    except (TypeError, IndexError, KeyError):
        return A[i][j]


def _mp_matrix(A):
    M = mp.matrix(4, 4)
    for i in range(4):
        for j in range(4):
            M[i, j] = mp.mpf(_entry(A, i, j))
    return M


def _maxabs(M):
    return max(abs(M[i, j]) for i in range(4)
               for j in range(4))


class _Rich:
    """Richardson tracker for one matrix-valued central-
    difference sequence sampled at h, h/2, h/4, ...  The
    central formulas used here have error O(h^2), so one
    extrapolation step (factor 3) removes the leading
    term; the tracker's error estimate for an extrapolated
    value is the change from the previous extrapolated
    value (for the first, the correction term itself).

    That residual alone can UNDERSTATE the error once
    the sequence reaches the evaluation-roundoff floor
    (the successive extrapolations then wander around
    the true value instead of converging to it), so the
    final estimate is floored by the stencil's roundoff
    amplification, K * eps * S / h^p -- S the largest
    |metric entry| seen, eps the working-precision ulp,
    h and p the step and stencil order of the winning
    value, K = 16 covering the stencil coefficients.
    The floor assumes the callable evaluates at working
    precision; a float64 callable's own noise shows up
    in the Richardson residuals themselves, far above
    this floor."""

    _K = 16

    def __init__(self, p):
        self.p = p
        self.prev_raw = None
        self.prev_ext = None
        self.best = None   # (value, err, h)
        self.err = None    # err of the latest extrapolated
        self.rising = 0    # consecutive err increases

    def push(self, raw, h):
        if self.prev_raw is None:
            self.prev_raw = raw
            return
        ext = raw + (raw - self.prev_raw) / 3
        self.prev_raw = raw
        if self.prev_ext is None:
            err = _maxabs(ext - raw)
        else:
            err = _maxabs(ext - self.prev_ext)
        self.prev_ext = ext
        if self.best is None or err < self.best[1]:
            self.best = (ext, err, h)
        if self.err is not None:
            if err > self.err:
                self.rising += 1
            else:
                self.rising = 0
        self.err = err

    def final_err(self, scale):
        _, err, h = self.best
        floor = self._K * mp.eps * scale / h ** self.p
        return max(err, floor)

    @property
    def settled(self):
        """True once the sequence has bottomed out (error
        estimate rising again -- the roundoff floor) or
        hit zero exactly."""
        return self.best is not None \
            and (self.err == 0 or self.rising >= 1)


def metric_derivatives(g, x, dps=50, h0=0.05):
    """First and second derivative tensors of a metric
    callable ``g`` at the point ``x``, by arbitrary-
    precision central differencing with Richardson
    extrapolation and step control.

    Returns ``(dg, d2, errs)`` with ``dg[e][i][j]`` and
    ``d2[e][f][i][j]`` nested lists of mpf, and ``errs``
    a dict ``{'dg': ..., 'd2': ...}`` of mpf error
    estimates: per stencil, the Richardson residual
    floored by the stencil's roundoff amplification
    (see ``_Rich``), then the max over the tensor, times
    the safety factor 2.  The step for direction e
    starts at ``h0 * max(1, |x_e|)`` and halves until
    every stencil's estimate has bottomed out or 24
    halvings are done.  Metric evaluations at the
    shared offsets serve the first-derivative and
    pure-second-derivative stencils at once.
    """
    mp.dps = dps
    x0 = [mp.mpf(v) for v in x]
    if len(x0) != 4:
        raise ValueError('x must have 4 coordinates')
    F0 = _mp_matrix(g(list(x0)))
    scale = _maxabs(F0)
    base = [mp.mpf(h0) * max(mp.mpf(1), abs(v)) for v in x0]
    first = [_Rich(1) for _ in range(4)]
    pure = [_Rich(2) for _ in range(4)]
    mixed = {(e, f): _Rich(2)
             for e in range(4) for f in range(e + 1, 4)}
    trackers = first + pure + list(mixed.values())
    for k in range(24):
        hs = [base[e] / 2 ** k for e in range(4)]
        Fp, Fm = {}, {}
        for e in range(4):
            xp = list(x0)
            xp[e] += hs[e]
            xm = list(x0)
            xm[e] -= hs[e]
            Fp[e] = _mp_matrix(g(xp))
            Fm[e] = _mp_matrix(g(xm))
            scale = max(scale, _maxabs(Fp[e]),
                        _maxabs(Fm[e]))
        for e in range(4):
            first[e].push((Fp[e] - Fm[e]) / (2 * hs[e]),
                          hs[e])
            pure[e].push((Fp[e] - 2 * F0 + Fm[e])
                         / hs[e] ** 2, hs[e])
        for (e, f), tr in mixed.items():
            def at(se, sf):
                xx = list(x0)
                xx[e] += se * hs[e]
                xx[f] += sf * hs[f]
                A = _mp_matrix(g(xx))
                return A
            corners = [at(1, 1), at(1, -1), at(-1, 1),
                       at(-1, -1)]
            for A in corners:
                scale = max(scale, _maxabs(A))
            raw = (corners[0] - corners[1] - corners[2]
                   + corners[3]) / (4 * hs[e] * hs[f])
            tr.push(raw, mp.sqrt(hs[e] * hs[f]))
        if k >= 2 and all(t.settled for t in trackers):
            break
    dg = [[[first[e].best[0][i, j] for j in range(4)]
           for i in range(4)] for e in range(4)]
    d2 = [[None] * 4 for _ in range(4)]
    for e in range(4):
        d2[e][e] = [[pure[e].best[0][i, j] for j in range(4)]
                    for i in range(4)]
    for (e, f), tr in mixed.items():
        vals = [[tr.best[0][i, j] for j in range(4)]
                for i in range(4)]
        d2[e][f] = vals
        d2[f][e] = vals
    errs = {'dg': _SAFETY * max(first[e].final_err(scale)
                               for e in range(4)),
            'd2': _SAFETY * max(
                [pure[e].final_err(scale) for e in range(4)]
                + [tr.final_err(scale)
                   for tr in mixed.values()])}
    return dg, d2, errs


def _nested(A, shape):
    """Read a user derivative callable's return into
    nested lists of mpf.  ``shape`` is (4, 4, 4) for dg
    or (4, 4, 4, 4) for ddg; entries are read by
    successive indexing, so lists, tuples and numpy
    arrays all work."""
    if len(shape) == 3:
        return [[[mp.mpf(A[e][i][j]) for j in range(4)]
                 for i in range(4)] for e in range(4)]
    return [[[[mp.mpf(A[e][f][i][j]) for j in range(4)]
              for i in range(4)] for f in range(4)]
            for e in range(4)]


def audit_metric(g, x, n=(1, 0, 0), dg=None, ddg=None,
                 dps=50, diff_tol=None, h0=0.05):
    """Audit one point of a metric given as a callable.

    ``g(x)`` returns the 4x4 metric at ``x`` (a list of
    4 coordinates).  ``n`` is the spatial direction
    (coordinate components) for the adapted TRUE frame;
    it need not be pre-normalised -- the frame
    normalises in g.  ``dg`` / ``ddg`` are the optional
    supplied derivative callables (see the module
    docstring); ``diff_tol`` is the absolute tolerance
    on the differencing error estimates (default
    1e-12) used only on the differenced path.

    Returns a dict: ``G`` and ``T`` (nested lists of
    mpf), ``That`` (mp matrix, T in the true frame),
    ``typeI``, ``margins`` / ``min_margin`` (floats, or
    None when not Type I, with ``reason`` then set),
    ``D3n``, ``s``, ``vac``, ``frame_error`` (the
    frame's exact orthonormality defect, mpf), ``path``
    ('supplied' or 'differenced'), and on the
    differenced path ``diff_error`` / ``diff_warning``.
    """
    mp.dps = dps
    if (dg is None) != (ddg is None):
        raise ValueError(
            'supply both dg and ddg, or neither: exactly '
            'one supplied would leave the other to be '
            'differenced, and this front end does not mix '
            'the two paths silently')
    x0 = [mp.mpf(v) for v in x]
    if len(x0) != 4:
        raise ValueError('x must have 4 coordinates')
    gm = _mp_matrix(g(list(x0)))
    if dg is not None:
        path = 'supplied'
        dg_t = _nested(dg(list(x0)), (4, 4, 4))
        d2_t = _nested(ddg(list(x0)), (4, 4, 4, 4))
        diff_error = None
        diff_warning = None
    else:
        path = 'differenced'
        dg_t, d2_t, errs = metric_derivatives(
            g, x0, dps=dps, h0=h0)
        tol = mp.mpf('1e-12') if diff_tol is None \
            else mp.mpf(diff_tol)
        est = max(errs['dg'], errs['d2'])
        within = bool(est <= tol)
        diff_error = {'dg': float(errs['dg']),
                      'd2': float(errs['d2']),
                      'tol': float(tol),
                      'within_tol': within}
        diff_warning = None
        if not within:
            diff_warning = (
                f'differencing error estimate '
                f'{float(est):.3e} exceeds diff_tol '
                f'{float(tol):.3e} on the metric '
                f'derivative tensors: read the margins '
                f'as uncertain at that scale. For an '
                f'exact read, supply analytic derivatives '
                f'via dg and ddg.')
    dg_m = [_mp_matrix(dg_t[e]) for e in range(4)]
    d2_m = [[_mp_matrix(d2_t[e][f]) for f in range(4)]
            for e in range(4)]
    G = einstein.einstein_mp(gm, dg_m, d2_m)
    T = [[G[i][j] / (8 * mp.pi) for j in range(4)]
         for i in range(4)]
    Tm = _mp_matrix(T)
    F = frames.frame_mp_true(
        gm, [mp.mpf(v) for v in n])
    frame_error = frames.check_frame_mp(F, gm, mp)
    That = F.T * Tm * F
    That = (That + That.T) / 2
    mg = spectrum.margins_mp(That)
    d3n, s, vac = spectrum.d3n_mp(That)
    if mg.get('typeI'):
        margins = {kk: float(mg[kk])
                   for kk in spectrum.EC_KEYS}
        min_margin = float(min(margins.values()))
        reason = None
    else:
        margins = None
        min_margin = None
        reason = mg.get('reason')
    return {'x': [float(v) for v in x0],
            'path': path,
            'G': G, 'T': T, 'That': That,
            'typeI': bool(mg.get('typeI')),
            'margins': margins, 'min_margin': min_margin,
            'reason': reason,
            'D3n': float(d3n), 's': float(s), 'vac': vac,
            'frame_error': frame_error,
            'diff_error': diff_error,
            'diff_warning': diff_warning}
