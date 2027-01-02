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
  HEURISTIC error estimate on each derivative tensor
  (max |entry| Richardson residual, floored by the
  stencil's roundoff amplification, with the
  programme's customary safety factor 2) -- and, when
  the larger estimate exceeds ``diff_tol``, a
  plain-language ``diff_warning`` and
  ``within_tol = False``.  The verdict is flagged, never
  silently passed.  Note the estimate can only be as
  good as the callable: a ``g`` returning float64 values
  has a float64 noise floor, and the estimate will show
  it.

  The estimate is a convergence diagnostic, NOT an
  error bound, and v0.2.0 labels it as such everywhere
  it surfaces.  No finite sampling scheme bounds an
  arbitrary callable's derivatives: a metric can hide
  variation between every sampled point (the TP-005
  dyadic-aliasing construction in
  ``tests/test_audit_regressions.py`` does exactly
  this to the dyadic ladder).  As a guard,
  :func:`metric_derivatives` cross-checks the dyadic
  ladder against two independent non-dyadic schedules
  (golden-ratio step ratios, one of them offset by a
  factor seeded deterministically from the point).  If
  the schedules disagree beyond their combined
  heuristic estimates, the result is marked
  ``error_status = 'unresolved'`` and the reported
  uncertainty is widened to the disagreement: the
  instrument then says plainly that it cannot settle
  the derivative, instead of reporting a small confident
  number.  Agreement between the schedules is NOT
  correctness evidence and is never labelled as a
  bound: on agreement the status is ``'heuristic'`` --
  a heuristic estimate that survived a cross-check,
  nothing more.  ``audit_metric`` propagates this as
  ``derivatives_status``: ``'INDETERMINATE'`` when
  unresolved, ``'NUMERICALLY_STABLE'`` when the
  schedules agree and the estimate is within
  ``diff_tol``, ``'COMPUTED'`` when they agree but the
  estimate exceeds ``diff_tol``, and ``'SUPPLIED'``
  on the supplied-derivatives path (no estimator is
  involved there at all).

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
    difference sequence sampled at steps in a constant
    ratio ``r`` (2 for the primary dyadic ladder, the
    golden ratio for the cross-check ladders).  The
    central formulas used here have error O(h^2), so one
    extrapolation step (factor r^2 / (r^2 - 1)) removes
    the leading term; the tracker's error estimate for
    an extrapolated value is the change from the
    previous extrapolated value (for the first, the
    correction term itself).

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
    this floor.

    The estimate is a HEURISTIC convergence diagnostic.
    It is not, and is never presented as, an error
    bound: a callable can hide variation between every
    sampled point of every ladder here (see the TP-005
    aliasing regression test).  The tracker records
    every extrapolated value so the cross-check in
    :func:`metric_derivatives` can compare the settled
    tail of an independent ladder against the primary
    ladder's winning value."""

    _K = 16

    def __init__(self, p, ratio=2):
        self.p = p
        # Sampling at h then h/ratio, with error c*h^2:
        # the extrapolated value is
        # raw + (raw - prev_raw) / (ratio^2 - 1).
        self.denom = mp.mpf(ratio) ** 2 - 1
        self.prev_raw = None
        self.prev_ext = None
        self.best = None   # (value, err, h)
        self.err = None    # err of the latest extrapolated
        self.rising = 0    # consecutive err increases
        self.exts = []     # every extrapolated value
        self.last_h = None

    def push(self, raw, h):
        self.last_h = h
        if self.prev_raw is None:
            self.prev_raw = raw
            return
        ext = raw + (raw - self.prev_raw) / self.denom
        self.prev_raw = raw
        self.exts.append(ext)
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

    def tail(self, n=3):
        """The last ``n`` extrapolated values: the
        ladder's settled tail, used by the cross-check
        in :func:`metric_derivatives`.  Agreement is
        judged against the tail, not the whole history,
        so a ladder's coarse early extrapolations (large
        honest truncation) cannot masquerade as
        disagreement."""
        return self.exts[-n:]

    def at_floor(self, scale):
        """True when the latest residual has bottomed
        out at the stencil's roundoff floor for the
        CURRENT step (or hit zero exactly): the
        sequence is wandering at roundoff, not still
        changing.  A sequence whose residuals are
        rising ABOVE the floor is NOT at floor -- its
        values are still moving, which for a cross-check
        ladder means keep descending."""
        if self.err is None:
            return False
        if self.err == 0:
            return True
        floor = self._K * mp.eps * scale \
            / self.last_h ** self.p
        return self.rising >= 1 and self.err <= 4 * floor


def _ladder(g, x0, F0, base, ratio, nsteps, c=1,
            early_exit_h=None):
    """One full differencing ladder at a constant step
    ratio: trackers for the first, pure-second and
    mixed-second stencils, sampled at
    ``base * c / ratio**k`` for k = 0..nsteps-1.
    Returns (first, pure, mixed, scale, hmins) with
    the trackers, the largest |metric entry| seen, and
    per-step min_e step sizes.  Unlike the primary
    ladder in :func:`metric_derivatives` this never
    breaks early just because residuals rose once:
    with ``early_exit_h`` set it stops only once the
    step is below that scale AND every tracker is at
    its roundoff floor (see ``_Rich.at_floor``) -- a
    sequence still changing above the floor keeps the
    ladder descending."""
    first = [_Rich(1, ratio) for _ in range(4)]
    pure = [_Rich(2, ratio) for _ in range(4)]
    mixed = {(e, f): _Rich(2, ratio)
             for e in range(4) for f in range(e + 1, 4)}
    scale = _maxabs(F0)
    hmins = []
    for k in range(nsteps):
        hs = [base[e] * mp.mpf(c) / mp.mpf(ratio) ** k
              for e in range(4)]
        hmins.append(min(hs))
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
                return _mp_matrix(g(xx))
            corners = [at(1, 1), at(1, -1), at(-1, 1),
                       at(-1, -1)]
            for A in corners:
                scale = max(scale, _maxabs(A))
            raw = (corners[0] - corners[1] - corners[2]
                   + corners[3]) / (4 * hs[e] * hs[f])
            tr.push(raw, mp.sqrt(hs[e] * hs[f]))
        if early_exit_h is not None \
                and hmins[-1] < early_exit_h \
                and all(t.at_floor(scale)
                        for t in first + pure
                        + list(mixed.values())):
            break
    return first, pure, mixed, scale, hmins


def _tails(first, pure, mixed, hmins=None):
    """(tail_dg, tail_d2): the ladders' settled tails
    -- for each of the last (up to) 3 extrapolation
    steps, the full dg and d2 tensors those steps
    produced, as nested lists in the shapes
    :func:`metric_derivatives` returns.  When
    ``hmins`` (per-step min step sizes, as returned by
    :func:`_ladder`) is given, the entries are
    (tensor, hmin) pairs instead of bare tensors."""
    n = min(len(first[0].exts), 3)
    out_dg, out_d2 = [], []
    for s in range(n):
        ix = -(n - s)
        dg_t = [[[first[e].exts[ix][i, j]
                  for j in range(4)] for i in range(4)]
                for e in range(4)]
        m = [[None] * 4 for _ in range(4)]
        for e in range(4):
            m[e][e] = [[pure[e].exts[ix][i, j]
                        for j in range(4)] for i in range(4)]
        for (e, f), tr in mixed.items():
            vals = [[tr.exts[ix][i, j] for j in range(4)]
                    for i in range(4)]
            m[e][f] = vals
            m[f][e] = vals
        if hmins is None:
            out_dg.append(dg_t)
            out_d2.append(m)
        else:
            # Ext index ix belongs to ladder step
            # k = len(exts) + ix + 1 (a ladder's first
            # push only seeds prev_raw).
            k = len(first[0].exts) + ix + 1
            out_dg.append((dg_t, hmins[k]))
            out_d2.append((m, hmins[k]))
    return out_dg, out_d2


def _ladder_readout(first, pure, mixed, scale):
    """(dg, d2, err_dg, err_d2, tail_dg, tail_d2) from
    a ladder's trackers: winning values as nested
    lists, per-tensor heuristic error estimates
    (Richardson residual floored by roundoff
    amplification, NO safety factor -- callers apply
    it), and the settled tails for cross-check
    comparison."""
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
    err_dg = max(first[e].final_err(scale)
                 for e in range(4))
    err_d2 = max([pure[e].final_err(scale)
                  for e in range(4)]
                 + [tr.final_err(scale)
                    for tr in mixed.values()])
    tail_dg, tail_d2 = _tails(first, pure, mixed)
    return dg, d2, err_dg, err_d2, tail_dg, tail_d2


def _tensor_maxdiff(A, B):
    """Max |entry| difference between two nested-list
    derivative tensors of the same shape (4x4x4 or
    4x4x4x4), read recursively."""
    if isinstance(A, (list, tuple)):
        return max(_tensor_maxdiff(a, b)
                   for a, b in zip(A, B))
    return abs(A - B)


def metric_derivatives(g, x, dps=50, h0=0.05):
    """First and second derivative tensors of a metric
    callable ``g`` at the point ``x``, by arbitrary-
    precision central differencing with Richardson
    extrapolation and step control, cross-checked
    against independent non-dyadic ladders.

    Returns ``(dg, d2, errs)`` with ``dg[e][i][j]`` and
    ``d2[e][f][i][j]`` nested lists of mpf, and ``errs``
    a dict with ``'dg'`` / ``'d2'`` mpf HEURISTIC error
    estimates, ``'error_status'`` ('heuristic' or
    'unresolved') and ``'cross_disagreement'`` (the
    per-tensor max disagreement between the primary
    ladder's winning values and the settled tails of
    the cross-check ladders).

    The estimates are per stencil the Richardson
    residual floored by the stencil's roundoff
    amplification (see ``_Rich``), then the max over
    the tensor, times the safety factor 2.  They are
    convergence diagnostics, NOT error bounds: no
    finite sampling scheme bounds an arbitrary
    callable's derivatives, and a callable can hide
    variation between every sampled point (the TP-005
    aliasing regression test constructs one).  The
    primary ladder is therefore cross-checked against
    two ladders that do not share its dyadic steps:
    golden-ratio step ratios, one with its whole step
    scale offset by a factor in [1, 3/2) seeded
    deterministically from ``x``.  If a cross-check
    ladder's settled tail disagrees with the primary
    winning value beyond the two ladders' combined
    heuristic estimates, the tensor is 'unresolved':
    its reported estimate is widened to the
    disagreement, and the disagreement is reported,
    never hidden.  Agreement is labelled 'heuristic'
    only -- agreement between sampling schemes is not
    correctness evidence and is never presented as a
    bound.

    The step for direction e starts at
    ``h0 * max(1, |x_e|)`` and halves until every
    stencil's estimate has bottomed out or 24 halvings
    are done.  Metric evaluations at the shared offsets
    serve the first-derivative and pure-second-
    derivative stencils at once.
    """
    mp.dps = dps
    x0 = [mp.mpf(v) for v in x]
    if len(x0) != 4:
        raise ValueError('x must have 4 coordinates')
    raw0 = g(list(x0))
    F0 = _mp_matrix(raw0)
    # The callable's own output quantisation: a
    # float64-valued callable's values are rounded at
    # 2**-53 no matter what precision the differencing
    # runs at, and its deep-step stencils are dominated
    # by that quantisation.  The cross-check evidence
    # floor below uses the larger of the cross
    # precision's eps and this callable floor, so a
    # float64 callable's quantisation noise is not
    # mistaken for hidden variation (the README
    # quick-start's float Schwarzschild callable is
    # the standing example).
    eps_call = mp.mpf(0)
    for row in raw0:
        for v in row:
            if isinstance(v, mp.mpf) \
                    or isinstance(v, (int, bool)):
                continue
            eps_call = mp.mpf(2) ** -53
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
    dg, d2, errp_dg, errp_d2, _, _ = _ladder_readout(
        first, pure, mixed, scale)
    # --- cross-check ladders (TP-005 guard) ---
    # Two ladders that do not share the primary's
    # dyadic steps (golden-ratio step ratios; the
    # second offset by a factor in [1, 3/2) seeded
    # deterministically from x), evaluated at a HIGHER
    # working precision (dps + 50) and descending to
    # the primary ladder's maximum relative depth
    # (base * 2**-24).  The higher precision matters:
    # a variation can be invisible at the primary's
    # dps not only between its sample points but inside
    # its own rounding of the metric values (the
    # TP-005B dps-30 cell is exactly this), and only a
    # deeper read can see it.  A tail value counts as
    # disagreement evidence only for the part of its
    # deviation from the primary winning value that
    # exceeds its own roundoff floor at its own step
    # (K * eps_eff * S / h^p, the _Rich floor form;
    # eps_eff is the larger of the cross precision's
    # eps and the callable's own output quantisation,
    # so a float64 callable's quantisation noise at
    # deep steps is not evidence either) -- roundoff
    # wander in the cross ladder itself is not
    # evidence.  The tensor is 'unresolved' when the
    # evidence exceeds the safety-factored combined
    # heuristic estimates.
    phi = (1 + mp.sqrt(5)) / 2
    seed = sum(mp.mpf(i + 1) * x0[i] for i in range(4))
    frac = (mp.sin(seed * mp.mpf('127.1'))
            * mp.mpf('43758.5453')) % 1
    c_off = 1 + frac / 2
    nsteps_cross = 36  # phi**-36 < 2**-24
    dis_dg = mp.mpf(0)
    dis_d2 = mp.mpf(0)
    errc_dg = mp.mpf(0)
    errc_d2 = mp.mpf(0)
    try:
        mp.dps = dps + 50
        F0c = _mp_matrix(g(list(x0)))
        eps_c = max(mp.eps, eps_call)
        for ratio, c in ((phi, 1), (phi, c_off)):
            cf, cp, cm, cs, chm = _ladder(
                g, x0, F0c, base, ratio, nsteps_cross,
                c=c, early_exit_h=min(base)
                * mp.mpf(2) ** -12)
            _, _, ec_dg, ec_d2, _, _ = \
                _ladder_readout(cf, cp, cm, cs)
            errc_dg = max(errc_dg, ec_dg)
            errc_d2 = max(errc_d2, ec_d2)
            tail_dg, tail_d2 = _tails(cf, cp, cm, chm)
            for t, hmin in tail_dg:
                ev = _tensor_maxdiff(dg, t) \
                    - _Rich._K * eps_c * cs / hmin
                if ev > dis_dg:
                    dis_dg = ev
            for t, hmin in tail_d2:
                ev = _tensor_maxdiff(d2, t) \
                    - _Rich._K * eps_c * cs / hmin ** 2
                if ev > dis_d2:
                    dis_d2 = ev
    finally:
        mp.dps = dps
    unresolved = (dis_dg > _SAFETY * (errp_dg + errc_dg)) \
        or (dis_d2 > _SAFETY * (errp_d2 + errc_d2))
    errs = {'dg': _SAFETY * max(errp_dg, errc_dg,
                                dis_dg if dis_dg
                                > _SAFETY * (errp_dg
                                              + errc_dg)
                                else mp.mpf(0)),
            'd2': _SAFETY * max(errp_d2, errc_d2,
                                dis_d2 if dis_d2
                                > _SAFETY * (errp_d2
                                              + errc_d2)
                                else mp.mpf(0)),
            'error_status': 'unresolved' if unresolved
                            else 'heuristic',
            'cross_disagreement': {'dg': dis_dg,
                                   'd2': dis_d2}}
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
    ``typeI``, ``margins`` / ``min_margin`` (mpf since
    v0.2.0 -- v0.1.0 returned floats, which destroyed
    the sign of margins below ~1e-308, TP-001; or None
    when not Type I, with ``reason`` then set),
    ``frame_status`` ('OK' or 'FRAME_INVALID' -- on
    FRAME_INVALID the frame construction was unsafe,
    ``frame_error`` is None, ``frame_note`` says why,
    and no margins are returned: TP-002),
    ``D3n``, ``s``, ``vac``, ``frame_error`` (the
    frame's exact orthonormality defect, mpf), ``path``
    ('supplied' or 'differenced'), ``derivatives_status``
    ('SUPPLIED', 'NUMERICALLY_STABLE', 'COMPUTED' or
    'INDETERMINATE'; see the module docstring -- an
    INDETERMINATE differencing result is never presented
    as a settled read), and on the differenced path
    ``diff_error`` / ``diff_warning``.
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
        derivatives_status = 'SUPPLIED'
    else:
        path = 'differenced'
        dg_t, d2_t, errs = metric_derivatives(
            g, x0, dps=dps, h0=h0)
        tol = mp.mpf('1e-12') if diff_tol is None \
            else mp.mpf(diff_tol)
        est = max(errs['dg'], errs['d2'])
        unresolved = errs['error_status'] == 'unresolved'
        within = bool(est <= tol) and not unresolved
        if unresolved:
            derivatives_status = 'INDETERMINATE'
        elif within:
            derivatives_status = 'NUMERICALLY_STABLE'
        else:
            derivatives_status = 'COMPUTED'
        diff_error = {'dg': float(errs['dg']),
                      'd2': float(errs['d2']),
                      'tol': float(tol),
                      'within_tol': within,
                      'error_status': errs['error_status'],
                      'cross_disagreement':
                          {'dg': float(
                              errs['cross_disagreement']
                              ['dg']),
                           'd2': float(
                              errs['cross_disagreement']
                              ['d2'])}}
        diff_warning = None
        if unresolved:
            diff_warning = (
                f'differencing cross-check unresolved: '
                f'the dyadic and non-dyadic step '
                f'schedules disagree by up to '
                f'{float(max(errs["cross_disagreement"].values())):.3e} '
                f'on the metric derivative tensors, '
                f'beyond their combined heuristic '
                f'estimates. The derivative read is '
                f'INDETERMINATE at that scale: the '
                f'metric may hide variation between '
                f'sampled points, and no sampling scheme '
                f'can rule that out. For an exact read, '
                f'supply analytic derivatives via dg '
                f'and ddg.')
        elif not within:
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
    # Frame gate (TP-002): the frame is constructed by
    # the checked route -- metric Gram-Schmidt with
    # conditioning checks and a self-verification.  If
    # the construction is unsafe, the audit returns
    # FRAME_INVALID with NO margins: a frame whose legs
    # are not orthonormal in g makes every downstream
    # margin meaningless, and v0.1.0 computed the defect
    # without gating on it.
    try:
        F, finfo = frames.frame_mp_true_checked(
            gm, [mp.mpf(v) for v in n])
    except frames.FrameError as exc:
        return {'x': [float(v) for v in x0],
                'path': path,
                'derivatives_status': derivatives_status,
                'G': G, 'T': T, 'That': None,
                'typeI': False,
                'classification': None,
                'margins': None, 'min_margin': None,
                'reason': 'frame_invalid',
                'frame_status': 'FRAME_INVALID',
                'frame_error': None,
                'frame_note': str(exc),
                'D3n': None, 's': None, 'vac': None,
                'diff_error': diff_error,
                'diff_warning': diff_warning}
    frame_error = finfo['frame_error']
    That = F.T * Tm * F
    That = (That + That.T) / 2
    mg = spectrum.margins_mp(That)
    d3n, s, vac = spectrum.d3n_mp(That)
    if mg.get('typeI'):
        margins = {kk: mg[kk]
                   for kk in spectrum.EC_KEYS}
        min_margin = min(margins.values())
        reason = None
    else:
        margins = None
        min_margin = None
        reason = mg.get('reason')
    return {'x': [float(v) for v in x0],
            'path': path,
            'derivatives_status': derivatives_status,
            'G': G, 'T': T, 'That': That,
            'typeI': bool(mg.get('typeI')),
            'classification': mg.get('classification'),
            'margins': margins, 'min_margin': min_margin,
            'reason': reason,
            'frame_status': 'OK',
            'frame_error': frame_error,
            'frame_note': None,
            'D3n': float(d3n), 's': float(s), 'vac': vac,
            'frame_error': frame_error,
            'diff_error': diff_error,
            'diff_warning': diff_warning}
