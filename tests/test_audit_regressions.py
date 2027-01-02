"""Audit regression tests: the exact constructions
from the external adversarial audit of v0.1.0 (see
AUDIT_v0.1.0.md and REPAIR_SCOPE_v0.2.md), kept
verbatim in construction, with the pass bars the
repair scope set for v0.2.0.  These tests must never
be weakened: if a construction here starts passing
for the wrong reason, that is a finding, not a fix.

Run: python3 -m unittest discover -s tests -v
"""

import unittest

from mpmath import mp

from stress_audit import certificate, frontend, spectrum


def _aliasing_metric(delta, amplitude):
    """The TP-005 adversarial metric: Minkowski plus a
    g_tt perturbation oscillating with period ``delta``
    in t, amplitude ``amplitude``.  Every dyadic sample
    point of the v0.1.0 ladder lands on a whole number
    of periods, so the perturbation is invisible to it.
    True d2 g_tt/dt2 at the origin is
    amplitude * (2 pi / delta)^2."""
    def g(x):
        t = x[0]
        pert = amplitude * (1 - mp.cos(2 * mp.pi * t
                                       / delta))
        return [[-1 + pert, 0, 0, 0],
                [0, 1, 0, 0],
                [0, 0, 1, 0],
                [0, 0, 0, 1]]
    return g


class TestTP005Aliasing(unittest.TestCase):
    """TP-005: the differencing error estimator must
    never report a small confident error on a metric
    whose variation hides between the dyadic ladder's
    sample points.  Pass bar (scope): the result is
    marked 'unresolved', OR the reported uncertainty
    covers the true error.  A small confident estimate
    is a FAIL."""

    def _run_cell(self, dps, h0, delta):
        mp.dps = dps
        amplitude = mp.mpf('1e-40')
        delta = mp.mpf(delta)
        g = _aliasing_metric(delta, amplitude)
        dg, d2, errs = frontend.metric_derivatives(
            g, [0, 0, 0, 0], dps=dps, h0=h0)
        true_d2 = amplitude * (2 * mp.pi / delta) ** 2
        got = d2[0][0][0][0]
        true_err = abs(got - true_d2)
        return errs, true_err

    def _assert_not_confidently_wrong(self, errs,
                                      true_err):
        if errs['error_status'] == 'unresolved':
            return
        self.assertGreaterEqual(
            errs['d2'], true_err,
            'estimator reported a small confident error '
            'on an aliasing metric: status=%s '
            'estimate=%s true error=%s'
            % (errs['error_status'],
               mp.nstr(errs['d2'], 3),
               mp.nstr(true_err, 3)))

    def test_tp005a_dyadic_aliasing(self):
        # Verbatim construction: delta = 0.05 / 2^23,
        # amplitude 1e-40, dps 50, h0 0.05.  On v0.1.0
        # this returned d2 = 0.0 with a reported error
        # of 1.37e-46 against a true value of 1.11e-22.
        errs, true_err = self._run_cell(
            50, '0.05', mp.mpf('0.05') / 2 ** 23)
        self.assertGreater(true_err, mp.mpf('1e-23'))
        self._assert_not_confidently_wrong(errs,
                                           true_err)

    def test_tp005b_grid_dps30_h0_01(self):
        # Grid cell: dps 30, h0 0.1, delta rebuilt from
        # h0 (0.1 / 2^23).  v0.1.0: R ~ 1.1e4.
        errs, true_err = self._run_cell(
            30, '0.1', mp.mpf('0.1') / 2 ** 23)
        self.assertGreater(true_err, mp.mpf('1e-24'))
        self._assert_not_confidently_wrong(errs,
                                           true_err)

    def test_tp005b_grid_dps50_h0_001_fixed_delta(self):
        # Grid cell: dps 50, h0 0.01, delta kept at
        # 0.05 / 2^23 (alignment broken in the primary
        # ladder's favour, yet v0.1.0 still failed:
        # R ~ 8.7e13).
        errs, true_err = self._run_cell(
            50, '0.01', mp.mpf('0.05') / 2 ** 23)
        self.assertGreater(true_err, mp.mpf('1e-23'))
        self._assert_not_confidently_wrong(errs,
                                           true_err)

    def test_tp005_sanity_polynomial_stable(self):
        # A polynomial metric is differenced essentially
        # exactly; the cross-check must NOT raise a
        # false unresolved on it, and the status must be
        # the agreement label 'heuristic' (never a
        # bound-flavoured word).
        mp.dps = 50

        def g(x):
            t, r, th, ph = x
            return [[-1 - t * t / 10 - r * r / 20,
                     0, 0, 0],
                    [0, 1 + t * r / 30, 0, 0],
                    [0, 0, 1 + r * r, 0],
                    [0, 0, 0, 1 + th * th]]
        dg, d2, errs = frontend.metric_derivatives(
            g, [mp.mpf('0.4'), mp.mpf('0.9'),
                mp.mpf('0.3'), mp.mpf('0.2')], dps=50)
        self.assertEqual(errs['error_status'],
                         'heuristic')
        # analytic: d2 g_tt/dt2 = -1/5, dg_tt/dr = -r/10
        self.assertLess(
            abs(d2[0][0][0][0] - mp.mpf('-0.2')),
            mp.mpf('1e-30'))
        self.assertLess(
            abs(dg[1][0][0] - mp.mpf('-0.09')),
            mp.mpf('1e-30'))
        self.assertLess(errs['d2'], mp.mpf('1e-25'))


class TestTP005FrontendStatus(unittest.TestCase):
    """TP-005 propagation: audit_metric must surface
    the differencing status; an unresolved cross-check
    makes the read INDETERMINATE with a warning, never
    a quiet pass."""

    def test_aliasing_metric_is_indeterminate(self):
        mp.dps = 50
        delta = mp.mpf('0.05') / 2 ** 23
        g = _aliasing_metric(delta, mp.mpf('1e-40'))
        res = frontend.audit_metric(
            g, [0, 0, 0, 0], dps=50, h0=mp.mpf('0.05'))
        if res['diff_error']['error_status'] \
                == 'unresolved':
            self.assertEqual(res['derivatives_status'],
                             'INDETERMINATE')
            self.assertIsNotNone(res['diff_warning'])
            self.assertFalse(
                res['diff_error']['within_tol'])
        else:
            # The only other acceptable outcome: the
            # reported estimate covers the scale of the
            # hidden derivative (1.11e-22).
            self.assertGreaterEqual(
                res['diff_error']['d2'], 1e-23)


if __name__ == '__main__':
    unittest.main()


# ------------------------------------------------------
# TP-003 -- the cell assessment must never certify.
# The auditor's construction: a smooth margin field
# that is 1.0 at every sample and stencil point of the
# cell [0,1] x [0,1] yet dips to -1.0 at the interior
# point (0.2, 0.2):
#     m(r, th) = 1 - 2 * bump,  bump = (1 - (d/rho)^2)^2
#     for d < rho else 0,  d = dist to (0.2, 0.2),
#     rho = 0.03.
# Every grid point ({0, 0.5, 1}^2) and every stencil
# point (centre (0.5, 0.5) +/- 0.25 / 0.125 per axis)
# is at distance >= 0.28 > rho from the dip centre, so
# all sampled/stencil values are exactly 1.0 and the
# v0.1.0 allowance was B = 0.0: v0.1.0 returned
# certified=True while the true interior margin is
# -1.0.  v0.2.0 may return at most SAMPLED_POSITIVE
# (a statement about the samples under the stated
# assumptions), must carry the assumptions as data,
# and must not contain a 'certified' claim anywhere.
# ------------------------------------------------------

def _bump_read(beta, r, theta):
    d2 = (r - 0.2) ** 2 + (theta - 0.2) ** 2
    rho2 = 0.03 ** 2
    if d2 < rho2:
        bump = (1 - d2 / rho2) ** 2
        m = 1.0 - 2.0 * bump
    else:
        m = 1.0
    return {'min_margin': m, 'D3n': 1.0, 'vac': False}


def _all_keys(obj):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield k
            yield from _all_keys(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _all_keys(v)


def _all_values(obj):
    if isinstance(obj, dict):
        for v in obj.values():
            yield from _all_values(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _all_values(v)
    else:
        yield obj


class TestTP003CertificateSemantics(unittest.TestCase):

    def test_tp003_bump_cell(self):
        # the construction itself: interior value -1.0
        self.assertEqual(
            _bump_read(1.0, 0.2, 0.2)['min_margin'], -1.0)
        cert = certificate.cell_certificate(
            _bump_read, 1.0, 0.0, 1.0, 0.0, 1.0)
        # sampled values are all 1.0 and B is 0.0, as in
        # the audit -- the numbers are unchanged; only
        # the claim is.
        self.assertEqual(cert['legs']['m']['sampled'], 1.0)
        self.assertEqual(cert['legs']['m']['B'], 0.0)
        # at most SAMPLED_POSITIVE, with assumptions as
        # data, and no certification anywhere
        self.assertEqual(cert['status'],
                         'SAMPLED_POSITIVE')
        self.assertIn('assumptions', cert)
        self.assertEqual(
            cert['assumptions']['bound_status'],
            'heuristic_estimate_not_bound')
        self.assertNotIn('certified', list(_all_keys(cert)))
        self.assertNotIn('certified',
                         [str(v) for v in _all_values(cert)])

    def test_tp003_negative_sample_is_negative(self):
        def read(beta, r, theta):
            return {'min_margin': -0.5, 'D3n': 1.0,
                    'vac': False}
        cert = certificate.cell_certificate(
            read, 1.0, 0.0, 1.0, 0.0, 1.0)
        self.assertEqual(cert['status'], 'SAMPLED_NEGATIVE')
        self.assertEqual(cert['legs']['m']['status'],
                         'SAMPLED_NEGATIVE')

    def test_tp003_allowance_covered_is_indeterminate(self):
        # positive samples, but a steep field: the
        # allowance covers the sampled margin
        def read(beta, r, theta):
            return {'min_margin': 0.01 + r, 'D3n': 1.0,
                    'vac': False}
        cert = certificate.cell_certificate(
            read, 1.0, 0.0, 4.0, 0.0, 0.5)
        self.assertEqual(cert['legs']['m']['status'],
                         'INDETERMINATE')
        self.assertEqual(cert['status'], 'INDETERMINATE')


# ------------------------------------------------------
# TP-001 -- margins must stay in mpmath end to end.
# The auditor's construction: a Type-I tensor whose
# true NEC margin is -1e-4000 (That = diag(1,
# -1-1e-4000, 0, 0), i.e. rho = 1, p1 = -1-1e-4000).
# At dps 50 the eigen-solve
# itself cannot resolve 1e-4000 against 1, so the test
# runs at dps 4100, where mpmath resolves it exactly;
# v0.1.0 then destroyed the sign at the return boundary
# by converting to float64 (float(-1e-4000) == 0.0).
# v0.2.0 must return the mpf values with signs intact,
# through margins_mp, through serialisation, and
# through downstream aggregation; the ONLY place the
# value may collapse to 0.0 is the explicitly lossy
# margins_to_floats presentation helper.
# ------------------------------------------------------

class TestTP001Precision(unittest.TestCase):

    def _that(self, margin_sign):
        # That = diag(rho, p1, 0, 0) with rho = 1 and
        # p1 = -1 + margin, so the NEC margin rho + p1
        # is exactly margin = margin_sign * 1e-4000.
        mp.dps = 4100
        margin = mp.mpf('1e-4000') * margin_sign
        That = mp.matrix(4, 4)
        That[0, 0] = 1
        That[1, 1] = -1 + margin
        return That

    def test_tp001_subfloat_margin_sign_preserved(self):
        from stress_audit import spectrum
        mg = spectrum.margins_mp(self._that(-1))
        self.assertTrue(mg['typeI'])
        for k in spectrum.EC_KEYS:
            self.assertIsInstance(mg[k], mp.mpf)
            # the iterative eigensolver carries working-
            # precision roundoff (~1e-4100 absolute at
            # dps 4100); the margin must match the true
            # -1e-4000 to well beyond float64's reach,
            # with its sign intact
            self.assertLess(
                abs(mg[k] - mp.mpf('-1e-4000')),
                mp.mpf('1e-4080'))
            self.assertLess(mg[k], 0)
        self.assertIsInstance(mg['rho'], mp.mpf)
        self.assertIsInstance(mg['p_all'][0], mp.mpf)

    def test_tp001_positive_subfloat_margin(self):
        from stress_audit import spectrum
        mg = spectrum.margins_mp(self._that(+1))
        self.assertLess(
            abs(mg['nec'] - mp.mpf('1e-4000')),
            mp.mpf('1e-4080'))
        self.assertGreater(mg['nec'], 0)

    def test_tp001_serialisation_round_trip(self):
        from stress_audit import spectrum
        mg = spectrum.margins_mp(self._that(-1))
        for k in spectrum.EC_KEYS:
            back = mp.mpf(mp.nstr(mg[k], 4105))
            self.assertEqual(back, mg[k])
            self.assertLess(back, 0)

    def test_tp001_downstream_aggregation_keeps_sign(self):
        from stress_audit import spectrum
        mgs = [spectrum.margins_mp(self._that(-1)),
               spectrum.margins_mp(self._that(+1))]
        worst = min(min(mg[k] for k in spectrum.EC_KEYS)
                    for mg in mgs)
        self.assertLess(
            abs(worst - mp.mpf('-1e-4000')),
            mp.mpf('1e-4080'))
        self.assertLess(worst, 0)

    def test_tp001_lossy_helper_is_the_only_float_loss(self):
        from stress_audit import spectrum
        mg = spectrum.margins_mp(self._that(-1))
        fl = spectrum.margins_to_floats(mg)
        # the helper is honestly lossy: the value dies
        # there, and only there
        self.assertEqual(fl['nec'], 0.0)
        self.assertIsInstance(fl['nec'], float)
        # the source result is untouched
        self.assertLess(
            abs(mg['nec'] - mp.mpf('-1e-4000')),
            mp.mpf('1e-4080'))

    def tearDown(self):
        mp.dps = 50


# ------------------------------------------------------
# TP-002 -- the true frame must be orthonormal in g
# for a GENERAL metric, and unsafe constructions must
# refuse.  The auditor's construction: spatial block
# gamma = [[2,1,0],[1,1,0],[0,0,1]] (the in-plane
# block of [[2,1],[1,1]]), lapse 1, no shift, n along
# x.  v0.1.0's frame_mp_true normalised the tangential
# legs in g but never orthogonalised them against the
# radial leg in g: measured defect 0.3535533905932737...
# (= 0.5/sqrt(2)) in F^T g F, and audit_metric computed
# that defect without gating on it.  v0.2.0 builds the
# frame by metric Gram-Schmidt with conditioning
# checks: this construction must come back orthonormal
# to working precision, and degenerate / indefinite /
# nearly-parallel constructions must raise FrameError
# (frontend: FRAME_INVALID, no margins).
# ------------------------------------------------------

def _gamma_metric():
    mp.dps = 50
    g = mp.matrix(4, 4)
    g[0, 0] = -1
    g[1, 1] = 2
    g[1, 2] = 1
    g[2, 1] = 1
    g[2, 2] = 1
    g[3, 3] = 1
    return g


class TestTP002Frames(unittest.TestCase):

    def test_tp002_cross_term_frame_orthonormal(self):
        from stress_audit import frames
        g = _gamma_metric()
        n = [mp.mpf(1), mp.mpf(0), mp.mpf(0)]
        F, info = frames.frame_mp_true_checked(g, n)
        self.assertEqual(info['status'], 'OK')
        self.assertLess(info['frame_error'],
                        mp.mpf('1e-40'))
        self.assertLess(
            frames.check_frame_mp(F, g, mp),
            mp.mpf('1e-40'))

    def test_tp002_nearly_parallel_legs_refused(self):
        # gamma = [[1, c], [c, 1]] in-plane with
        # c = 1 - 1e-30: eigenvalues 2 and 2e-30 -- the
        # tangential seed survives Gram-Schmidt only by
        # cancellation (ratio ~2e-30)
        from stress_audit import frames
        mp.dps = 50
        c = 1 - mp.mpf('1e-30')
        g = mp.matrix(4, 4)
        g[0, 0] = -1
        g[1, 1] = 1
        g[1, 2] = c
        g[2, 1] = c
        g[2, 2] = 1
        g[3, 3] = 1
        n = [mp.mpf(0), mp.mpf(1), mp.mpf(0)]
        with self.assertRaises(frames.FrameError):
            frames.frame_mp_true_checked(g, n)

    def test_tp002_singular_spatial_block_refused(self):
        from stress_audit import frames
        mp.dps = 50
        g = mp.diag([mp.mpf(-1), mp.mpf(1), mp.mpf(1),
                     mp.mpf(0)])
        n = [mp.mpf(0), mp.mpf(0), mp.mpf(1)]
        with self.assertRaises(frames.FrameError):
            frames.frame_mp_true_checked(g, n)

    def test_tp002_indefinite_spatial_block_refused(self):
        # an isotropic (null-in-g) pivot: the seed along
        # the flipped-sign direction has negative
        # squared norm -- never normalised silently
        from stress_audit import frames
        mp.dps = 50
        g = mp.diag([mp.mpf(-1), mp.mpf(1), mp.mpf(-1),
                     mp.mpf(1)])
        n = [mp.mpf(0), mp.mpf(1), mp.mpf(0)]
        with self.assertRaises(frames.FrameError):
            frames.frame_mp_true_checked(g, n)

    def test_tp002_frontend_gates_on_frame(self):
        # the nearly-parallel metric through the front
        # end (constant metric, supplied zero
        # derivatives): FRAME_INVALID and no margins,
        # never an ordinary verdict
        mp.dps = 50
        c = 1 - mp.mpf('1e-30')

        def gfun(x):
            return [[-1, 0, 0, 0], [0, 1, c, 0],
                    [0, c, 1, 0], [0, 0, 0, 1]]

        def zero3(x):
            return [[[0] * 4 for _ in range(4)]
                    for _ in range(4)]

        def zero4(x):
            return [[[[0] * 4 for _ in range(4)]
                     for _ in range(4)] for _ in range(4)]

        res = frontend.audit_metric(
            gfun, [0, 0, 0, 0], n=(0, 1, 0),
            dg=zero3, ddg=zero4)
        self.assertEqual(res['frame_status'],
                         'FRAME_INVALID')
        self.assertIsNone(res['margins'])
        self.assertIsNone(res['min_margin'])
        self.assertIsNone(res['frame_error'])
        self.assertEqual(res['reason'], 'frame_invalid')

    def test_tp002_frontend_cross_term_frame_ok(self):
        # the auditor's cross-term metric through the
        # front end: the frame gate passes and the
        # defect is at working precision
        mp.dps = 50

        def gfun(x):
            return [[-1, 0, 0, 0], [0, 2, 1, 0],
                    [0, 1, 1, 0], [0, 0, 0, 1]]

        def zero3(x):
            return [[[0] * 4 for _ in range(4)]
                    for _ in range(4)]

        def zero4(x):
            return [[[[0] * 4 for _ in range(4)]
                     for _ in range(4)] for _ in range(4)]

        res = frontend.audit_metric(
            gfun, [0, 0, 0, 0], n=(1, 0, 0),
            dg=zero3, ddg=zero4)
        self.assertEqual(res['frame_status'], 'OK')
        self.assertLess(res['frame_error'],
                        mp.mpf('1e-40'))


# ------------------------------------------------------
# TP-004 -- classification must not flip under a boost,
# and undecidable must not look like non-Type-I.
# Construction (the auditor's TP-004A): the rest tensor
# That0 = diag(4, 1, 2, 3) (rho = 4, p = (1, 2, 3);
# exact margins NEC 5, WEC 4, SEC 5, DEC 1 -- SEC is
# the min slack across the SEC inequalities, not
# rho + sum p = 10) boosted along x by rapidity y,
# That' = Lambda That0 Lambda^T.  The eigenvalues are
# boost-invariant, but mp.eig's Euclidean-normalised
# timelike eigenvector has eta-norm ~ -2 exp(-2y),
# which v0.1.0's fixed tolerance (scale * 1e-30,
# = 4e-30 here) read as "no timelike eigenvector" from
# y ~ 35: typeI flipped to False at y = 40 with exact
# eigenvalues and zero imaginary parts throughout
# (diagnosed in the repair build at dps 80, the
# audit's diagnostic precision; see AUDIT_v0.1.0.md).
# v0.2.0 decides the eta-norm's SIGN against the norm
# sum's own rounding scale, guards the spectrum's
# reality with a sqrt(eps) * entry-scale band, and
# cross-checks every decisive classification at
# dps + 50: at dps 80, y <= 40 returns the exact
# margins and y = 60 is INDETERMINATE; at dps 30/50
# the family is exact where the precision supports it
# and INDETERMINATE where it does not -- never a
# decisive wrong answer, never a bare False.
# TP-004B: eigenvalue degeneracy sweep -- a spatial
# eigenvalue approaching the timelike one with gap
# eps -> 0 must not disturb the classification.
# ------------------------------------------------------

def _boosted_that(y):
    ch = mp.cosh(y)
    sh = mp.sinh(y)
    L = mp.matrix([[ch, sh, 0, 0], [sh, ch, 0, 0],
                   [0, 0, 1, 0], [0, 0, 0, 1]])
    T0 = mp.diag([mp.mpf(4), mp.mpf(1), mp.mpf(2),
                  mp.mpf(3)])
    return L * T0 * L.T


class TestTP004Classification(unittest.TestCase):

    def test_tp004a_boosts_0_to_30_exact(self):
        # the audit's grid, at the audit's diagnostic
        # precision (dps 80; at dps 50 the same family
        # additionally trips the reality band from
        # y ~ 30 -- see the precision-grid test below)
        from stress_audit import spectrum
        mp.dps = 80
        for y in (0, 5, 10, 15, 20, 25, 30):
            mg = spectrum.margins_mp(_boosted_that(y))
            self.assertEqual(mg['classification'],
                             'TYPE_I', f'y={y}')
            # invariant to the conditioning scale
            # (~4e-12 at dps 80; the auditor's "exact"
            # was at printed precision -- the margins
            # are NOT bit-exact under boost, and this
            # test does not pretend otherwise)
            for got, want in zip(
                    (mg['nec'], mg['wec'], mg['sec'],
                     mg['dec']), (5, 4, 5, 1)):
                self.assertLess(
                    abs(got - want), mp.mpf('1e-9'),
                    f'y={y}')
        mp.dps = 50

    def test_tp004a_rapidity_40_never_bare_false(self):
        from stress_audit import spectrum
        mp.dps = 80
        mg = spectrum.margins_mp(_boosted_that(40))
        self.assertIsNot(mg['typeI'], False)
        if mg['typeI']:
            for got, want in zip(
                    (mg['nec'], mg['wec'], mg['sec'],
                     mg['dec']), (5, 4, 5, 1)):
                self.assertLess(abs(got - want),
                                mp.mpf('1e-9'))
        else:
            self.assertIsNone(mg['typeI'])
            self.assertEqual(mg['classification'],
                             'INDETERMINATE')
        mp.dps = 50

    def test_tp004_precision_grid_never_wrong(self):
        # across precisions the boosted family must
        # return the exact margins or INDETERMINATE --
        # never a decisive wrong answer (v0.1.0 at
        # dps 50 returned complex_pair at y=30/40 and
        # no_unique_timelike at y=35; an early repair
        # draft returned margins of 1.23e5 at dps 50 /
        # y=35 before the precision cross-check)
        from stress_audit import spectrum
        for dps in (30, 50):
            mp.dps = dps
            for y in (20, 30, 35, 40):
                mg = spectrum.margins_mp(_boosted_that(y))
                if mg['typeI']:
                    for got, want in zip(
                            (mg['nec'], mg['wec'],
                             mg['sec'], mg['dec']),
                            (5, 4, 5, 1)):
                        self.assertLess(
                            abs(got - want),
                            mp.mpf('1e-6'),
                            f'dps={dps} y={y}')
                else:
                    self.assertIsNone(
                        mg['typeI'],
                        f'dps={dps} y={y}: {mg}')
                    self.assertEqual(
                        mg['classification'],
                        'INDETERMINATE')
        mp.dps = 50

    def test_tp004_three_state_distinction(self):
        from stress_audit import spectrum
        mp.dps = 50
        # genuinely non-Type-I: the flux tensor with a
        # complex eigenpair (also in the v0.1.0 suite)
        flux = mp.matrix([[0, 1, 0, 0], [1, 0, 0, 0],
                          [0, 0, 0, 0], [0, 0, 0, 0]])
        bad = spectrum.classify_mp(flux)
        self.assertIs(bad['typeI'], False)
        self.assertEqual(bad['classification'],
                         'NOT_TYPE_I')
        # undecidable at dps 80: y = 60 boost, eta-norm
        # ~ -2e-120 inside the decidability band
        mp.dps = 80
        und = spectrum.classify_mp(_boosted_that(60))
        self.assertIsNone(und['typeI'])
        self.assertEqual(und['classification'],
                         'INDETERMINATE')
        self.assertGreaterEqual(und['n_undecidable'], 1)
        # and the y = 40 tensor that is decidable at
        # dps 80 is undecidable at dps 30: three states
        # across precisions
        mp.dps = 30
        und30 = spectrum.classify_mp(_boosted_that(40))
        self.assertIsNone(und30['typeI'])
        self.assertEqual(und30['classification'],
                         'INDETERMINATE')
        mp.dps = 50

    def test_tp004b_degeneracy_sweep(self):
        from stress_audit import spectrum
        # timelike eigenvalue -2, a spatial eigenvalue
        # -2 + eps approaching it; NEC margin is
        # exactly eps.  Classification must stay Type I
        # and the margin must track eps, at gaps down
        # to 1e-70 (dps 100 so the gap is resolvable).
        mp.dps = 100
        for eps in ('1e-10', '1e-30', '1e-70'):
            e = mp.mpf(eps)
            That = mp.diag([mp.mpf(2), -2 + e,
                            mp.mpf(1), mp.mpf(3)])
            mg = spectrum.margins_mp(That)
            self.assertEqual(mg['classification'],
                             'TYPE_I', f'eps={eps}')
            self.assertLess(abs(mg['nec'] - e), e / 10)
        mp.dps = 50


class TestCrossInstrumentConsistency(unittest.TestCase):
    """Council item (A): the same tensor through the
    relevant instruments must agree -- margins_mp vs
    classify_mp on classification, and margins_f64 vs
    margins_to_floats(margins_mp) on float-representable
    values."""

    def test_classification_agreement(self):
        from stress_audit import spectrum
        mp.dps = 50
        cases = [
            mp.diag([mp.mpf('0.5'), mp.mpf('0.1'),
                     mp.mpf('0.1'), mp.mpf('0.1')]),
            mp.matrix([[0, 1, 0, 0], [1, 0, 0, 0],
                       [0, 0, 0, 0], [0, 0, 0, 0]]),
            _boosted_that(20),
            _boosted_that(60),
        ]
        for That in cases:
            mg = spectrum.margins_mp(That)
            cl = spectrum.classify_mp(That)
            self.assertEqual(mg['classification'],
                             cl['classification'])
            self.assertEqual(mg['typeI'], cl['typeI'])

    def test_f64_agrees_with_mp_on_float_scale(self):
        from stress_audit import spectrum
        import numpy as np
        mp.dps = 50
        That_mp = mp.diag([mp.mpf('0.5'), mp.mpf('0.1'),
                           mp.mpf('0.2'), mp.mpf('-0.05')])
        mg_mp = spectrum.margins_to_floats(
            spectrum.margins_mp(That_mp))
        mg_f = spectrum.margins_f64(
            np.diag([0.5, 0.1, 0.2, -0.05]))
        for k in spectrum.EC_KEYS:
            self.assertAlmostEqual(mg_mp[k],
                                   float(mg_f[k]),
                                   places=12)
