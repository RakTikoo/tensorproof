"""Tests for tensorproof.  Run: python3 -m unittest
discover -s tests -v   (from the warp-library root)."""

import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from mpmath import mp

import tensorproof as sa
from tensorproof import (einstein, frames, frontend,
                          spectrum, tcov)

mp.dps = 50


def mp_mat(rows):
    return mp.matrix(rows)


class TestFrames(unittest.TestCase):

    def _adm_metric_f64(self, Phi=1.0, psi=0.3,
                        beta_vec=(0.2, 0.0, 0.0), alpha=1.1,
                        n=np.array([0.6, 0.8, 0.0])):
        gamma = Phi * (np.eye(3) + psi * np.outer(n, n))
        g = np.zeros((4, 4))
        g[0, 0] = -alpha ** 2 + beta_vec @ gamma @ beta_vec
        g[0, 1:] = g[1:, 0] = gamma @ beta_vec
        g[1:, 1:] = gamma
        return g

    def _adm_metric_mp(self, Phi, psi):
        # Built exactly in mp (decimal inputs), so the
        # frame algebra is tested at full mp precision.
        Phi = mp.mpf(Phi)
        psi = mp.mpf(psi)
        n = [mp.mpf('0.6'), mp.mpf('0.8'), mp.mpf(0)]
        beta_vec = [mp.mpf('0.2'), mp.mpf(0), mp.mpf(0)]
        alpha = mp.mpf('1.1')
        gamma = [[Phi * ((1 if i == j else 0)
                         + psi * n[i] * n[j])
                  for j in range(3)] for i in range(3)]
        bcov = [sum(gamma[i][j] * beta_vec[j]
                    for j in range(3)) for i in range(3)]
        g = mp.zeros(4, 4)
        g[0, 0] = -alpha ** 2 + sum(
            beta_vec[i] * bcov[i] for i in range(3))
        for i in range(3):
            g[0, i + 1] = g[i + 1, 0] = bcov[i]
            for j in range(3):
                g[i + 1, j + 1] = gamma[i][j]
        return g, n

    def test_true_frame_orthonormal_wrapped(self):
        # Phi != 1: only the true frame is fully orthonormal.
        gm, nm = self._adm_metric_mp('1.7', '0.4')
        F = frames.frame_mp_true(gm, nm)
        Ft_g_F = F.T * gm * F
        eta = mp.diag([-1, 1, 1, 1])
        err = max(abs(Ft_g_F[i, j] - eta[i, j])
                  for i in range(4) for j in range(4))
        self.assertLess(err, mp.mpf('1e-42'))

    def test_metric_frame_orthonormal_unwrapped(self):
        gm, nm = self._adm_metric_mp('1.0', '0.4')
        F = frames.frame_mp_metric(gm, nm)
        Ft_g_F = F.T * gm * F
        eta = mp.diag([-1, 1, 1, 1])
        err = max(abs(Ft_g_F[i, j] - eta[i, j])
                  for i in range(4) for j in range(4))
        self.assertLess(err, mp.mpf('1e-42'))

    def test_metric_frame_not_orthonormal_wrapped(self):
        # The I-993-1 fact: with Phi != 1 the metric frame's
        # tangential legs are off by Phi.
        gm, nm = self._adm_metric_mp('1.7', '0.4')
        F = frames.frame_mp_metric(gm, nm)
        Ft_g_F = F.T * gm * F
        self.assertAlmostEqual(float(Ft_g_F[2, 2]), 1.7,
                               places=12)
        self.assertAlmostEqual(float(Ft_g_F[1, 1]), 1.0,
                               places=12)

    def test_frame_true_f64(self):
        g = self._adm_metric_f64(Phi=1.0, psi=0.25)
        n = np.array([0.6, 0.8, 0.0])
        F, meta = frames.frame_true(g, n)
        err = np.max(np.abs(F.T @ g @ F
                            - np.diag([-1.0, 1, 1, 1])))
        self.assertLess(err, 1e-13)


    def test_check_frame_distinguishes(self):
        # On a Phi != 1 wrapped metric the metric frame
        # must FAIL the packaged orthonormality check and
        # the true frame must pass it (the council's
        # guard ask, folded in as frames.check_frame_mp).
        mp.dps = 50
        gm, nm = self._adm_metric_mp('1.4', '0.3')
        err_met = frames.check_frame_mp(
            frames.frame_mp_metric(gm, nm), gm, mp)
        err_true = frames.check_frame_mp(
            frames.frame_mp_true(gm, nm), gm, mp)
        self.assertGreater(err_met, mp.mpf('0.1'))
        self.assertLess(err_true, mp.mpf('1e-42'))


class TestSpectrum(unittest.TestCase):

    def test_perfect_fluid_mp(self):
        rho, p = mp.mpf('0.5'), mp.mpf('0.1')
        That = mp.diag([rho, p, p, p])
        mg = spectrum.margins_mp(That)
        self.assertTrue(mg['typeI'])
        self.assertAlmostEqual(mg['nec'], 0.6, places=40)
        self.assertAlmostEqual(mg['wec'], 0.5, places=40)
        self.assertAlmostEqual(mg['sec'], 0.6, places=40)
        self.assertAlmostEqual(mg['dec'], 0.4, places=40)

    def test_perfect_fluid_f64_matches_mp(self):
        That = np.diag([0.5, 0.1, 0.1, 0.1])
        mg = spectrum.margins_f64(That)
        self.assertTrue(mg['typeI'])
        self.assertAlmostEqual(float(mg['nec']), 0.6,
                               places=13)
        self.assertAlmostEqual(float(mg['dec']), 0.4,
                               places=13)

    def test_complex_pair_not_typeI(self):
        # A large flux leg: M = eta*That has a complex pair.
        That = mp.matrix([[0, 1, 0, 0], [1, 0, 0, 0],
                          [0, 0, 0, 0], [0, 0, 0, 0]])
        mg = spectrum.margins_mp(That)
        self.assertFalse(mg['typeI'])
        self.assertEqual(mg['reason'], 'complex_pair')
        cls = spectrum.classify_mp(That)
        self.assertFalse(cls['typeI'])
        self.assertGreater(cls['im_over_scale'], 0.1)

    def test_cubic_disc(self):
        # Block eigenvalues -2, 1, 3 -> disc = 9*25*4 = 900.
        That = mp.diag([2, 1, 3, 0])
        M = spectrum.block_of_mp(That)
        self.assertEqual(spectrum.cubic_disc_mp(M), 900)
        d3n, s, vac = spectrum.d3n_mp(That)
        self.assertFalse(vac)
        self.assertAlmostEqual(d3n, 900.0 / 81.0, places=30)

    def test_vacuum_block(self):
        d3n, s, vac = spectrum.d3n_mp(mp.zeros(4, 4))
        self.assertTrue(vac)
        self.assertEqual(d3n, 0.0)


def _flrw_arrays(a_of_t, t):
    """(g, dg, d2) for flat FLRW ds2 = -dt2 + a(t)^2 dx2
    at time t, derivatives from the supplied callable
    returning (a, adot, addot)."""
    a, ad, add = a_of_t(t)
    g = np.zeros((1, 4, 4))
    g[0] = np.diag([-1.0, a * a, a * a, a * a])
    dg = [np.zeros((1, 4, 4)) for _ in range(4)]
    for i in range(1, 4):
        dg[0][0, i, i] = 2 * a * ad
    d2 = [[np.zeros((1, 4, 4)) for _ in range(4)]
          for _ in range(4)]
    for i in range(1, 4):
        d2[0][0][0, i, i] = 2 * (ad * ad + a * add)
    return g, dg, d2


class TestEinstein(unittest.TestCase):

    def test_flrw_dust(self):
        # a = t^(2/3): rho = 1/(6 pi t^2), p = 0.
        t = 0.8
        a = lambda tt: (tt ** (2 / 3),
                        (2 / 3) * tt ** (-1 / 3),
                        -(2 / 9) * tt ** (-4 / 3))
        g, dg, d2 = _flrw_arrays(a, t)
        G, _ = einstein.einstein_td(g, dg, d2)
        rho = 1.0 / (6 * np.pi * t * t)
        # Covariant T_tt = +rho for a comoving observer
        # (T^t_t = -rho and g_tt = -1).
        self.assertAlmostEqual(G[0, 0, 0] / (8 * np.pi),
                               rho, places=13)
        for i in range(1, 4):
            self.assertAlmostEqual(G[0, i, i], 0.0,
                                   places=13)

    def test_flrw_de_sitter(self):
        H = 0.7
        a = lambda tt: (np.exp(H * tt), H * np.exp(H * tt),
                        H * H * np.exp(H * tt))
        g, dg, d2 = _flrw_arrays(a, 1.3)
        G, _ = einstein.einstein_td(g, dg, d2)
        # G^t_t = -3 H^2 -> G_tt = +3 H^2 (g_tt = -1);
        # G_ii = -3 H^2 a^2.
        self.assertAlmostEqual(G[0, 0, 0], 3 * H * H,
                               places=13)
        av = np.exp(H * 1.3)
        for i in range(1, 4):
            self.assertAlmostEqual(G[0, i, i],
                                   -3 * H * H * av * av,
                                   places=11)

    def test_schwarzschild_vacuum_sympy(self):
        sympy = __import__('sympy')
        t, r, th, ph = sympy.symbols('t r th ph')
        M = sympy.Integer(1)
        f = 1 - 2 * M / r
        coords = [t, r, th, ph]
        gsp = sympy.diag(-f, 1 / f, r ** 2,
                         r ** 2 * sympy.sin(th) ** 2)
        pt = {t: 0, r: 5, th: sympy.pi / 3, ph: 1}
        g = np.array(gsp.subs(pt).tolist(), dtype=float)
        dg = []
        for e in range(4):
            dg.append(np.array(
                gsp.diff(coords[e]).subs(pt).tolist(),
                dtype=float))
        d2 = [[np.array(
            gsp.diff(coords[e]).diff(coords[ff])
            .subs(pt).tolist(), dtype=float)
            for ff in range(4)] for e in range(4)]
        G, _ = einstein.einstein_td(
            g[None], [d[None] for d in dg],
            [[d2[e][f][None] for f in range(4)]
             for e in range(4)])
        self.assertLess(np.max(np.abs(G)), 1e-12)

    def test_einstein_mp_matches_td(self):
        # A manufactured time-dependent diagonal metric;
        # mp core at dps 50 vs f64 core.
        def vals(tt, xx):
            return (-(1 + 0.1 * tt * xx),
                    1 + 0.2 * np.sin(tt) * xx,
                    1 + 0.05 * tt * tt, 1.0)
        t0, x0 = 0.4, 0.9
        base = vals(t0, x0)
        g = np.diag(base)
        # analytic first/second derivs, t and x only
        dg = [np.zeros((4, 4)) for _ in range(4)]
        dg[0][0, 0] = -0.1 * x0
        dg[0][1, 1] = 0.2 * np.cos(t0) * x0
        dg[0][2, 2] = 0.1 * t0
        dg[1][0, 0] = -0.1 * t0
        dg[1][1, 1] = 0.2 * np.sin(t0)
        d2 = [[np.zeros((4, 4)) for _ in range(4)]
              for _ in range(4)]
        d2[0][0][1, 1] = -0.2 * np.sin(t0) * x0
        d2[0][0][2, 2] = 0.1
        d2[0][1][0, 0] = d2[1][0][0, 0] = -0.1
        d2[0][1][1, 1] = d2[1][0][1, 1] = \
            0.2 * np.cos(t0)
        G64, _ = einstein.einstein_td(
            g[None], [d[None] for d in dg],
            [[d2[e][f][None] for f in range(4)]
             for e in range(4)])
        gm = mp.matrix(g.tolist())
        dgm = [mp.matrix(d.tolist()) for d in dg]
        d2m = [[mp.matrix(d2[e][f].tolist())
                for f in range(4)] for e in range(4)]
        Gmp = einstein.einstein_mp(gm, dgm, d2m)
        err = max(abs(float(Gmp[i][j]) - G64[0, i, j])
                  for i in range(4) for j in range(4))
        self.assertLess(err, 1e-12)


ZERO = lambda r: (mp.mpf(0), mp.mpf(0), mp.mpf(0))  # noqa: E731


class TestTcov(unittest.TestCase):

    def test_minkowski(self):
        prof = {k: ZERO for k in tcov.PROFILE_KEYS}
        T, g, loc = tcov.tcov_mp(prof, 0.0, [1.0, 2.0, 3.0])
        err = max(abs(T[i, j]) for i in range(4)
                  for j in range(4))
        self.assertEqual(err, 0)

    def test_schwarzschild_vacuum(self):
        # Schwarzschild in this family: m = M constant AND
        # the lapse profile a = (1/2) ln(1 - 2M/r).
        # (Constant m with a = 0 is a different, non-vacuum
        # spacetime -- flat lapse over a Schwarzschild
        # spatial metric; the family separates the two.)
        M = mp.mpf(1)

        def a_jet(r):
            w = 1 - 2 * M / r
            a1 = (M / r ** 2) / w
            a2 = a1 * (-2 / r - (2 * M / r ** 2) / w)
            return mp.log(w) / 2, a1, a2

        prof = {'a': a_jet, 'S': ZERO, 'sigma': ZERO,
                'm': lambda r: (M, mp.mpf(0), mp.mpf(0))}
        T, g, loc = tcov.tcov_mp(prof, 0.0,
                                 [4.0, 1.0, 0.5])
        err = max(abs(T[i, j]) for i in range(4)
                  for j in range(4))
        self.assertLess(err, mp.mpf('1e-40'))
        r = mp.sqrt(mp.mpf('17.25'))
        self.assertAlmostEqual(
            float(g[0, 0]), float(-(1 - 2 * M / r)),
            places=45)

    def test_minkowski_point_read_vacuum(self):
        prof = {k: ZERO for k in tcov.PROFILE_KEYS}
        rec = tcov.point_read_mp(prof, 0.0, 6.0, 0.3)
        self.assertTrue(rec['vac'])
        self.assertEqual(rec['D3n'], 0.0)

    def test_shift_enters(self):
        # With S != 0 and beta != 0 the metric must carry
        # g_tx = -beta * S at theta = 0 (n = +x).
        prof = {'a': ZERO, 'm': ZERO, 'sigma': ZERO,
                'S': lambda r: (mp.mpf('0.3'), mp.mpf(0),
                                mp.mpf(0))}
        T, g, loc = tcov.tcov_mp(prof, 0.5, [2.0, 0.0, 0.0])
        self.assertAlmostEqual(float(g[0, 1]), -0.15,
                               places=45)


class TestCertificate(unittest.TestCase):

    def _read(self, mfun, dfun=None):
        def read(beta, r, theta):
            return {'min_margin': mfun(r, theta),
                    'D3n': 0.5 if dfun is None
                    else dfun(r, theta),
                    'vac': False}
        return read

    def test_gentle_field_certifies(self):
        read = self._read(lambda r, th: 1.0 + 0.1 * r)
        cert = sa.certificate.cell_certificate(
            read, 1.0, 0.0, 1.0, 0.0, 0.5)
        self.assertTrue(cert['certified'])
        self.assertAlmostEqual(
            cert['legs']['m']['sampled'], 1.0, places=12)

    def test_negative_sample_fails(self):
        read = self._read(lambda r, th: 0.1 - r)
        cert = sa.certificate.cell_certificate(
            read, 1.0, 0.0, 1.0, 0.0, 0.5)
        self.assertFalse(cert['certified'])

    def test_undefined_leg_fails(self):
        def read(beta, r, theta):
            return {'min_margin': None, 'D3n': 0.5,
                    'vac': False}
        cert = sa.certificate.cell_certificate(
            read, 1.0, 0.0, 1.0, 0.0, 0.5)
        self.assertFalse(cert['certified'])
        self.assertEqual(cert['legs']['m']['reason'],
                         'sample_undefined')


def _sch_g_mp(x):
    """Schwarzschild (M = 1, spherical) as an mp-valued
    metric callable for the front end."""
    t, r, th, ph = x
    f = 1 - 2 / r
    return [[-f, 0, 0, 0], [0, 1 / f, 0, 0],
            [0, 0, r ** 2, 0],
            [0, 0, 0, r ** 2 * mp.sin(th) ** 2]]


def _sch_derivs_sympy():
    """Analytic Schwarzschild derivative tensors at
    (0, 5, pi/3, 1) via sympy, as constant callables in
    the front end's [e][i][j] / [e][f][i][j] shapes."""
    sympy = __import__('sympy')
    t, r, th, ph = sympy.symbols('t r th ph')
    f = 1 - 2 / r
    coords = [t, r, th, ph]
    gsp = sympy.diag(-f, 1 / f, r ** 2,
                     r ** 2 * sympy.sin(th) ** 2)
    pt = {t: 0, r: 5, th: sympy.pi / 3, ph: 1}
    dg = np.zeros((4, 4, 4))
    d2 = np.zeros((4, 4, 4, 4))
    for e in range(4):
        dg[e] = np.array(
            gsp.diff(coords[e]).subs(pt).tolist(),
            dtype=float)
        for ff in range(4):
            d2[e][ff] = np.array(
                gsp.diff(coords[e]).diff(coords[ff])
                .subs(pt).tolist(), dtype=float)
    return (lambda x: dg), (lambda x: d2)


class TestFrontend(unittest.TestCase):

    X_SCH = [0.0, 5.0, float(mp.pi / 3), 1.0]

    def test_schwarzschild_supplied_vacuum(self):
        dg, ddg = _sch_derivs_sympy()
        res = frontend.audit_metric(_sch_g_mp, self.X_SCH,
                                    dg=dg, ddg=ddg)
        self.assertEqual(res['path'], 'supplied')
        self.assertIsNone(res['diff_error'])
        self.assertIsNone(res['diff_warning'])
        mx = max(abs(res['G'][i][j]) for i in range(4)
                 for j in range(4))
        self.assertLess(mx, 1e-10)
        self.assertTrue(res['typeI'])
        for v in res['margins'].values():
            self.assertLess(abs(v), 1e-10)

    def test_schwarzschild_differenced_bracketed(self):
        res = frontend.audit_metric(_sch_g_mp, self.X_SCH)
        self.assertEqual(res['path'], 'differenced')
        de = res['diff_error']
        self.assertTrue(de['within_tol'])
        self.assertIsNone(res['diff_warning'])
        mx = max(abs(res['G'][i][j]) for i in range(4)
                 for j in range(4))
        # The vacuum read's whole size is differencing
        # noise, and it must sit inside the reported
        # estimate (measured: 9e-33 vs 5.3e-31).
        self.assertLess(mx, max(de['dg'], de['d2']))
        self.assertLess(mx, 1e-28)
        for v in res['margins'].values():
            self.assertLess(abs(v), 1e-30)

    def test_flrw_dust_supplied_margins(self):
        t = 0.8
        a = lambda tt: (tt ** (2 / 3),  # noqa: E731
                        (2 / 3) * tt ** (-1 / 3),
                        -(2 / 9) * tt ** (-4 / 3))
        g, dg_a, d2_a = _flrw_arrays(a, t)
        dg = np.zeros((4, 4, 4))
        dg[0] = dg_a[0][0]
        d2 = np.zeros((4, 4, 4, 4))
        d2[0][0] = d2_a[0][0][0]
        res = frontend.audit_metric(
            lambda x: g[0], [t, 0.3, -0.2, 0.5],
            dg=lambda x: dg, ddg=lambda x: d2)
        rho = 1.0 / (6 * np.pi * t * t)
        self.assertTrue(res['typeI'])
        for v in res['margins'].values():
            self.assertAlmostEqual(v / rho, 1.0, places=9)
        self.assertAlmostEqual(res['min_margin'] / rho,
                               1.0, places=9)

    def test_flrw_dust_differenced_margins(self):
        def g_mp(x):
            a = mp.mpf(x[0]) ** (mp.mpf(2) / 3)
            return [[-1, 0, 0, 0], [0, a * a, 0, 0],
                    [0, 0, a * a, 0], [0, 0, 0, a * a]]
        res = frontend.audit_metric(
            g_mp, [mp.mpf('0.8'), mp.mpf('0.3'),
                   mp.mpf('-0.2'), mp.mpf('0.5')])
        rho = 1.0 / (6 * np.pi * 0.64)
        self.assertTrue(res['diff_error']['within_tol'])
        for v in res['margins'].values():
            self.assertAlmostEqual(v / rho, 1.0, places=9)

    def test_minkowski_gallery_vacuum(self):
        # Gallery entry 1: Minkowski in Cartesian
        # coordinates -- Einstein tensor zero, all four
        # margins zero.
        z = mp.mpf(0)
        res = frontend.audit_metric(
            lambda x: [[-1, z, z, z], [z, 1, z, z],
                       [z, z, 1, z], [z, z, z, 1]],
            [z, z, z, z],
            dg=lambda x: [[[z] * 4 for _ in range(4)]
                          for _ in range(4)],
            ddg=lambda x: [[[[z] * 4 for _ in range(4)]
                            for _ in range(4)]
                           for _ in range(4)])
        self.assertEqual(res['path'], 'supplied')
        mx = max(abs(res['G'][i][j]) for i in range(4)
                 for j in range(4))
        self.assertEqual(mx, 0)
        self.assertTrue(res['typeI'])
        for v in res['margins'].values():
            self.assertEqual(v, 0.0)

    def test_de_sitter_gallery_margins(self):
        # Gallery entry 2: de Sitter (H = 1, static
        # coordinates) at (0, 0.5, pi/3, 1) with
        # analytic derivatives supplied.  The
        # stress-energy is a vacuum-energy fluid with
        # rho = 3/(8 pi), p = -rho, so the front end's
        # margins must agree with spectrum's margins
        # for that perfect fluid to within 1e-12.
        z = mp.mpf(0)

        def g(x):
            t, r, th, ph = x
            f = 1 - r ** 2
            return [[-f, z, z, z], [z, 1 / f, z, z],
                    [z, z, r ** 2, z],
                    [z, z, z, r ** 2 * mp.sin(th) ** 2]]

        def dg(x):
            t, r, th, ph = x
            f = 1 - r ** 2
            d = [[[z] * 4 for _ in range(4)]
                 for _ in range(4)]
            d[1][0][0] = 2 * r
            d[1][1][1] = 2 * r / f ** 2
            d[1][2][2] = 2 * r
            d[1][3][3] = 2 * r * mp.sin(th) ** 2
            d[2][3][3] = (2 * r ** 2 * mp.sin(th)
                          * mp.cos(th))
            return d

        def ddg(x):
            t, r, th, ph = x
            f = 1 - r ** 2
            d2 = [[[[z] * 4 for _ in range(4)]
                   for _ in range(4)]
                  for _ in range(4)]
            d2[1][1][0][0] = 2
            d2[1][1][1][1] = (2 / f ** 2
                              + 8 * r ** 2 / f ** 3)
            d2[1][1][2][2] = 2
            d2[1][1][3][3] = 2 * mp.sin(th) ** 2
            d2[2][2][3][3] = (2 * r ** 2
                              * (mp.cos(th) ** 2
                                 - mp.sin(th) ** 2))
            v = 4 * r * mp.sin(th) * mp.cos(th)
            d2[1][2][3][3] = v
            d2[2][1][3][3] = v
            return d2

        res = frontend.audit_metric(
            g, [mp.mpf(0), mp.mpf('0.5'), mp.pi / 3,
                mp.mpf(1)], dg=dg, ddg=ddg)
        self.assertEqual(res['path'], 'supplied')
        self.assertTrue(res['typeI'])
        rho = 3 / (8 * mp.pi)
        analytic = spectrum.margins_mp(
            mp.diag([rho, -rho, -rho, -rho]))
        self.assertTrue(analytic['typeI'])
        for key in spectrum.EC_KEYS:
            self.assertLess(
                abs(res['margins'][key] - analytic[key]),
                1e-12, key)

    def test_one_sided_derivatives_raise(self):
        with self.assertRaises(ValueError):
            frontend.audit_metric(_sch_g_mp, self.X_SCH,
                                  dg=lambda x: None)
        with self.assertRaises(ValueError):
            frontend.audit_metric(_sch_g_mp, self.X_SCH,
                                  ddg=lambda x: None)

    def test_forced_tolerance_flags_not_raises(self):
        # An impossible tolerance must produce a flagged
        # verdict in the result, not an exception and not
        # a silent pass.
        res = frontend.audit_metric(_sch_g_mp, self.X_SCH,
                                    diff_tol='1e-40')
        self.assertFalse(res['diff_error']['within_tol'])
        self.assertIsNotNone(res['diff_warning'])
        self.assertTrue(res['typeI'])


class TestVerificationScripts(unittest.TestCase):
    VERIFICATION_DIR = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        'verification')
    BANKED = ('verify_tcov_banked.py', 'verify_frame_banked.py',
              'verify_certificate_banked.py')
    SELF_CONTAINED = ('verify_frontend.py', 'verify_einstein_banked.py')

    def _run(self, name, cwd, records_root=None):
        env = os.environ.copy()
        env.pop('STRESS_AUDIT_RECORDS_ROOT', None)
        env['PYTHONUTF8'] = '1'
        if records_root is not None:
            env['STRESS_AUDIT_RECORDS_ROOT'] = records_root
        return subprocess.run(
            [sys.executable, os.path.join(self.VERIFICATION_DIR, name)],
            cwd=cwd, env=env, capture_output=True, text=True,
            encoding='utf-8', errors='replace', timeout=120)

    def test_scripts_have_no_author_absolute_paths(self):
        for name in sorted(os.listdir(self.VERIFICATION_DIR)):
            if not name.endswith('.py'):
                continue
            with open(os.path.join(self.VERIFICATION_DIR, name),
                      encoding='utf-8') as f:
                self.assertNotIn('/home/hatch', f.read(), name)

    def test_banked_scripts_skip_cleanly_without_records(self):
        with tempfile.TemporaryDirectory() as cwd:
            for name in self.BANKED:
                for records_root in (None,
                                     os.path.join(cwd, 'absent-records')):
                    res = self._run(name, cwd, records_root)
                    self.assertEqual(res.returncode, 0,
                                     (name, res.stderr))
                    self.assertIn('skipped', res.stdout.lower(), name)
                    self.assertNotIn('Traceback',
                                     res.stdout + res.stderr)

    def test_self_contained_scripts_run_outside_repo_root(self):
        with tempfile.TemporaryDirectory() as cwd:
            for name in self.SELF_CONTAINED:
                res = self._run(name, cwd)
                self.assertEqual(res.returncode, 0,
                                 (name, res.stderr))
                self.assertNotIn('Traceback',
                                 res.stdout + res.stderr)


if __name__ == '__main__':
    unittest.main()
