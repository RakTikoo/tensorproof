"""Arbitrary-precision stress-energy tensor for the
radial-profile metric family

    g_tt = -Phi * E,          E = exp(2 a(r)),
    g_tx = -Phi * beta * S(r)   (shift along +x),
    g_ij = Phi * (delta_ij + psi n_i n_j),
    psi  = 1 / (1 - 2 m(r) / r) - 1,
    Phi  = exp(2 sigma(r)),

with n = x / r, evaluated at one point x.  The four radial
profiles a, m, S, sigma are supplied as *jets*: callables
taking an mpf radius and returning (value, first, second)
radial derivatives as mpf.  All algebra is mpmath at the
caller's working precision (the programme's deciding reads
use mp.dps = 50).  Tcov = G / (8 pi) is returned with the
metric g and local data (r, n, B, E, sigma jets).

Provenance: phase 987's ``_tcov_mp987`` / ``that_mp987``,
the programme's "sound route": a mechanical transcription
of the 980/962 lineage with EXACTLY ONE algebraic
correction, registered in phase 987's registration -- the
frame-tensor derivative takes the whole-numerator form

    dT[a][i][j] = (delta_ai n_j + delta_aj n_i
                   - 2 n_a T_ij) / r,

where the lineage divided only the last two terms by r
(the first term escaping the 1/r).  The bug is live
wherever psi or psi' is appreciable and exactly invisible
where both vanish; phase 987 stage 0 measured the
convicted route reading -9.3e-4 where the sound route
(and two independent routes) read +2.4e-4.

``that_mp`` returns T in the radial adapted frame of the
987 route (radial leg n / sqrt(B) with B = 1/(1 - 2m/r)).
That frame is orthonormal in the UNWRAPPED metric; at
points where sigma != 0 the deciding frame is the true
frame of stress_audit.frames (see frame_mp_true and
incident I-993-1).  ``point_read_mp`` therefore defaults
to the true frame; frame='radial' reproduces the 987
banked form.
"""

import numpy as np

from . import frames as _frames
from . import spectrum as _spectrum

__all__ = ['tcov_mp', 'that_mp', 'point_read_mp',
           'poly_jets', 'PROFILE_KEYS']

PROFILE_KEYS = ('a', 'm', 'S', 'sigma')


def poly_jets(coeffs):
    """Jet callable for a polynomial profile: coeffs are
    the coefficients of r^0, r^1, ... (floats or strings);
    the returned callable maps an mpf radius to
    (value, d1, d2) as mpf."""
    from mpmath import mp

    def jet(r):
        v = mp.mpf(0)
        d1 = mp.mpf(0)
        d2 = mp.mpf(0)
        for k, c in enumerate(coeffs):
            c = mp.mpf(c)
            v += c * r ** k
            if k >= 1:
                d1 += k * c * r ** (k - 1)
            if k >= 2:
                d2 += k * (k - 1) * c * r ** (k - 2)
        return v, d1, d2

    return jet


def _jets(profiles, r):
    out = {}
    for k in PROFILE_KEYS:
        v, d1, d2 = profiles[k](r)
        out[k] = (v, d1, d2)
    return out


def tcov_mp(profiles, beta, pt):
    """(Tcov, g, loc) at point pt (3-sequence of floats)
    for shift parameter beta.  mpmath at the caller's
    mp.dps.  Provenance: p987_lib._tcov_mp987."""
    from mpmath import mp
    pt = [mp.mpf(float(v)) for v in pt]
    r = mp.sqrt(sum(v * v for v in pt))
    n = [v / r for v in pt]
    J = _jets(profiles, r)
    av, a1, a2 = J['a']
    mv, m1, m2 = J['m']
    sv, s1, s2 = J['S']
    gv, g1, g2 = J['sigma']
    beta = mp.mpf(float(beta))
    E = mp.exp(2 * av)
    E1 = 2 * a1 * E
    E2 = (2 * a2 + 4 * a1 ** 2) * E
    u = 2 * mv / r
    u1 = 2 * m1 / r - 2 * mv / r ** 2
    u2 = 2 * m2 / r - 4 * m1 / r ** 2 \
        + 4 * mv / r ** 3
    B = 1 / (1 - u)
    B1 = B ** 2 * u1
    B2 = 2 * B ** 3 * u1 ** 2 + B ** 2 * u2
    psi, psi1, psi2 = B - 1, B1, B2
    sh, sh1, sh2 = -beta * sv, -beta * s1, -beta * s2

    def d1s(p1, a):
        return p1 * n[a]

    def d2s(p1, p2, a, b):
        dab = mp.mpf(1) if a == b else mp.mpf(0)
        return p2 * n[a] * n[b] + (p1 / r) * (dab
                                             - n[a]
                                             * n[b])

    T = [[n[i] * n[j] for j in range(3)]
         for i in range(3)]
    # THE SOUND dT: whole numerator over r (phase 987's
    # registered correction; see module docstring).
    dT = [[[( (mp.mpf(1) if a == i else mp.mpf(0)) * n[j]
              + (mp.mpf(1) if a == j else mp.mpf(0)) * n[i]
              - 2 * n[a] * T[i][j]) / r
            for j in range(3)] for i in range(3)]
          for a in range(3)]
    dn = [[((mp.mpf(1) if b == i else mp.mpf(0))
            - n[b] * n[i]) / r
           for i in range(3)] for b in range(3)]
    dT2 = [[[[mp.mpf(0)] * 3 for _ in range(3)]
            for _ in range(3)] for _ in range(3)]
    for a in range(3):
        for b in range(3):
            for i in range(3):
                for j in range(3):
                    dU = ((mp.mpf(1) if a == i
                           else mp.mpf(0))
                          * dn[b][j]
                          + (mp.mpf(1) if a == j
                             else mp.mpf(0))
                          * dn[b][i]
                          - 2 * dn[b][a] * T[i][j]
                          - 2 * n[a] * dT[b][i][j])
                    dT2[b][a][i][j] = dU / r \
                        - n[b] * dT[a][i][j] / r
    g = mp.zeros(4, 4)
    g[0, 0] = -E
    g[0, 1] = g[1, 0] = sh
    for i in range(3):
        for j in range(3):
            g[i + 1, j + 1] = (mp.mpf(1) if i == j
                               else mp.mpf(0)) \
                + psi * T[i][j]
    dg = [mp.zeros(4, 4) for _ in range(4)]
    d2 = [[mp.zeros(4, 4) for _ in range(4)]
          for _ in range(4)]
    for a in range(3):
        dg[a + 1][0, 0] = -d1s(E1, a)
        dg[a + 1][0, 1] = dg[a + 1][1, 0] = d1s(sh1,
                                                a)
        for b in range(3):
            d2[a + 1][b + 1][0, 0] = -d2s(E1, E2,
                                          a, b)
            d2[a + 1][b + 1][0, 1] = d2s(sh1, sh2,
                                         a, b)
            d2[a + 1][b + 1][1, 0] = d2s(sh1, sh2,
                                         a, b)
        for i in range(3):
            for j in range(3):
                dg[a + 1][i + 1, j + 1] = psi1 \
                    * n[a] * T[i][j] \
                    + psi * dT[a][i][j]
                for b in range(3):
                    d2[a + 1][b + 1][i + 1, j + 1] \
                        = (psi2 * n[b] * n[a]
                           * T[i][j]
                           + psi1 * dn[b][a]
                           * T[i][j]
                           + psi1 * n[a]
                           * dT[b][i][j]
                           + psi1 * n[b]
                           * dT[a][i][j]
                           + psi * dT2[b][a][i][j])
    if gv != 0 or g1 != 0 or g2 != 0:
        Phi = mp.exp(2 * gv)
        D1 = [mp.mpf(0)] + [g1 * n[a]
                            for a in range(3)]

        def Hf(mu, nu):
            if mu == 0 or nu == 0:
                return mp.mpf(0)
            dab = mp.mpf(1) if mu == nu \
                else mp.mpf(0)
            return g2 * n[mu - 1] * n[nu - 1] \
                + (g1 / r) * (dab
                              - n[mu - 1]
                              * n[nu - 1])
        gE = Phi * g
        dgE = [Phi * (dg[mu] + 2 * D1[mu] * g)
               for mu in range(4)]
        d2E = [[Phi * (d2[mu][nu]
                       + 2 * D1[mu] * dg[nu]
                       + 2 * D1[nu] * dg[mu]
                       + (2 * Hf(mu, nu)
                          + 4 * D1[mu] * D1[nu]) * g)
                for nu in range(4)] for mu in range(4)]
        g, dg, d2 = gE, dgE, d2E
    ginv = g ** -1
    dginv = [mp.zeros(4, 4) for _ in range(4)]
    for e in range(1, 4):
        dginv[e] = -ginv * dg[e] * ginv
    Gamma = [[[mp.mpf(0)] * 4 for _ in range(4)]
             for _ in range(4)]
    for a in range(4):
        for b in range(4):
            for c in range(4):
                s = mp.mpf(0)
                for d in range(4):
                    s += ginv[a, d] * (dg[b][d, c]
                                       + dg[c][d, b]
                                       - dg[d][b, c])
                Gamma[a][b][c] = s / 2
    dGamma = [[[[mp.mpf(0)] * 4 for _ in range(4)]
               for _ in range(4)] for _ in range(4)]
    for e in range(1, 4):
        for a in range(4):
            for b in range(4):
                for c in range(4):
                    s = mp.mpf(0)
                    for d in range(4):
                        s += dginv[e][a, d] * (
                            dg[b][d, c]
                            + dg[c][d, b]
                            - dg[d][b, c])
                        s += ginv[a, d] * (
                            d2[e][b][d, c]
                            + d2[e][c][d, b]
                            - d2[e][d][b, c])
                    dGamma[e][a][b][c] = s / 2
    Ricci = mp.zeros(4, 4)
    for b_ in range(4):
        for d_ in range(4):
            v = mp.mpf(0)
            for a in range(4):
                v += dGamma[a][a][b_][d_]
                v -= dGamma[d_][a][b_][a]
                for e in range(4):
                    v += Gamma[a][a][e] \
                        * Gamma[e][b_][d_]
                    v -= Gamma[a][d_][e] \
                        * Gamma[e][b_][a]
            Ricci[b_, d_] = v
    R = mp.mpf(0)
    for i in range(4):
        for j in range(4):
            R += ginv[i, j] * Ricci[i, j]
    G = Ricci - (R / 2) * g
    Tcov = G / (8 * mp.pi)
    return Tcov, g, {'r': r, 'n': n, 'B': B, 'E': E,
                     'sigma': gv, 'sigma1': g1,
                     'sigma2': g2}


def that_mp(profiles, beta, pt):
    """(That, loc) in the 987 radial adapted frame.
    Provenance: p987_lib.that_mp987.  See the module
    docstring on when this frame is and is not the
    deciding frame."""
    from mpmath import mp
    Tcov, g, loc = tcov_mp(profiles, beta, pt)
    n = loc['n']
    B = loc['B']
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
    F = mp.zeros(4, 4)
    F[0, 0] = 1 / alpha
    for i in range(3):
        F[i + 1, 0] = -beta_up[i] / alpha
    sqB = mp.sqrt(B)
    for i in range(3):
        F[i + 1, 1] = n[i] / sqB
    eins, eout = _frames._tangential_mp(n)
    for i in range(3):
        F[i + 1, 2] = eins[i]
        F[i + 1, 3] = eout[i]
    That = F.T * Tcov * F
    That = (That + That.T) / 2
    loc['alpha'] = alpha
    return That, loc


def point_read_mp(profiles, beta, r, theta,
                  frame='true'):
    """One deciding point read at (beta, r, theta):
    the point is r*(cos theta, sin theta, 0) (theta from
    the +x shift axis; any azimuth about x is equivalent
    by axisymmetry).  Returns {typeI, min_margin,
    margins, D3n, s, vac} with min_margin / margins as
    mpf since v0.2.0 (TP-001; v0.1.0 floated them).
    frame='true' (default) reads in the fully
    g-orthonormal frame of frames.py;
    frame='radial' reproduces the 987 banked form.
    Set mp.dps before calling (deciding reads: 50)."""
    pt = [float(r) * np.cos(theta),
          float(r) * np.sin(theta), 0.0]
    if frame == 'radial':
        That, _loc = that_mp(profiles, beta, pt)
    elif frame == 'true':
        from mpmath import mp
        Tcov, g, loc = tcov_mp(profiles, beta, pt)
        F = _frames.frame_mp_true(g, loc['n'])
        That = F.T * Tcov * F
        That = (That + That.T) / 2
    else:
        raise ValueError(f'unknown frame {frame!r}')
    mg = _spectrum.margins_mp(That)
    d3n, s, vac = _spectrum.d3n_mp(That)
    if mg.get('typeI'):
        margins = {kk: mg[kk]
                   for kk in _spectrum.EC_KEYS}
        min_margin = min(margins.values())
    else:
        margins = None
        min_margin = None
    return {'typeI': bool(mg.get('typeI')),
            'classification': mg.get('classification'),
            'min_margin': min_margin,
            'margins': margins,
            'D3n': float(d3n),
            's': float(s),
            'vac': vac}
