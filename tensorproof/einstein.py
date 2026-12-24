"""The Einstein tensor from a metric and its first and
second derivative tensors -- no finite differencing, no
ansatz.

``einstein_td`` (float64, batched over points) takes

    g  : (..., 4, 4)          the metric
    dg : list of 4 arrays (..., 4, 4), dg[e] = d_e g
    d2 : 4x4 nested lists, d2[e][f] = d_e d_f g

and returns ``(G, g)`` with G the Einstein tensor at every
point.  ALL derivative directions e = 0..3 are completed,
so the metric may be time-dependent.  (The stationary
specialisation -- dginv[0] = 0 and dGamma summed over
spatial e only -- is exact for stationary metrics and
silently wrong otherwise; this core exists because the
programme's standing route had exactly that defect.
Provenance: phase 1003's ``einstein_td``, which completes
phase 944's stationary algebra for e = 0..3 with the
steady algebra otherwise verbatim.  Validated in phase
1003 stage 1 against sympy on a manufactured
time-dependent metric (max rel dev 7.6e-16), on FLRW
(max rel err 1.4e-17), and by exact static reduction
(max rel dG 0.0).)

``einstein_mp`` is the same computation for ONE point in
mpmath arithmetic: g, dg[e], d2[e][f] are mp matrices;
returns G as a 4x4 nested list of mpf.  Use it to audit
the float64 core at points where float64 is not trusted.
Provenance: phase 1003's ``einstein_mp``.
"""

import numpy as np

__all__ = ['einstein_td', 'einstein_mp']

DTYPE = np.float64


def einstein_td(g, dg, d2):
    g = np.asarray(g, dtype=DTYPE)
    ginv = np.linalg.inv(g)
    dginv = [np.zeros_like(g) for _ in range(4)]
    for e in range(4):
        dginv[e] = -np.einsum('...ad,...de,...eb->...ab',
                              ginv, dg[e], ginv)
    Gamma = np.zeros(g.shape[:1] + (4, 4, 4),
                     dtype=DTYPE)
    for a in range(4):
        for b in range(4):
            for c in range(4):
                term = np.stack(
                    [dg[b][..., d, c] + dg[c][..., d, b]
                     - dg[d][..., b, c] for d in range(4)],
                    axis=-1)
                Gamma[..., a, b, c] = 0.5 * np.einsum(
                    '...d,...d->...', ginv[..., a, :], term)
    dGamma = [np.zeros_like(Gamma) for _ in range(4)]
    for e in range(4):
        for a in range(4):
            for b in range(4):
                for c in range(4):
                    t1 = np.stack(
                        [dg[b][..., d, c] + dg[c][..., d, b]
                         - dg[d][..., b, c]
                         for d in range(4)], axis=-1)
                    dt = np.stack(
                        [d2[e][b][..., d, c]
                         + d2[e][c][..., d, b]
                         - d2[e][d][..., b, c]
                         for d in range(4)], axis=-1)
                    dGamma[e][..., a, b, c] = 0.5 * (
                        np.einsum('...d,...d->...',
                                  dginv[e][..., a, :], t1)
                        + np.einsum('...d,...d->...',
                                    ginv[..., a, :], dt))
    Ricci = np.zeros(g.shape[:1] + (4, 4), dtype=DTYPE)
    for b_ in range(4):
        for d_ in range(4):
            v = np.zeros(g.shape[:1], dtype=DTYPE)
            for a in range(4):
                v += dGamma[a][..., a, b_, d_]
                v -= dGamma[d_][..., a, b_, a]
                for e in range(4):
                    v += Gamma[..., a, a, e] \
                        * Gamma[..., e, b_, d_]
                    v -= Gamma[..., a, d_, e] \
                        * Gamma[..., e, b_, a]
            Ricci[..., b_, d_] = v
    R = np.einsum('...ab,...ab->...', ginv, Ricci)
    G = Ricci - 0.5 * R[..., None, None] * g
    return G, g


def einstein_mp(g, dg, d2):
    """Einstein tensor of ONE point in mpmath arithmetic.
    g, dg[e], d2[e][f] are mp matrices (4x4).  Returns G
    as a 4x4 nested list of mpf."""
    from mpmath import mp
    gi = g ** -1
    dgi = [-(gi * dg[e] * gi) for e in range(4)]
    Z = mp.mpf(0)
    Gam = [[[Z] * 4 for _ in range(4)]
           for _ in range(4)]
    for a in range(4):
        for b in range(4):
            for c in range(4):
                s = Z
                for d in range(4):
                    s += gi[a, d] * (
                        dg[b][d, c] + dg[c][d, b]
                        - dg[d][b, c])
                Gam[a][b][c] = s / 2
    dGam = [[[[Z] * 4 for _ in range(4)]
             for _ in range(4)] for _ in range(4)]
    for e in range(4):
        for a in range(4):
            for b in range(4):
                for c in range(4):
                    s = Z
                    for d in range(4):
                        s += dgi[e][a, d] * (
                            dg[b][d, c] + dg[c][d, b]
                            - dg[d][b, c]) \
                            + gi[a, d] * (
                            d2[e][b][d, c]
                            + d2[e][c][d, b]
                            - d2[e][d][b, c])
                    dGam[e][a][b][c] = s / 2
    Ric = [[Z] * 4 for _ in range(4)]
    for b in range(4):
        for d in range(4):
            s = Z
            for a in range(4):
                s += dGam[a][a][b][d] - dGam[d][a][b][a]
                for e in range(4):
                    s += Gam[a][a][e] * Gam[e][b][d] \
                        - Gam[a][d][e] * Gam[e][b][a]
            Ric[b][d] = s
    R = sum(gi[i, j] * Ric[i][j]
            for i in range(4) for j in range(4))
    return [[Ric[i][j] - R * g[i, j] / 2
             for j in range(4)] for i in range(4)]
