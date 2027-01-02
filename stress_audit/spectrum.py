"""Hawking-Ellis spectrum reads: Type-I classification and
energy-condition margins from a stress-energy tensor given
in an orthonormal frame.

Conventions: ``That`` is the stress-energy tensor in an
orthonormal frame with signature (-, +, +, +), so the mixed
tensor's representative is ``M = eta * That`` (first row
negated).  A point is Type I iff M's eigenvalues are all
real and exactly one eigenvector is timelike (eta-norm < 0).
For a Type-I point, with rho = -(timelike eigenvalue) and
p_i the three spatial eigenvalues:

    NEC margin  = min_i (rho + p_i)
    WEC margin  = min(rho, NEC)
    SEC margin  = min(NEC, rho + sum_i p_i)
    DEC margin  = min(rho, rho - max_i |p_i|)

A margin >= 0 means the corresponding energy condition
holds at the point; the minimum margin over the four is the
point's deciding distance from violation.

Precision contract (v0.2.0, TP-001): margins_mp returns
mpmath values END TO END -- rho, p_all and the four
margins are mpf, never float.  v0.1.0 converted them to
float64 at return, which destroyed the sign of any
margin below ~1e-308 (a true NEC margin of -1e-4000
came back as exactly 0.0, indistinguishable from a
passing zero).  The only sanctioned float boundary is
margins_to_floats(), an explicit lossy presentation
helper; nothing on the audit path uses it.

Provenance: the mpmath read is phase 906's
``margins_mp_from_that`` (the programme's validated spectral
formulas); the strict eigenvalue classifier is phase 993's
``classify_from_that``; the float64 read is gate-6's
``wa.margins_from_that`` (an independent implementation,
cross-validated against the mp read in phase 998 stage 0,
max abs diff 8.5e-15).  The D3 read is phase 944's
``cubic_disc_mp`` / ``block_of_mp``: for the (t, radial,
in-plane) 3x3 block of That (first row negated), the cubic
discriminant of its characteristic polynomial, normalised
by s^4 with s the block's largest entry -- a frame-adapted
companion statistic, positive when the block's eigenvalues
are three distinct reals.
"""

import numpy as np

__all__ = ['margins_mp', 'classify_mp', 'margins_f64',
           'margins_to_floats',
           'block_of_mp', 'cubic_disc_mp', 'd3n_mp',
           'EC_KEYS']

EC_KEYS = ('nec', 'wec', 'sec', 'dec')


def margins_mp(That_mp):
    """EC margins in mpmath from an mp That (4x4 mp matrix).
    Returns a dict with typeI flag; when Type I, also rho,
    p_all and the four margins AS MPF (v0.2.0: v0.1.0
    returned floats, destroying sub-float64 signs --
    TP-001; use margins_to_floats only at a presentation
    boundary).  When not Type I, a 'reason'
    ('complex_pair' or 'no_unique_timelike') and
    im_over_scale.  Provenance: p906_lib."""
    from mpmath import mp
    M = mp.matrix(4, 4)
    for i in range(4):
        for j in range(4):
            M[i, j] = -That_mp[i, j] if i == 0 \
                else That_mp[i, j]
    evals, ER = mp.eig(M)
    scale = max(abs(e) for e in evals)
    scale = max(scale, mp.mpf('1e-300'))
    tol = scale * mp.mpf('1e-30')
    im_max = max(abs(mp.im(e)) for e in evals)
    if im_max > tol:
        return {'typeI': False, 'reason': 'complex_pair',
                'im_over_scale': float(im_max / scale)}
    norms = []
    for k in range(4):
        v = [ER[i, k] for i in range(4)]
        norms.append(-abs(v[0]) ** 2
                     + sum(abs(v[i]) ** 2
                           for i in range(1, 4)))
    tl = [k for k in range(4) if norms[k] < -tol]
    if len(tl) != 1:
        return {'typeI': False,
                'reason': 'no_unique_timelike',
                'im_over_scale': float(im_max / scale)}
    k = tl[0]
    rho = -mp.re(evals[k])
    ps = [mp.re(evals[i]) for i in range(4) if i != k]
    nec = min(rho + p for p in ps)
    wec = min(rho, nec)
    sec = min(nec, rho + sum(ps))
    dec = min(rho, rho - max(abs(p) for p in ps))
    return {'typeI': True, 'rho': rho,
            'p_all': list(ps),
            'nec': nec, 'wec': wec,
            'sec': sec, 'dec': dec,
            'im_over_scale': float(im_max / scale)}


def margins_to_floats(res):
    """LOSSY presentation helper (v0.2.0, TP-001): a copy
    of a margins_mp result with rho, p_all, the four
    margins and (if present) min_margin converted to
    float64.  This conversion DESTROYS information:
    magnitudes below ~1e-308 collapse to +-0.0 and their
    sign is lost, so a violating margin can become a
    passing-looking zero.  Use only where a float is
    genuinely required for display or interchange, never
    for a decision."""
    out = dict(res)
    for key in ('rho', 'nec', 'wec', 'sec', 'dec',
                'min_margin'):
        if key in out and out[key] is not None:
            out[key] = float(out[key])
    if 'p_all' in out and out['p_all'] is not None:
        out['p_all'] = [float(p) for p in out['p_all']]
    return out


def classify_mp(That_mp):
    """Strict Type-I classification of an mp That: all
    eigenvalues real (im <= scale * 1e-30) and exactly one
    timelike eigenvector.  Provenance: p993_lib's
    classify_from_that (validated against classify_mp987
    in phase 993 stage 0)."""
    from mpmath import mp
    M = mp.matrix(4, 4)
    for i in range(4):
        for j in range(4):
            M[i, j] = (-That_mp[i, j] if i == 0
                       else That_mp[i, j])
    evals, ER = mp.eig(M)
    scale = max(abs(e) for e in evals)
    scale = max(scale, mp.mpf('1e-300'))
    tol = scale * mp.mpf('1e-30')
    im_max = max(abs(mp.im(e)) for e in evals)
    n_timelike = 0
    for k in range(4):
        v = [ER[i, k] for i in range(4)]
        nrm = -abs(v[0]) ** 2 + sum(
            abs(v[i]) ** 2 for i in range(1, 4))
        if nrm < -tol:
            n_timelike += 1
    return {'typeI': bool(im_max <= tol
                          and n_timelike == 1),
            'im_over_scale': float(im_max / scale),
            'n_timelike': int(n_timelike)}


def margins_f64(That):
    """float64 Hawking-Ellis margins, batched: That may be
    (4, 4) or (..., 4, 4).  Returns a dict of arrays (or
    scalars for a single point): rho, p (..., 3), typeI,
    nec, wec, sec, dec.  Non-Type-I points read NaN
    margins.  Provenance: gate-6 wa_auditor (independent
    second implementation)."""
    DTYPE = np.float64
    flat = np.asarray(That, dtype=DTYPE).reshape(-1, 4, 4)
    Np = flat.shape[0]
    M = flat.copy()
    M[:, 0, :] *= -1.0
    evals, evecs = np.linalg.eig(M)
    scale = np.maximum(np.max(np.abs(evals.real), axis=1),
                       1e-300)
    real_ok = np.max(np.abs(evals.imag), axis=1) \
        < 1e-8 * scale
    ev2 = np.abs(evecs) ** 2
    norms = -ev2[:, 0, :] + ev2[:, 1, :] \
        + ev2[:, 2, :] + ev2[:, 3, :]
    cand = norms < -1e-6
    typeI = real_ok & (cand.sum(axis=1) == 1)
    k_idx = np.argmax(cand, axis=1)
    ar = np.arange(Np)
    rho = np.where(typeI, -evals[ar, k_idx].real, np.nan)
    mask = np.ones((Np, 4), dtype=bool)
    mask[ar, k_idx] = False
    ps = np.where(typeI[:, None],
                  evals.real[mask].reshape(Np, 3), np.nan)
    with np.errstate(invalid='ignore'):
        nec = np.where(
            typeI, np.min(rho[:, None] + ps, axis=1),
            np.nan)
        wec = np.where(
            typeI,
            np.minimum(rho, np.min(rho[:, None] + ps,
                                   axis=1)), np.nan)
        sec = np.where(
            typeI,
            np.minimum(np.min(rho[:, None] + ps, axis=1),
                       rho + np.sum(ps, axis=1)), np.nan)
        dec = np.where(
            typeI,
            np.minimum(rho,
                       rho - np.max(np.abs(ps), axis=1)),
            np.nan)
    out = {'rho': rho, 'p': ps, 'typeI': typeI, 'nec': nec,
           'wec': wec, 'sec': sec, 'dec': dec}
    if np.asarray(That).shape == (4, 4):
        out = {k: (v[0] if k != 'p' else v[0])
               for k, v in out.items()}
    return out


def block_of_mp(That):
    """The (t, radial, in-plane) 3x3 block of an mp That:
    entries [0..2, 0..2] with the first row negated.
    Provenance: p944_lib."""
    from mpmath import mp
    M = mp.zeros(3, 3)
    for i in range(3):
        for j in range(3):
            M[i, j] = That[i, j]
    for j in range(3):
        M[0, j] = -M[0, j]
    return M


def cubic_disc_mp(M):
    """Cubic discriminant of a 3x3 mp matrix, from its
    characteristic-polynomial coefficients.
    Provenance: p944_lib."""
    from mpmath import mp
    t1 = M[0, 0] + M[1, 1] + M[2, 2]
    M2 = M * M
    t2 = M2[0, 0] + M2[1, 1] + M2[2, 2]
    det = mp.det(M)
    a = -t1
    b = (t1 * t1 - t2) / 2
    c = -det
    return (a * a * b * b - 4 * b ** 3 - 4 * a ** 3 * c
            - 27 * c * c + 18 * a * b * c)


def d3n_mp(That):
    """The normalised D3 read of an mp That: returns
    (d3n, s, vac) with s the largest |entry| of the 3x3
    block, vac True iff s == 0 (the block vanishes; d3n
    is then 0 by convention), else d3n = disc / s**4.
    Provenance: the point-read form of phases 986/987."""
    M = block_of_mp(That)
    s = max(abs(M[i, j]) for i in range(3)
            for j in range(3))
    vac = bool(s == 0)
    if vac:
        return 0.0, 0.0, True
    return float(cubic_disc_mp(M) / s ** 4), float(s), False
