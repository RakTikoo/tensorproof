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

SEC convention (documented under TP-004): the SEC margin
reported here is the minimum slack across ALL the SEC
inequalities -- min(min_i (rho + p_i), rho + sum_i p_i) --
not the single combination rho + sum_i p_i.  For the
audit's rest tensor (rho = 4, p = (1, 2, 3)) the reported
SEC margin is 5, where rho + sum p alone would give 10.

Classification outcomes (v0.2.0, TP-004) are THREE-state.
``typeI`` is True, False, or None, and every result
carries a ``classification`` field: 'TYPE_I',
'NOT_TYPE_I', or 'INDETERMINATE'.  The None /
INDETERMINATE state is structurally distinct from a
physical non-Type-I result (different field values, not
a flag on the same shape): it means the classification
could not be DECIDED at the working precision -- the
timelike eigenvector's eta-norm fell inside the
decidability band, the spectrum's reality fell inside
its band (a boosted matrix's entries can dwarf its
eigenvalues until the eigensolver manufactures a
spurious complex pair), or the eigensolve residual was
too large.  v0.1.0 returned a bare False
in the first of those cases: under a Lorentz boost the
Euclidean-normalised timelike eigenvector's eta-norm
shrinks like exp(-2y), and v0.1.0's fixed tolerance
(scale * 1e-30) misread it as "no timelike eigenvector"
from rapidity ~35 up.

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


def _classify_once(That_mp):
    """One classification pass at the current working
    precision (see _classify_core for the contract)."""
    """The shared classification core for margins_mp and
    classify_mp (v0.2.0, TP-004).  Returns a dict with
    typeI in {True, False, None}, classification in
    {'TYPE_I', 'NOT_TYPE_I', 'INDETERMINATE'}, reason,
    im_over_scale, n_timelike (decidably timelike
    eigenvectors), n_undecidable, and -- when Type I --
    rho and p_all.

    Decidability: mp.eig returns Euclidean-normalised
    eigenvectors, so a timelike eigenvector's eta-norm
    is its (sign-invariant) true norm divided by the
    squared Euclidean norm of the unnormalised vector:
    under a boost of rapidity y it shrinks like
    exp(-2y) while its SIGN is unchanged.  A fixed
    absolute tolerance therefore misclassifies boosted
    tensors (the TP-004 mechanism).  Here an eta-norm
    is decidable when its magnitude exceeds
    _EIG_NOISE * eps * (sum of squared eigenvector
    components) -- the rounding scale of the norm sum
    itself, with a safety factor -- and the eigensolve
    is trusted only when every eigenvector residual
    ||M v - lambda v|| is within _EIG_NOISE * eps of
    its natural scale.  Anything inside the band is
    INDETERMINATE, never a physical classification."""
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
    base = {'im_over_scale': float(im_max / scale)}
    mscale = max(abs(M[i, j]) for i in range(4)
                 for j in range(4))
    if im_max > tol:
        # Reality decidability: for a matrix whose
        # entries dwarf its eigenvalues (a boosted
        # tensor is the canonical case), the QR
        # eigensolve can manufacture a spurious complex
        # pair whose imaginary part is within the
        # non-normal eigenvalue uncertainty
        # (~ sqrt(eps) * entry scale).  A complex pair
        # is decisive only above that band; inside it
        # the reality of the spectrum is INDETERMINATE
        # at this precision, not a physical result.
        reality_band = _REALITY_NOISE * mp.sqrt(mp.eps) \
            * mscale
        if im_max <= reality_band:
            return dict(base, typeI=None,
                        classification='INDETERMINATE',
                        reason='eigenvalue_reality_'
                               'undecidable',
                        n_timelike=0, n_undecidable=4)
        return dict(base, typeI=False,
                    classification='NOT_TYPE_I',
                    reason='complex_pair', n_timelike=0,
                    n_undecidable=0)
    norms = []
    n_tl = 0
    n_und = 0
    for k in range(4):
        v = [ER[i, k] for i in range(4)]
        res = max(abs(sum(M[i, j] * v[j] for j in range(4))
                      - evals[k] * v[i]) for i in range(4))
        vscale = max(abs(vi) for vi in v)
        if res > _EIG_NOISE * mp.eps * mscale * vscale:
            return dict(base, typeI=None,
                        classification='INDETERMINATE',
                        reason='eigensolve_unreliable',
                        n_timelike=n_tl,
                        n_undecidable=4)
        nrm = -abs(v[0]) ** 2 + sum(
            abs(v[i]) ** 2 for i in range(1, 4))
        band = _EIG_NOISE * mp.eps * sum(
            abs(vi) ** 2 for vi in v)
        norms.append(nrm)
        if nrm < -band:
            n_tl += 1
        elif nrm <= band:
            n_und += 1
    if n_und:
        return dict(base, typeI=None,
                    classification='INDETERMINATE',
                    reason='timelike_norm_undecidable',
                    n_timelike=n_tl, n_undecidable=n_und)
    if n_tl != 1:
        return dict(base, typeI=False,
                    classification='NOT_TYPE_I',
                    reason='no_unique_timelike',
                    n_timelike=n_tl, n_undecidable=0)
    k = next(k for k in range(4) if norms[k] < 0)
    rho = -mp.re(evals[k])
    ps = [mp.re(evals[i]) for i in range(4) if i != k]
    return dict(base, typeI=True, classification='TYPE_I',
                reason=None, n_timelike=1, n_undecidable=0,
                rho=rho, p_all=ps)


def _classify_core(That_mp):
    """_classify_once plus a precision cross-check
    (TP-004, extended): a DECISIVE classification is
    re-run at dps + 50.  The primary is vetoed to
    INDETERMINATE when the higher-precision pass
    classifies differently ('precision_crosscheck_
    failed'), when the two passes' margins disagree by
    more than the primary's conditioning scale
    U = _EIG_NOISE * eps * mscale^2 / scale, or -- in
    the ill-conditioned regime where the entry scale
    dwarfs the spectrum (the boost pathology) -- when
    U itself exceeds the smallest margin, so the
    deciding margin's sign is not established at this
    precision ('margin_sign_undecidable').  This
    catches the failure mode the bands cannot: for a
    matrix whose entries dwarf its eigenvalues, the
    eigensolver can return real, small-residual,
    confidently WRONG eigenvalues at the working
    precision (measured in the repair build: margins of
    1.23e5 in place of 5 at dps 50, rapidity 35).  An
    INDETERMINATE primary result is returned as-is:
    the cross-check may veto a decisive answer, never
    upgrade an undecided one."""
    from mpmath import mp
    res = _classify_once(That_mp)
    if res['classification'] == 'INDETERMINATE':
        return res
    M = mp.matrix(4, 4)
    for i in range(4):
        for j in range(4):
            M[i, j] = -That_mp[i, j] if i == 0 \
                else That_mp[i, j]
    mscale = max(abs(M[i, j]) for i in range(4)
                 for j in range(4))
    dps0 = mp.dps
    try:
        mp.dps = dps0 + 50
        hi = _classify_once(That_mp)
    finally:
        mp.dps = dps0
    veto = hi['classification'] != res['classification']
    if not veto and res['typeI']:
        # Compare the MARGINS, not the raw eigenvalues:
        # under a boost the boost-plane eigenvalue pair
        # carries equal-and-opposite errors that partly
        # cancel in the margins, so eigenvalue
        # comparison would veto honest reads.  The
        # margins are the deciding quantities.  Their
        # agreement is judged against the primary's own
        # conditioning scale U = _EIG_NOISE * eps *
        # mscale^2 / scale (measured in the repair
        # build: honest reads agree to ~0.1 * eps *
        # mscale^2 / scale; the confidently-wrong reads
        # are caught not by the agreement test but by
        # the second test below).
        def margins_of(core):
            rho = core['rho']
            ps = core['p_all']
            nec = min(rho + p for p in ps)
            return (nec, min(rho, nec),
                    min(nec, rho + sum(ps)),
                    min(rho, rho - max(abs(p) for p in ps)))
        scale = max([abs(res['rho'])]
                    + [abs(p) for p in res['p_all']])
        denom = scale if scale > 0 else max(
            mscale, mp.mpf('1e-300'))
        U = _EIG_NOISE * mp.eps * mscale ** 2 / denom
        margs = margins_of(res)
        if any(abs(a - b) > U for a, b in
               zip(margs, margins_of(hi))):
            veto = True
        elif mscale > _ILLCOND * scale \
                and U > abs(min(margs)):
            # Ill-conditioned regime (entry scale dwarfs
            # the spectrum -- the boost pathology): if
            # the primary's own margin uncertainty U
            # exceeds the smallest margin, the SIGN of
            # the deciding margin is not established at
            # this precision, however self-consistent
            # the solve looks.  (Measured: dps 50,
            # rapidity 35 returned margins of 1.23e5 in
            # place of 5 with U ~ 1e16.)  Outside this
            # regime the primary stands on the ordinary
            # eigensolver trust the library has always
            # used, so banked near-zero reads (vacuum
            # margins ~1e-54) are untouched.
            return {'typeI': None,
                    'classification': 'INDETERMINATE',
                    'reason': 'margin_sign_undecidable',
                    'im_over_scale': res['im_over_scale'],
                    'n_timelike': res['n_timelike'],
                    'n_undecidable': 4}
    if veto:
        return {'typeI': None,
                'classification': 'INDETERMINATE',
                'reason': 'precision_crosscheck_failed',
                'im_over_scale': res['im_over_scale'],
                'n_timelike': res['n_timelike'],
                'n_undecidable': 4}
    return res


#: Safety factor on the eigensolver decidability bands
#: in _classify_core: a heuristic guard factor (like
#: the differencing safety factor), not a bound.
_EIG_NOISE = 10 ** 6

#: Safety factor on the eigenvalue-reality band in
#: _classify_core (sqrt(eps) * entry scale): heuristic,
#: not a bound.
_REALITY_NOISE = 100

#: Entry-scale / spectrum-scale ratio above which a
#: classification is in the ill-conditioned regime and
#: the margin-sign decidability test applies (TP-004).
_ILLCOND = 10 ** 6


def margins_mp(That_mp):
    """EC margins in mpmath from an mp That (4x4 mp matrix).
    Returns a dict with typeI flag; when Type I, also rho,
    p_all and the four margins AS MPF (v0.2.0: v0.1.0
    returned floats, destroying sub-float64 signs --
    TP-001; use margins_to_floats only at a presentation
    boundary).  When not Type I, a 'reason'
    ('complex_pair' or 'no_unique_timelike') and
    im_over_scale.  When the classification cannot be
    decided at the working precision, typeI is None and
    classification is 'INDETERMINATE' (TP-004; see
    _classify_core).  Every result carries a
    'classification' field: 'TYPE_I' / 'NOT_TYPE_I' /
    'INDETERMINATE'.  Provenance: p906_lib."""
    core = _classify_core(That_mp)
    out = {'typeI': core['typeI'],
           'classification': core['classification'],
           'reason': core['reason'],
           'im_over_scale': core['im_over_scale']}
    if core['typeI']:
        rho = core['rho']
        ps = core['p_all']
        nec = min(rho + p for p in ps)
        wec = min(rho, nec)
        sec = min(nec, rho + sum(ps))
        dec = min(rho, rho - max(abs(p) for p in ps))
        out.update({'rho': rho, 'p_all': list(ps),
                    'nec': nec, 'wec': wec, 'sec': sec,
                    'dec': dec})
    return out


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
    decidably timelike eigenvector.  Returns
    {'typeI': True/False/None, 'classification':
    'TYPE_I'/'NOT_TYPE_I'/'INDETERMINATE',
    'im_over_scale', 'n_timelike', 'n_undecidable'} --
    typeI is None exactly when the classification is
    INDETERMINATE at the working precision (TP-004;
    v0.1.0 returned a bare False there).  Provenance:
    p993_lib's classify_from_that (validated against
    classify_mp987 in phase 993 stage 0)."""
    core = _classify_core(That_mp)
    return {'typeI': core['typeI'],
            'classification': core['classification'],
            'im_over_scale': core['im_over_scale'],
            'n_timelike': core['n_timelike'],
            'n_undecidable': core['n_undecidable']}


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
