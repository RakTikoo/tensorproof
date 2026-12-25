# tensorproof

Checking whether a spacetime obeys the classical energy conditions is easy to get subtly wrong: read the stress-energy tensor in a frame that is not truly orthonormal and the margins move. tensorproof measures NEC, WEC, SEC and DEC at arbitrary precision, makes the frame choice explicit, and can bound the margins over a whole cell of a parameter grid.

**Try it:** `pip install git+https://github.com/RakTikoo/tensorproof` (source install; a PyPI release is pending).

Numerical and symbolic auditing tools for energy
conditions in general-relativity spacetimes: given a
metric and its stress-energy tensor, measure — at
arbitrary precision, with the frame subtleties made
explicit — whether the classical energy conditions
(NEC, WEC, SEC, DEC) hold, and bound those measurements
over whole cells of a parameter grid.

This library contains instruments only. It makes no
claim about any spacetime.

## What's inside

- **`tensorproof.frontend`** — the metric-callable
  front end, and the easiest way in: hand over a metric
  as a callable `g(x)` plus a point, and get back the
  audit at that point — Einstein tensor, stress-energy
  in the true frame, Type-I read, NEC/WEC/SEC/DEC
  margins, D3. It orchestrates the instruments below
  and changes none of them. Derivatives come two ways
  (see "Two derivative paths" below): supplied by you,
  exactly as given; or differenced for you in arbitrary
  precision, with the error estimate reported alongside
  the result.
- **`tensorproof.frames`** — adapted orthonormal frames
  for an ADM-form metric and a spatial direction, in
  float64 and in mpmath. Two mp frames are provided on
  purpose: the *metric frame* (tangential legs
  Euclidean-normalised) and the *true frame* (every leg
  normalised in g itself). They coincide iff the spatial
  metric's tangential eigenvalue is 1; on a conformally
  wrapped metric (Phi != 1) the metric frame is NOT
  orthonormal and misreads margins. `check_frame_mp`
  measures the defect exactly — run it before trusting
  a metric-frame read.
- **`tensorproof.spectrum`** — Hawking–Ellis reads from
  a framed stress tensor: Type-I classification and
  NEC/WEC/SEC/DEC margins, in mpmath (strict tolerance)
  and an independent float64 implementation, plus the
  D3 read: the cubic discriminant of the characteristic
  polynomial of the (t, radial, in-plane) 3×3 block,
  normalised by s⁴ — a sharp Type-I/degeneracy
  diagnostic.
- **`tensorproof.einstein`** — the Einstein tensor from
  a metric and its first/second derivative tensors (no
  finite differencing, no ansatz): a batched float64
  core completed for all derivative directions e = 0..3
  (time-dependent metrics included; the stationary-only
  specialisation is exact for stationary metrics and
  silently wrong otherwise), and an mpmath single-point
  twin.
- **`tensorproof.tcov`** — arbitrary-precision
  stress-energy for one radial-profile metric family
  (g_tt = −Phi·e^{2a(r)}, g_tx = −Phi·β·S(r),
  g_ij = Phi·(δ_ij + ψ n_i n_j), Phi = e^{2σ(r)}), with
  the four profiles supplied as radial jets
  (value, 1st, 2nd derivative) evaluated in mpmath, and
  a combined point-read helper (true frame by default).
  This route carries one registered algebraic
  correction to the research code it was transcribed
  from (a frame-tensor derivative term that had escaped
  a 1/r factor).
- **`tensorproof.certificate`** — a margin-variation
  cell certificate: given any point-read callable
  returning (min margin, D3n) over (r, θ), bound the
  read's variation over a whole cell with
  Richardson-allowance stencil bounds and a secant
  floor (safety factor 2). A cell certifies when
  sampled_min − B > 0 on both legs.

## Two derivative paths

The Einstein core takes a metric *and* its first and
second derivative tensors; it never differences
internally. The front end therefore offers two ways to
supply the derivatives, and they are not equivalent:

- **Supplied (preferred).** Pass `dg` and `ddg`
  callables — `dg(x)[e][i][j] = ∂ₑ gᵢⱼ`,
  `ddg(x)[e][f][i][j] = ∂ₑ∂f gᵢⱼ` — and they are used
  exactly as given. Nothing is differenced anywhere on
  this path; the read is as exact as your formulas.
  Supply both or neither.
- **Differenced.** Pass only `g(x)` and the front end
  computes the derivatives by arbitrary-precision
  central differencing with Richardson extrapolation
  and step control. The result then carries a
  `diff_error` estimate for each derivative tensor,
  and if the estimate exceeds the tolerance (`diff_tol`,
  default 1e-12) the result says so in plain language
  (`diff_warning`, `within_tol = False`) — a
  differenced read is never presented as exact. Note
  that a metric callable returning float64 values has
  a float64 noise floor, and the estimate will show
  it: expect the flag, and either supply derivatives
  or set a tolerance you accept knowingly.

## Install

From source (this is the only install route at present — the package is
not yet on PyPI):

```sh
pip install git+https://github.com/RakTikoo/tensorproof
```

A PyPI upload is pending — `pip install tensorproof` will work once it
lands.

## Quick start

```python
import math

from tensorproof import frontend

def g(x):  # Schwarzschild, M = 1, spherical coords
    t, r, th, ph = [float(v) for v in x]
    f = 1 - 2.0 / r
    return [[-f, 0, 0, 0], [0, 1 / f, 0, 0],
            [0, 0, r * r, 0],
            [0, 0, 0, r * r * math.sin(th) ** 2]]

res = frontend.audit_metric(g, [0.0, 5.0, 1.047, 1.0])
print(res['margins'])      # ~0: Schwarzschild is vacuum
print(res['diff_error'])   # the differencing estimate,
                           # reported with the result
```

```python
from tensorproof import certificate

def read(beta, r, theta):
    # your point read: {'min_margin': ..., 'D3n': ...}
    ...

cell = certificate.cell_certificate(
    read, beta=1.0, r_lo=0.0, r_hi=1.0,
    th_lo=0.0, th_hi=0.5)
print(cell['certified'], cell['legs']['m']['B'])
```

See `examples/` for a front-end walkthrough
(Schwarzschild through both derivative paths, and FLRW
dust margins against the analytic value), a full point
audit (Schwarzschild returns zero stress-energy at
50-digit precision; the same mass profile with a flat
lapse does not) and a certificate walkthrough.

## Verification

Every instrument was re-run against the banked records
of the research programme it was extracted from: banked
point reads, a banked break point, banked D3 values in
both frames, and banked certificate cells all reproduce
at diff 0.0; the Einstein core matches sympy and
analytic FLRW values at float64 roundoff. The front end
is verified separately, on Schwarzschild and FLRW
through both derivative paths, with its differencing
estimates checked against the actual deviations (they
bracket them on every case). Full numbers:
`VERIFICATION.md`. An external two-model council review
of usability and novelty: `COUNCIL.md`.

## Dependencies

numpy, mpmath (sympy for the tests). Python ≥ 3.10.

## Licence

MIT.
