# tensorproof

Numerical and symbolic auditing tools for energy
conditions in general-relativity spacetimes: given a
metric and its stress-energy tensor, measure — at
arbitrary precision, with the frame subtleties made
explicit — whether the classical energy conditions
(NEC, WEC, SEC, DEC) hold, and assess those
measurements over cells of a parameter grid from
samples, under stated assumptions. (The distribution
is `tensorproof`; the import package is
`stress_audit`. v0.1.0's README named a distribution
that did not exist — see `AUDIT_v0.1.0.md`, REL-001.)

This library contains instruments only. It makes no
claim about any spacetime.

## What's inside

- **`stress_audit.frontend`** — the metric-callable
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
- **`stress_audit.frames`** — adapted orthonormal frames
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
- **`stress_audit.spectrum`** — Hawking–Ellis reads from
  a framed stress tensor: Type-I classification and
  NEC/WEC/SEC/DEC margins, in mpmath (strict tolerance)
  and an independent float64 implementation, plus the
  D3 read: the cubic discriminant of the characteristic
  polynomial of the (t, radial, in-plane) 3×3 block,
  normalised by s⁴ — a sharp Type-I/degeneracy
  diagnostic.
- **`stress_audit.einstein`** — the Einstein tensor from
  a metric and its first/second derivative tensors (no
  finite differencing, no ansatz): a batched float64
  core completed for all derivative directions e = 0..3
  (time-dependent metrics included; the stationary-only
  specialisation is exact for stationary metrics and
  silently wrong otherwise), and an mpmath single-point
  twin.
- **`stress_audit.tcov`** — arbitrary-precision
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
- **`stress_audit.certificate`** — a margin-variation
  sampled cell assessment: given any point-read
  callable returning (min margin, D3n) over (r, θ),
  estimate the read's variation over a cell with
  Richardson-allowance stencil estimates and a secant
  floor (safety factor 2). The result is a sampled
  status (`SAMPLED_POSITIVE` / `SAMPLED_NEGATIVE` /
  `INDETERMINATE`) with its assumptions carried as
  data — never a certification: no finite sampling
  rules out variation between the sampled points (see
  `AUDIT_v0.1.0.md`, TP-003).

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
  differenced read is never presented as exact. The
  estimates are heuristic, not bounds: since v0.2.0
  the dyadic step ladder is cross-checked against two
  non-dyadic step schedules at higher precision, and
  when the schedules disagree beyond the combined
  heuristic estimates the result is marked
  `INDETERMINATE` (`derivatives_status`) rather than
  trusted (see `AUDIT_v0.1.0.md`, TP-005). Agreement
  between schedules is a heuristic estimate only,
  never a verification of the derivatives. Note
  that a metric callable returning float64 values has
  a float64 noise floor, and the estimate will show
  it: expect the flag, and either supply derivatives
  or set a tolerance you accept knowingly.

## Install

```sh
pip install tensorproof
```

## Quick start

```python
import math

from stress_audit import frontend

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
from stress_audit import certificate

def read(beta, r, theta):
    # your point read: {'min_margin': ..., 'D3n': ...}
    ...

cell = certificate.cell_certificate(
    read, beta=1.0, r_lo=0.0, r_hi=1.0,
    th_lo=0.0, th_hi=0.5)
print(cell['status'], cell['legs']['m']['B'])
# status is a sampled assessment under the
# assumptions in cell['assumptions'], not a
# certificate about the whole cell
```

See `examples/` for a front-end walkthrough
(Schwarzschild through both derivative paths, and FLRW
dust margins against the analytic value), a full point
audit (Schwarzschild returns zero stress-energy at
50-digit precision; the same mass profile with a flat
lapse does not) and a sampled-assessment walkthrough.

## Verification

Every instrument was re-run against the banked records
of the research programme it was extracted from: banked
point reads, a banked break point, banked D3 values in
both frames, and banked assessed cells all reproduce
at diff 0.0; the Einstein core matches sympy and
analytic FLRW values at float64 roundoff. The front end
is verified separately, on Schwarzschild and FLRW
through both derivative paths, with its differencing
estimates checked against the actual deviations (they
bracketed them on the cases in `VERIFICATION.md`; the
estimates are heuristic, not bounds — see
`AUDIT_v0.1.0.md`, TP-005). Full numbers:
`VERIFICATION.md`. The external audit of v0.1.0 and its
findings: `AUDIT_v0.1.0.md`. An external two-model
council review of usability and novelty: `COUNCIL.md`.

## Dependencies

numpy, mpmath (sympy for the tests). Python ≥ 3.10.

## Licence

MIT.
