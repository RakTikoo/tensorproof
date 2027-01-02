# Council brief — packaging a GR energy-condition audit library

> **v0.2.0 note (TP-003).** This brief describes v0.1.0 as
> sent to the council in December 2026 and is kept as a
> historical record. Its description of `certificate` as
> bounding a read's variation over a whole cell, with a
> cell that "certifies", is superseded: the v0.1.0 audit
> (AUDIT_v0.1.0.md, TP-003) falsified that semantics, and
> v0.2.0 ships a sampled cell assessment instead.

You are advising on a small open-source Python library extracted
from a long-running numerical general-relativity research
programme. The library contains ONLY auditing instruments — tools
that measure whether a given stress-energy tensor satisfies the
classical energy conditions — and makes no claim about any
spacetime. Please answer the three questions at the end.

## The package as built ("stress-audit", v0.1.0)

Five modules, numpy + mpmath only:

1. **frames** — adapted orthonormal frames for a metric in
   ADM-like form, given the metric g and a spatial direction n:
   a float64 frame, an mpmath "metric frame" (timelike/radial legs
   from g's ADM split, tangential legs Euclidean-normalised), and
   an mpmath "true frame" that normalises EVERY leg in g itself.
   The two mp frames differ exactly when the spatial metric's
   tangential eigenvalue differs from 1 (e.g. a conformal wrap
   Phi != 1); a past incident in the programme (a frame whose
   radial leg was orthonormal only in an unwrapped metric)
   misclassified wrapped points, which is why both are kept and
   the distinction is documented loudly.

2. **spectrum** — Hawking-Ellis reads from a framed stress
   tensor: Type-I classification (eigenvalues of eta*That all
   real, exactly one timelike eigenvector) and NEC/WEC/SEC/DEC
   margins, in mpmath (strict tolerances, tol = scale*1e-30) and
   an independent float64 implementation; plus a "D3" read: the
   cubic discriminant of the characteristic polynomial of the
   (t, radial, in-plane) 3x3 block, normalised by s^4.

3. **einstein** — the Einstein tensor from a metric and its
   first/second derivative tensors (no finite differencing, no
   ansatz): a batched float64 core completed for ALL derivative
   directions e = 0..3 (time-dependent metrics included — the
   stationary-only specialisation is exact for stationary metrics
   and silently wrong otherwise), and an mpmath single-point twin.

4. **tcov** — arbitrary-precision stress-energy for one metric
   family: g_tt = -Phi*exp(2a(r)), g_tx = -Phi*beta*S(r),
   g_ij = Phi*(delta_ij + psi n_i n_j) with psi from a mass
   profile m(r) and Phi = exp(2 sigma(r)); the four profiles are
   supplied as radial jets (value, 1st, 2nd derivatives) evaluated
   in mpmath. This transcription carries one registered algebraic
   correction to its lineage (a frame-tensor derivative whose
   first term escaped a 1/r factor). A point-read helper combines
   tcov + true frame + margins + D3.

5. **certificate** — a "margin-variation cell certificate":
   given any point-read callable returning (min margin, D3n) over
   (r, theta), it bounds the read's variation over a whole cell
   via Richardson-allowance finite-difference stencil bounds
   (L = max(|D_h|, |D_h/2|) + 2|D_h - D_h/2|) combined with a
   secant floor, times a safety factor 2; a cell certifies when
   sampled_min - B > 0 on both legs. In the programme this
   retrodicted 1,534/1,534 previously banked violation points
   with 0 falsifications.

## Verification already done (before this council)

- Every instrument was re-run against the programme's banked
  phase records: 12 banked probe point-reads and a banked
  break-point read reproduced at diff 0.0; two banked
  certificate cells (sampled minima, bounds B, verdicts)
  reproduced at diff 0.0; a banked D3 value in both frames
  (576.7004671775211 true / 1173.0204282453778 hybrid)
  reproduced at diff 0.0.
- Independent checks: Schwarzschild in the tcov family returns
  zero stress to <1e-40 at 50-digit precision; the einstein core
  matches sympy on a manufactured time-dependent metric
  (max rel dev 2.1e-16) and FLRW margins match analytic values;
  the float64 and mpmath margin implementations agree to
  ~2.4e-15 on a wrapped point.
- A unit suite (20 tests) passes.

## Deliberately NOT included

- A set of "assembly" functions from the programme's
  field-realisation line: they assemble a specific four-sector
  scalar-field model's residual rows in mpmath. They are
  inseparable from that model's packed context (built by three
  other phase-specific libraries), so they were judged
  model-specific tooling, not general instruments, and left out.
- Solvers, optimisers, metric builders, plotting, IO formats.

## Questions

1. USABILITY: You are a numerical-relativity researcher who has
   never seen this programme. Is the API surface (frames /
   spectrum / einstein / tcov-with-jets / certificate-over-a-
   callable) understandable and usable? What is the first thing
   you would trip over? What one addition would most increase
   adoption (e.g. a metric-callable front end for einstein, a
   standard example spacetime, different naming)?

2. NOVELTY: Against sympy's differential-geometry / Einstein
   facilities, EinsteinPy, SageManifolds, and the usual
   hand-rolled ADM codes: which of these five instruments, if
   any, is genuinely not already available off the shelf? Be
   specific and sceptical — "arbitrary-precision Einstein tensor"
   and "energy-condition margins" both exist in some form
   elsewhere; what, precisely, is different here (the completed
   time-dependent derivative-tensor core? the true-vs-metric
   frame distinction made explicit? the cell certificate? the
   corrected radial-profile route?).

3. CUTS AND NAMES: What should be cut, merged, or renamed
   before a public release? Is "stress-audit" a good name?
   Is the D3 discriminant read a library instrument or
   programme-specific scaffolding that should be dropped?
   Is keeping both mp frames (metric and true) justified, or
   does it invite misuse?
