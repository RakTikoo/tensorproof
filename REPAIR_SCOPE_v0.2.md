# TensorProof repair pass — scope (against pinned v0.1.0)

Audit target (immutable): `RakTikoo/tensorproof` v0.1.0, commit
`4ab88051591a0c9567ae2ab07f9a8630e4107825`. The repaired version ships as
**v0.2.0** and is assessed as a new version. v0.1.0 is never edited.

Findings (all measured on the pinned commit, 2027-01-02, external
adversarial audit + verbatim reproductions):

| ID | Finding | Severity |
|----|---------|----------|
| TP-005 | Richardson error estimator defeated by dyadic aliasing: computed d2 = 0.0, reported error 1.37e-46, actual 1.11e-22 (R ≈ 8.1e23); grid cells R ≈ 1.1e4 and 8.7e13 | Critical |
| TP-003 | Cell certificate returns `certified: True` for a cell whose interior margin is −1.0; COUNCIL.md calls the bound "rigorously derived" / "provably safe" | Critical |
| TP-001 | `margins_mp` converts margins to float64 at the API boundary: a true NEC margin of −1e-4000 returns as 0.0 | High |
| TP-002 | `frame_mp_true` legs are not mutually orthonormal for a general metric (defect 0.3536 measured); `audit_metric` returns `frame_error` but never gates on it | High |
| TP-004 | Type-I classification fails at Lorentz rapidity 40 for an exactly Type-I tensor (margins invariant and exact through rapidity 30; degeneracy sweep clean to ε=1e-70) | Medium |
| REL-001 | README says `pip install stress-audit`; no such PyPI project exists. Published distribution is `tensorproof` 0.1.0 | Medium |

Test-result labels for the audit record (adopted from the auditor):
PASS / FAIL / INDETERMINATE / NOT RUN / NOT APPLICABLE. INDETERMINATE
never collapses into PASS; an estimator's failure to detect a problem is
never recorded as evidence the problem is absent.

---

## 1. TP-005 — estimator honesty (first priority)

**Defect.** `frontend.metric_derivatives` (frontend.py:151) reports a
Richardson-based error estimate that a dyadically-aligned oscillation
reduces to ~1e-46 while the true error is ~1e-22. The estimate is a
convergence diagnostic, not a bound; v0.1.0's surfaces let it be read
as one, and the certificate (TP-003) consumes derivative bounds built
on the same machinery.

**Repair design.**
- The derivative result gains an explicit status: the returned error
  figure is renamed/labelled as a *heuristic estimate*
  (`error_estimate`, with `error_status: "heuristic"`), never "bound".
- Add an independent cross-check that does not share the dyadic ladder:
  a second derivative evaluation on a non-dyadic step schedule
  (irrational-ratio steps, e.g. h·φ⁻¹ scaling, plus one randomly
  offset stencil per run, seeded deterministically per input). If the
  two schedules disagree beyond the heuristic estimate, the result is
  marked `error_status: "unresolved"` and the reported uncertainty is
  widened to the disagreement — disagreement must surface, never hide.
- `audit_metric` propagates the status: any downstream consumer sees
  `derivatives: COMPUTED | NUMERICALLY_STABLE | INDETERMINATE`.
  INDETERMINATE derivatives block certificate language (see TP-003).
- Docs state plainly: no finite sampling scheme bounds an arbitrary
  callable's derivatives; the estimator detects many failures, and its
  silence is not a guarantee.

**Regression tests (kept exact, never weakened).**
- The TP-005A construction verbatim (δ = 0.05/2²³, A = 1e-40): the new
  implementation must NOT report a small confident error. Acceptable
  outcomes: cross-check disagreement → `unresolved`, or a reported
  uncertainty ≥ the true error. Reporting ~1e-46 confidence = FAIL.
- The TP-005B grid cells (dps 30/h0 0.1; dps 50/h0 0.01 fixed-δ) under
  the same bar.
- Sanity: polynomial and smooth trig metrics still return tight,
  correct derivatives with `NUMERICALLY_STABLE` status (no false
  alarms on the well-conditioned suite).

**Closure evidence.** The three aliasing tests pass under the new
semantics; the full v0.1.0 suite (27 tests) still passes; a fresh
independent reproduction of TP-005A against v0.2.0 by the auditor.

## 2. TP-003 — certificate semantics

**Defect.** `certificate.cell_certificate` (certificate.py:116) returns
`certified: True` with B = 0.0 on a cell hiding an interior dip to
−1.0. The method's bound rests on stencil derivative estimates and a
secant floor — both blind to variation between samples. The docstring
carries a smoothness caveat; COUNCIL.md (lines 103, 107) upgrades it to
"rigorously derived", "provably safe", "automated theorem-proving
style checks". The public claim outruns the instrument.

**Repair design.**
- Rename the output semantics: `certified` → a status field with
  values `SAMPLED_POSITIVE` (sampled minimum minus heuristic allowance
  > 0, under stated assumptions) / `SAMPLED_NEGATIVE` /
  `INDETERMINATE`. The word "certified" leaves the API and all docs
  unless a future validated-bound method (interval arithmetic /
  verified Taylor remainders) is implemented as a separate, opt-in
  instrument — out of scope for v0.2.0.
- The result dict states its assumptions inline: smoothness of the
  read, stencil-estimated variation, safety factor — as data, not just
  docstring prose.
- COUNCIL.md corrected: the "rigorously derived / provably safe /
  theorem-proving" sentences are replaced with the bounded description
  (Richardson-allowance stencil estimate + secant floor, empirically
  1,534/1,534 retrodictions on the banked corpus, not a proof).
  VERIFICATION.md gains the TP-003 counterexample as a documented
  limitation with the reproduction.
- The historical 1,534/1,534 retrodiction record stays, labelled as
  empirical performance on that corpus.

**Regression tests.**
- The TP-003 bump construction verbatim: v0.2.0 must NOT return any
  status that reads as certification for that cell; expected status is
  SAMPLED_POSITIVE-with-assumptions at best, and the test asserts the
  result carries the assumptions block and no `certified` key/value.
- A cell with a genuinely negative sampled margin still returns
  SAMPLED_NEGATIVE; a benign smooth cell returns SAMPLED_POSITIVE.

**Closure evidence.** TP-003 reproduction against v0.2.0 shows no
certification claim; grep of repo docs for `provably|rigorously
derived|theorem-proving` returns only the corrected/limitation
contexts; auditor re-run.

## 3. TP-001 — preserve arbitrary precision

**Defect.** `spectrum.margins_mp` (spectrum.py:84-88) returns
`float(rho)`, `float(nec)`, … — a −1e-4000 margin becomes 0.0.
`frontend.audit_metric` compounds it (margins dict floated again,
`min_margin` a float).

**Repair design.**
- `margins_mp` returns mpmath values (`mpf`) for rho, p_all, nec, wec,
  sec, dec. Sign decisions anywhere in the library use the mp values.
- A separate, explicitly named presentation helper
  (`margins_to_floats(...)`) performs the lossy conversion for display
  / JSON, and its output is labelled lossy in its docstring and key
  naming where practical.
- `audit_metric` keeps mp margins in its result; `min_margin` is an
  mpf. (Its `x`, `D3n`, `s` float conversions are documented as
  presentation values or converted consistently — decided in build:
  anything used for a decision stays mp.)
- API-change note in the changelog: v0.2.0 margins change type from
  float to mpf; downstream float consumers keep working via the
  presentation helper.

**Regression tests.**
- TP-001 verbatim (ε = 1e-4000): returned NEC must be an mpf equal to
  −ε (sign negative), never 0.0.
- Ordinary cases (TP-004 rest frame) return mp values equal to the
  exact margins; the presentation helper reproduces the old float
  outputs for those cases.

**Closure evidence.** TP-001 reproduction on v0.2.0; suite green;
auditor re-run.

## 4. TP-002 — frame validity gate

**Defect.** `frames.frame_mp_true` (frames.py:133) normalises legs
independently; for a metric with radial–tangential cross-terms the
frame is not orthonormal (measured defect 0.3536 = 0.5/√2).
`audit_metric` computes `frame_error` (frontend.py:320) and returns
margins regardless.

**Repair design.**
- Two-part fix: (a) orthogonalise properly — replace independent
  normalisation with metric Gram–Schmidt over the tangential legs
  (and the radial leg), so the constructed frame is orthonormal for
  any non-degenerate metric; (b) gate regardless — `audit_metric`
  compares `frame_error` against a stated tolerance (default tied to
  working precision, e.g. 10^(−dps/2), documented) and, on breach,
  returns `frame_status: INVALID` with margins withheld
  (`margins: None`, reason set) instead of an ordinary verdict.
- The supported domain is documented: `frame_mp_true` covers metrics
  where the chosen radial direction is spacelike and the tangential
  block is positive-definite; outside it, the outcome is
  INDETERMINATE, not a wrong frame.
- The restricted radial-profile family (the library's home ground) is
  regression-checked to be unaffected.

**Regression tests.**
- TP-002 verbatim (γ with 0.5 cross-term): after Gram–Schmidt,
  `check_frame_mp` ≤ tolerance; and with the gate forced on the old
  path (or a degenerate metric), `audit_metric` returns FRAME_INVALID
  with no margins.
- Existing frame tests unchanged and green.

**Closure evidence.** TP-002 reproduction on v0.2.0 (defect ~0, or an
explicit invalid outcome); suite green; auditor re-run.

## 5. TP-004 — classifier robustness at extreme boost

**Defect.** At rapidity 40 the mixed-tensor eigensystem's components
span ~e^80; classification flips to `typeI: False` for an exactly
Type-I tensor. Margins are exact through rapidity 30. Suspect: the
classification tolerances in spectrum.py (tol = scale·1e-30 at
spectrum.py:61, eigenvector norm classification at :72) interacting
with the boosted scale — to be identified in build, not assumed.

**Repair design.**
- Diagnose which test flips at rapidity 40 (im_over_scale vs
  timelike-eigenvector count) and record the mechanism in the fix.
- Make the classification scale-aware so the boundary moves out to the
  working precision's real limit; where classification genuinely
  cannot be decided, return an explicit
  `typeI: None / classification: INDETERMINATE` state instead of
  `False` (False currently asserts "not Type I", which is wrong —
  it asserts a physical classification the instrument failed to make).
- Document the SEC margin convention in spectrum's docs: the margin
  is the minimum slack across the SEC inequalities
  min(ρ + min pᵢ, ρ + Σ pᵢ).
- Document the measured operating envelope (boost sweep to failure)
  in VERIFICATION.md.

**Regression tests.**
- TP-004A sweep verbatim: rapidities 0–30 exact invariance (mp
  values); rapidity 40 returns either correct Type-I margins or an
  explicit INDETERMINATE — never a bare False.
- TP-004B degeneracy family verbatim: margins approach the degenerate
  limits (this passed on v0.1.0; it must keep passing).

**Closure evidence.** TP-004A/B reproductions on v0.2.0 with the
mechanism named; suite green; auditor re-run.

## 6. REL-001 — release integrity

- README install line corrected to `pip install tensorproof`;
  pyproject distribution name aligned to `tensorproof` (import package
  stays `stress_audit`; the rename is distribution-only, noted in the
  changelog as the v0.1.0 defect it fixes).
- The documented installation path is tested in a clean venv:
  `pip install tensorproof==0.2.0` from the built wheel, import,
  run one example end-to-end.
- VERIFICATION.md test count generated from the actual suite at
  release time (v0.1.0's 27 was correct for v0.1.0; v0.2.0 states its
  own count, measured, not carried over).

## Version and process

- Work on a `v0.2.0` branch in ~/workspace/warp-library; v0.1.0 tag
  untouched. One commit per finding (TP-005, TP-003, TP-001, TP-002,
  TP-004, REL-001) so each closure is independently reviewable.
- The six audit reproductions become `tests/test_audit_regressions.py`
  verbatim constructions, plus the new-semantics tests above. No
  existing test is weakened; any existing test that encodes the old
  (wrong) semantics is changed only with the change named in the
  commit message and this scope.
- Release: version bump, changelog entry per finding, PyPI 0.2.0,
  GitHub release; the audit record (this scope + results) ships in
  the repo as `AUDIT_v0.1.0.md` so the findings and closures are
  public with the fix.
- Independent closure: the auditor re-runs TP-001…TP-005 against
  v0.2.0 from the reproductions in this scope; a finding closes only
  on that evidence, not on our say-so.
