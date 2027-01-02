# External audit of tensorproof v0.1.0 — findings and v0.2.0 closures

**Target.** `RakTikoo/tensorproof` v0.1.0, commit
`4ab88051591a0c9567ae2ab07f9a8630e4107825`; import package
`stress_audit`; PyPI distribution `tensorproof` 0.1.0
(published 2026-12-25). v0.1.0 is immutable: this audit and
its repairs live on the `v0.2.0-repair` branch and ship, if
released, as v0.2.0.

**Auditor of record.** ChatGPT (external adversarial audit,
January 2027), under agreed rules of evidence: every finding
carries a reproducible counterexample (exact input, command,
observed vs expected); claim-vs-evidence gaps count as
findings; severity is set by demonstrated impact. Second
council seat: Gemini (via API), whose additional attacks and
stricter closure bar are recorded in section 3. Verdict
labels: PASS / FAIL / INDETERMINATE / NOT RUN /
NOT APPLICABLE — INDETERMINATE never collapses into PASS.

**What the package claims (bounded).** Verified computation
at stated precision in stated frames — *not* mathematical
proof. The findings below are cases where v0.1.0's behaviour
or wording exceeded even that bounded claim.

**Repair scope.** `REPAIR_SCOPE_v0.2.md` (in this repo).
Every closure below was re-measured by the repair build
against the new code; the numbers are from those runs, not
from the audit's.

**Release hold.** v0.2.0 is NOT tagged, NOT published to
PyPI and NOT merged to main. The release step waits for the
project owner's word after the auditor's re-run against this
branch.

---

## 1. Findings and closures

| ID | Severity | Finding (one line) | v0.2.0 status |
|---|---|---|---|
| TP-005 | Critical | Dyadic aliasing defeats the differencing error estimator: confident-and-wrong derivatives | Closed — estimator is heuristic-labelled, cross-checked, INDETERMINATE on disagreement |
| TP-003 | Critical | Cell certificate returns `certified: True` over a cell whose interior margin is −1.0 | Closed — sampled status semantics; certification language removed repo-wide (but see Gemini's stricter bar, §3.3) |
| TP-001 | High | `margins_mp` returns float64: sub-float margins lose their sign (−1e-4000 → 0.0) | Closed — mpmath end to end; floats only via an explicitly lossy helper |
| TP-002 | High | `frame_mp_true` legs not orthonormal for a general metric (defect 0.3536); front end never gates on the defect | Closed — metric Gram–Schmidt with conditioning checks; front end returns FRAME_INVALID |
| TP-004 | Medium | Classification flips to non-Type-I under Lorentz boosts (rapidity ≥ ~35) though the tensor is exactly Type I | Closed — three-state classification with decidability bands and a precision cross-check |
| REL-001 | Medium | README says `pip install stress-audit`; no such PyPI project exists | Closed — distribution is `tensorproof`; clean-venv install verified |

### TP-005 — differencing estimator honesty (Critical)

*Audit evidence.* On the metric
`g_tt = −1 + A(1 − cos(2πt/δ))`, A = 1e-40, δ = h0/2²³
(dps 50, h0 = 0.05), v0.1.0's `frontend.metric_derivatives`
returned d²g_tt/dt² = **0.0** with a reported error of
**1.3684555315672040188948707390247914130190363662494e-46**
against the analytic value
**1.1112186675760060705409562963155198719171129417367e-22**
(R ≈ 8.1e23): the oscillation's period divides every dyadic
step, so every sample lands on a node. Two further grid
cells (TP-005B) failed at R ≈ 1.1e4 (dps 30, h0 0.1) and
R ≈ 8.7e13 (dps 50, h0 0.01, δ fixed). Reproduced verbatim
by the maintainer before repair.

*v0.2.0 closure* (commit `c460afe`, plus follow-up
`22a17ae`). The dyadic ladder is cross-checked against two
non-dyadic ladders (golden-ratio step ratios; one offset by
a factor in [1, 3/2) seeded deterministically from the
point), evaluated at dps + 50 and descending to the primary
ladder's maximum relative depth. A cross tail value counts
as disagreement evidence only above its own roundoff floor
at its own step, where the floor uses the larger of the
cross precision's eps and the callable's own output
quantisation (a float64 callable's quantisation is not
hidden variation — found by the REL-001 smoke test, which
initially flagged the README's float Schwarzschild callable
with a spurious disagreement of 2523.7; it now reads
`heuristic` with disagreement 0.0). On disagreement beyond
the safety-factored combined heuristic estimates the result
is `error_status: 'unresolved'`, the reported uncertainty is
widened to the disagreement, and `frontend.audit_metric`
marks the read `derivatives_status: 'INDETERMINATE'` with
`within_tol` False. On agreement the status is
`'heuristic'` — agreement between schedules is never
labelled a bound or correctness evidence, in field names,
docstrings, README or this file.

*Measured closure* (all three audit cells, v0.2.0):

| cell | status | reported d2 estimate | true error |
|---|---|---|---|
| dps 50, h0 0.05, δ = 0.05/2²³ | unresolved | 1.77e-22 | 1.11e-22 |
| dps 30, h0 0.1, δ = 0.1/2²³ | unresolved | 4.43e-23 | 2.78e-23 |
| dps 50, h0 0.01, δ = 0.05/2²³ | unresolved | 2.22e-22 | 1.11e-22 |

In all three cells the widened estimate also *covers* the
true error — a stronger outcome than the scope required
(status alone), recorded as measured, not promised in
general. A polynomial-metric sanity test stays `heuristic`
with exact derivatives. Cost note: a differenced
`audit_metric` call is ~4× slower (two extra ladders at
higher precision; a Schwarzschild differenced call measures
11.5 s at dps 50).

*Regression tests.* `tests/test_audit_regressions.py`:
`TestTP005Aliasing` (3 cells + sanity), `TestTP005FrontendStatus`.

### TP-003 — certificate semantics (Critical)

*Audit evidence.* A smooth margin field that is 1.0 at every
sample and stencil point of the cell [0,1]×[0,1] yet dips to
−1.0 at the interior point (0.2, 0.2) (bump of radius 0.03):
v0.1.0's `certificate.cell_certificate` returned
**certified: True with B = 0.0**. `COUNCIL.md` described the
allowance as "rigorously derived" / "provably safe" /
"theorem-proving style". The 1,534/1,534 phase-987
retrodictions are an empirical record on that corpus, not
evidence of a bound.

*v0.2.0 closure* (commit `52690fe`). `cell_certificate` now
returns a sampled **status** per leg and per cell —
`SAMPLED_POSITIVE` / `SAMPLED_NEGATIVE` / `INDETERMINATE` —
with the assumptions carried as data in an `assumptions`
block (`bound_status: 'heuristic_estimate_not_bound'`). No
`certified` key or value exists anywhere in the result. The
sampling algebra (3×3 grid, stencil, secant floor,
SAFETY = 2) is unchanged: on the audit construction the
numbers are identical to v0.1.0 (sampled 1.0, B 0.0) — only
the claim changed. Downstream consumers updated so the new
status inherits no certification semantics: the example,
the banked-verification script (banked booleans mapped to
statuses), README, `VERIFICATION.md` §4 (limitation stated,
banked numbers kept), the package docstring, and
`council-brief.md` (supersession note). `COUNCIL.md`: the
verbatim seat responses are left as a historical record; an
errata block at the top withdraws the "rigorously derived /
provably safe / theorem-proving / measurement to proof"
claims by name, and the synthesis item repeating them is
corrected inline. The full-repo semantic-leakage grep
(council item 5) is accounted in §4.

*Measured closure.* Bump construction: status
`SAMPLED_POSITIVE` (the most the samples support), sampled
1.0, B 0.0, true interior margin −1.0, assumptions block
present, no `certified` key/value (asserted recursively in
the regression test). Negative-sample and
allowance-covered cells return `SAMPLED_NEGATIVE` /
`INDETERMINATE` respectively.

*Regression tests.* `TestTP003CertificateSemantics`;
`TestCertificate` updated (see §5).

### TP-001 — precision end to end (High)

*Audit evidence.* `spectrum.margins_mp` converted its
results to float64 at return: a true NEC margin of −1e-4000
came back as **0.0** — a violating margin indistinguishable
from a passing zero. (At dps 50 the eigen-solve itself
cannot resolve 1e-4000 against 1; the construction is
decidable at dps ≈ 4100, where the float boundary was the
sole destroyer.)

*v0.2.0 closure* (commit `408f852`). `margins_mp` returns
mpf values end to end (rho, p_all, four margins). The only
sanctioned float boundary is `spectrum.margins_to_floats`,
documented as a lossy presentation helper (sub-1e-308
magnitudes collapse to ±0.0; −1e-4000 becomes −0.0, which
compares equal to 0.0). The two in-repo consumers that
floated margins on the audit path — `frontend.audit_metric`
and `tcov.point_read_mp` — now propagate mpf margins.

*Measured closure* (dps 4100, That = diag(1, −1−1e-4000, 0, 0)):
all four margins return as mpf at −1.0e-4000 (within
1e-4080, the eigensolver's working-precision roundoff);
the positive twin stays positive; `mp.nstr` serialisation
round-trips exactly; downstream min-aggregation keeps the
sign; the lossy helper is the only place the value becomes
0.0. This covers council item 3 (full-pipeline precision:
sub-float margins, values around zero, round trip,
aggregation) as regression tests.

*Regression tests.* `TestTP001Precision` (5 tests).

### TP-002 — the true frame (High)

*Audit evidence.* For the metric with spatial block
γ = [[2,1,0],[1,1,0],[0,0,1]] (lapse 1, no shift, n along
x), v0.1.0's `frame_mp_true` legs have orthonormality
defect **0.35355339059327376220042218105242451964241796884424**
(= 0.5/√2): the tangential legs were normalised in g but
never orthogonalised against the radial leg in g.
`frontend.audit_metric` computed `frame_error` and returned
it without gating.

*v0.2.0 closure* (commit `17b02ce`). The frame is built by
metric Gram–Schmidt over the spatial block
(`frame_mp_true_checked` returns the frame plus
diagnostics): each orthogonalisation step is
conditioning-checked (a leg surviving at ≤ 10^(−dps/3) of
its seed's squared norm refuses), the lapse must be
positive and not cancellation-swamped, a non-spacelike seed
(isotropic pivot) refuses, and the finished frame must pass
its own orthonormality check at 10^(−dps/2). Unsafe
constructions raise `frames.FrameError`.
`frontend.audit_metric` catches it and returns
`frame_status: 'FRAME_INVALID'` with margins None and
reason `'frame_invalid'`; on success `frame_status: 'OK'`.

*Measured closure.* Audit construction: frame_error
**2.67e-51** at dps 50 (leg ratios 1.0, 0.5, 1.0).
Nearly-parallel legs (γ eigenvalues 2 and 2e-30), a
singular spatial block, and an indefinite spatial block
(isotropic pivot) all raise `FrameError`; the front end
returns FRAME_INVALID with no margins on the
nearly-parallel metric. This covers the conditioning
refinement and council item 2's constructible cases, and
Gemini's null-pivot attack (the indefinite-block test).

*Regression tests.* `TestTP002Frames` (6 tests).

### TP-004 — classification under boosts (Medium)

*Audit evidence.* The rest tensor That0 = diag(4, 1, 2, 3)
(margins NEC 5, WEC 4, SEC 5, DEC 1) has exactly
boost-invariant margins, and v0.1.0 returned them for
rapidities 0–30 — but at rapidity 40 the classification
flipped to `typeI: False`. The audit also established the
SEC convention difference: this library's SEC margin is the
minimum slack across the SEC inequalities (5 here), not
ρ + Σp (10).

*Diagnosis* (measured in the repair build). The eigenvalues
stay invariant; the failure is the eigenvector eta-norm
test. mpmath returns Euclidean-normalised eigenvectors, so
the timelike eigenvector's eta-norm — whose SIGN is
boost-invariant — shrinks like −2e^(−2y) under the
renormalisation (y=30: −1.75e-26; y=40: −3.61e-35), while
v0.1.0's tolerance was fixed at scale·1e-30 = 4e-30. Past
y ≈ 34.5 the genuinely timelike eigenvector falls under the
bar. A second failure surfaced on the precision grid at
dps 30/50: spurious complex pairs, and real but confidently
wrong eigenvalues (margins of 1.23e5 in place of 5 at
dps 50, y=35) — the eigensolver's answers for a matrix
whose entries dwarf its eigenvalues.

*v0.2.0 closure* (commit `c6f6167`). Classification is
three-state: `typeI` ∈ {True, False, None} with a
`classification` field (`TYPE_I` / `NOT_TYPE_I` /
`INDETERMINATE`) — the indeterminate state is structurally
distinct (different field values), never a flagged False.
Decidability machinery (shared core for `margins_mp` and
`classify_mp`): the eta-norm's sign is decided against the
norm sum's own rounding scale; the spectrum's reality is
decisive only above √(eps)·(entry scale); eigenvector
residuals are gated; and every decisive result is
cross-checked at dps + 50 — classification change, margin
disagreement beyond the conditioning scale
U = 10⁶·eps·mscale²/scale, or (in the ill-conditioned
regime) U exceeding the smallest margin all veto to
INDETERMINATE. The cross-check may veto a decisive answer,
never upgrade an undecided one. The SEC convention is
documented in the module docstring.

*Measured closure.* dps 80 (the audit's diagnostic
precision): TYPE_I for y = 0..40, margins invariant —
maximum deviation from (5, 4, 5, 1) is 0.0 (y=0), 9.5e-65
(y=10), 3.3e-47 (y=20), 7.9e-30 (y=30), 3.8e-12 (y=40);
INDETERMINATE at y=60 (`timelike_norm_undecidable`).
Recorded honestly: the margins are invariant to the
conditioning scale, **not bit-exact** under boost — the
audit's "exact" was at printed precision. dps 30/50 grid:
exact where decidable, INDETERMINATE elsewhere, never a
decisive wrong answer and never a bare False. TP-004B
degeneracy sweep (a spatial eigenvalue approaching the
timelike one, gap ε at dps 100): TYPE_I throughout, with
the NEC margin tracking ε exactly at ε = 1e-10, 1e-30,
1e-70. Three-state distinguishability (council item 4) is
asserted across boosts and precisions; cross-instrument
consistency (council item A) is asserted between
`margins_mp`, `classify_mp` and `margins_f64`.

*Regression tests.* `TestTP004Classification` (5 tests),
`TestCrossInstrumentConsistency` (2 tests).

### REL-001 — install identity (Medium)

*Audit evidence.* The pinned v0.1.0 README (line 103) said
`pip install stress-audit`; no `stress-audit` project
exists on PyPI ("Not Found"). The real distribution is
`tensorproof` 0.1.0. (The audit brief's "32 tests" was the
maintainer's error: the pinned suite is 27 tests;
`VERIFICATION.md` was right.)

*v0.2.0 closure* (commit `6775cd0`). README titles the
project tensorproof and installs `tensorproof`;
`pyproject.toml` carries name `tensorproof`, version
0.2.0 and the tensorproof repo URLs; `__version__` is
0.2.0. The import package remains `stress_audit`.

*Measured closure.* Clean venv: wheel
`tensorproof-0.2.0-py3-none-any.whl` built and installed;
`import stress_audit` works; `__version__` and the
installed distribution version both read 0.2.0; the README
quick-start runs verbatim (differenced Schwarzschild:
margins ~1e-13, `derivatives_status: COMPUTED` with the
over-tolerance warning, `classification: TYPE_I`,
`frame_status: OK`); `example_certificate.py` runs on the
installed package; the new status-bearing results
(`cell_certificate`, `classify_mp`) JSON-serialise with
distinguishable status values (council item B).

---

## 2. Suite counts

- v0.1.0 suite: **27 tests**, all passing (baseline
  re-verified on the v0.1.0 tag before repair).
- v0.2.0 suite: **53 tests** (27 original + 26 new in
  `tests/test_audit_regressions.py`), all passing.
  Full run: `Ran 53 tests in 98.704s — OK`.
- No existing test was weakened. Four existing test
  methods were changed, each for a reason named in its
  commit:
  `TestCertificate` (×3 — the `certified` boolean they
  asserted no longer exists; they now assert the
  corresponding statuses, keeping their sampled-value
  assertions) and `TestSpectrum.test_perfect_fluid_mp`
  (comparisons moved from float literals to mpf literals:
  the float literal 0.6 itself differs from 0.6 by 2.2e-17,
  which the mpf return values correctly expose).

## 3. Council review items (not prerequisites for the six closures)

Both external reviewers filed additional attacks after the
original six findings. Per the auditor of record's explicit
distinction, these are review-phase items: recorded here,
implemented only where they overlapped the scoped fixes.

### 3.1 ChatGPT (auditor of record)

1. **TP-005 correlated aliasing (top priority).** A smooth
   perturbation commensurate with BOTH schedules, truly
   different derivative, both schedules agreeing and wrong.
   Pass bar: no false claim of derivative verification;
   downstream must not promote agreement to a pass.
   *Disposition:* the pass bar is met structurally — the
   agreement case is labelled `heuristic` only, no surface
   claims verification, and `audit_metric`'s statuses never
   promote agreement to a pass. A regression *construction*
   is recorded as the first review-phase attack, specified
   as follows. The construction must vanish (to within the
   cross-check's floor at each step) at every sample point
   of the dyadic ladder {±h0·2^−k} and of both golden-ratio
   ladders {±h0·φ^−k}, {±c·h0·φ^−k} while carrying a
   materially different true second derivative at the
   point. Our analysis (recorded as analysis, not proof):
   the ladders are finite (24 + 36 + 36 steps), but their
   points accumulate geometrically at the evaluation point;
   a smooth perturbation vanishing on two incommensurate
   geometric sequences accumulating at 0 is forced flat at
   0 to the order the ladders can probe, and any residual
   derivative below the cross ladder's own floor at its
   finest step is, by construction, inside the reported
   heuristic uncertainty. The Gemini variant (a wave packet
   tuned to the non-dyadic nodes plus a sub-grid interior
   dip against the cell assessment) is the same attack on
   TP-003's instrument and is covered by the same
   disposition: the cell status is a sampled statement
   under stated assumptions, and §3.3 records the gap to
   Gemini's bar. *Status: OPEN (review phase), construction
   specified above.*
2. **TP-002 extended frame attacks** — timelike leg
   approaching null (the lapse gate: alpha2 positive but
   cancellation-swamped refuses), nearly parallel spatial
   legs, poorly conditioned metric, degenerate/singular
   metric: implemented and tested in the TP-002 closure
   (all refuse with FrameError / FRAME_INVALID). Mixed
   time–space components (nonzero shift) are exercised by
   the pre-existing banked frame tests. *Status: closed
   where constructible in this build; the general
   poorly-conditioned family remains a review-phase sweep.*
3. **TP-001 full-pipeline precision** — implemented as
   regression tests in the TP-001 closure (sub-float
   margins both signs, serialisation round trip, downstream
   aggregation; no negative margin becomes a passing zero
   anywhere except the documented lossy helper).
   *Status: closed.*
4. **TP-004 three-state distinguishability** — implemented
   and tested (boost × precision grid). *Status: closed.*
5. **TP-003 semantic leakage** — the wider grep
   (`certif|rigorous|provably|theorem|verified|guarantee`)
   was run over source, docs, examples and generated
   reports; every remaining hit is accounted in §4.
   *Status: closed for this repo's surfaces.*

Plus: **(A)** cross-instrument consistency — implemented as
`TestCrossInstrumentConsistency`. **(B)** clean-env install
+ public API smoke test — implemented and extended in the
REL-001 closure (README quick-start verbatim; statuses
serialisable and distinguishable).

### 3.2 Gemini (second council seat) — attacks

- Combined TP-003/TP-005 wave-packet attack: see §3.1
  item 1 (shared construction, shared disposition).
- TP-002 null tetrad / null dust through Gram–Schmidt:
  the isotropic pivot must abort, never divide by
  near-zero. Implemented: a non-spacelike seed raises
  FrameError (indefinite-spatial-block regression test);
  a singular block raises FrameError rather than dividing.
  *Status: closed for the pivot cases; a true null-dust
  stress tensor through the full pipeline is a review-phase
  item.*

### 3.3 Gemini's stricter TP-003 closure bar — the gap, stated plainly

Gemini's closure demand for TP-003, verbatim from the
council record (`council/gemini-council-reply-2027-01-02.md`):

> "Cell checking cannot be marked "resolved" if it merely
> samples points and outputs a Boolean pass. To close, the
> API must either: (a) Use interval arithmetic (e.g.,
> Arb/`python-flint`) to prove mathematical bounds across
> the whole box; or (b) Explicitly return `INDETERMINATE`
> whenever the Lipschitz bound / mesh granularity ratio
> cannot rule out an interior zero-crossing."

**v0.2.0 does not meet this bar, and this file does not
claim it does.** The shipped semantics are the scoped ones:
assumptions as data, a sampled status, no certification
language anywhere. Under Gemini's option (b) taken
literally, every cell whose sampling cannot rule out an
interior zero-crossing — which, for an arbitrary callable
read, is every cell — would be INDETERMINATE, and the
instrument would return nothing else; under option (a),
closure requires an interval-arithmetic enclosure engine
that v0.2.0 does not have. The gap between the shipped
semantics and this bar is an open review item for the
release decision, recorded here rather than silently
claimed met. Gemini's related characterisation of the
TP-005 repair ("security theater" for replacing schedules
and relabelling) is likewise recorded in the council file;
the maintainer's position is the measured one in §1:
the aliasing cells now return INDETERMINATE with widened,
error-covering estimates, and agreement is never presented
as verification.

### 3.4 Missing defect classes — recorded as open review items (not built)

From Gemini, recorded without implementation in v0.2.0:

- Metric degeneracy / signature singularities at coordinate
  horizons (the frame and classification behaviour as a
  metric approaches a horizon is uncharacterised).
- Jordan-block / Segre Type II–IV non-diagonalisable
  classification (the classifier decides Type I vs
  not-Type-I vs undecidable; it does not type the
  non-Type-I cases).
- Silent precision demotion via numpy/scipy mixing, and
  mpmath global-context mutation under concurrency
  (several v0.2.0 routes set `mp.dps`; concurrent use in
  threads is not guarded).
- Sign-convention / signature-consistency contract checks
  (no automated check that a caller-supplied metric's
  signature matches the (−,+,+,+) convention the spectrum
  assumes; a flipped signature silently inverts the NEC
  reading).

## 4. Semantic-leakage grep — accounting

Grep over the repo (source, docs, examples, verification
scripts; excluding `.git`, build artefacts and this file)
for `certif|rigorous|provably|theorem|verified|guarantee`
after the repair. Every remaining hit is one of:

- The module/function **name** `certificate` /
  `cell_certificate` — kept for API stability; its
  docstring states the result is an assessment, not a
  certificate, and the regression tests assert no
  `certified` key or value exists in any result.
- **Negations and withdrawals**: "does NOT certify",
  "never a certification", the `COUNCIL.md` errata quoting
  the withdrawn claims in order to withdraw them, the
  `council-brief.md` supersession note, the verification
  script's mapping of banked v0.1.0 booleans to statuses,
  and historical narration in tests and in
  `REPAIR_SCOPE_v0.2.md` describing the defect.
- **Factual process statements**: `VERIFICATION.md`
  (the verification record itself), README's "is verified
  separately, on Schwarzschild and FLRW" (describing the
  verification runs), `frames.py`'s "verified against
  frame_tol" (the frame's measured self-check against its
  gate).
- The council record files under `council/` — verbatim
  external reviewers' text, kept as a record; their claims
  are addressed in §3, not endorsed.

No remaining surface claims certification, rigour,
provable safety, theorem-proving, a guarantee, or verified
status for the cell assessment or the differencing
estimates.

## 5. Commits (branch `v0.2.0-repair`, from the v0.1.0 tag)

| Commit | Finding |
|---|---|
| `c460afe` | TP-005 — differencing estimates heuristic, cross-checked, never bounds |
| `52690fe` | TP-003 — sampled assessment semantics; claims corrected |
| `408f852` | TP-001 — mpmath end to end; lossy helper |
| `17b02ce` | TP-002 — metric Gram–Schmidt frame; front-end gate |
| `c6f6167` | TP-004 — three-state classification |
| `22a17ae` | TP-005 follow-up — callable quantisation floor (found by the REL-001 smoke test) |
| `6775cd0` | REL-001 — distribution identity |
| (this commit) | AUDIT_v0.1.0.md + CHANGELOG.md; VERIFICATION.md suite count |

## 6. What remains open

- The auditor's re-run against this branch (the closures
  above are the maintainer's measurements, offered for
  independent re-running; the regression tests encode the
  audit constructions verbatim).
- Gemini's TP-003 bar (§3.3) and the review-phase items in
  §3.1 item 1, §3.2 and §3.4.
- Release (tag / PyPI / merge) — held for the project
  owner's word.
