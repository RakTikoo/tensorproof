# Verification — stress-audit v0.1.0 (stages 1 + 2a)

Every instrument in the package was (a) unit-tested and
(b) re-run against the banked records of the phase it was
transcribed from. A tool that did not reproduce its banked
record was to be fixed or dropped; **none failed** — all
banked reproductions below are exact or at the registered
tolerance of the original record. Harness scripts live in
`verification/` and are re-runnable. Stage 2a added the
metric-callable front end (section 6) and re-ran the
whole stage-1 set afterwards: every stage-1 number below
reproduced identically (banked diffs still 0.0; the
Einstein banked-form controls still 3.8e-16 / 0.0 /
2.1e-16).

Environment: the banked reproductions ran under the warp
programme's interpreter (Python 3.12.3, numpy 2.5.5,
mpmath 1.3.0); the unit suite passes identically under the
system python3 (numpy 1.26.4, mpmath 1.3.0). mp reads at
mp.dps = 50. Phase-tree integrity: after all runs, no file
under the imported phase directories (906/944/982/984/986/
987/993/998/1003) had an mtime newer than the session
start marker — the library was built copy-only.

## 1. tcov (radial-profile stress-energy, mp)

Transcription check: packaged `tcov_mp` vs the original
`p987_lib._tcov_mp987` on identical jets — max |ΔT| = 0.0,
max |Δg| = 0.0.

Banked reproduction (phase 987, `p987_entry.json`,
stage-0 "sound route" records), via packaged
`point_read_mp`:

- All 12 banked probes (β ∈ {0.1363, 1.0}, r from the
  doorway 4.2906185899 to 24.21561858993261): reproduced
  min-margin **diff 0.0**, in BOTH the banked 'radial'
  frame form and the packaged default 'true' frame
  (the two frames agree exactly at these points).
  Example: probe (β=1.0, r=14.025, θ=0): banked
  2.3980606469154773e-4, reproduced identically.
- EC2 break point (β=1.0, r=2.534486842482263,
  θ=2.566787900394463): banked mp min margin
  −4.423889364754593e-11 → reproduced **diff 0.0**,
  Type-I True as banked.

Independent check (not a lineage record):
`verification/verify_tcov_sympy.py` rebuilds the same
metric family in Cartesian coordinates with sympy and
compares Einstein tensors on generic polynomial/rational
profiles at β=0.7: **max rel dev 3.653e-11** (the residual
is sympy's float evaluation of a large symbolic
expression; the packaged side is exact rational jets).
Analytic anchors in the unit suite: Schwarzschild (m = M
with the true lapse jets) gives max |T| < 1e-40;
Minkowski gives exactly 0; constant-m with a flat lapse
is correctly NOT vacuum (max |T| = 0.00195 at the test
point — the family separates lapse from mass profile).

## 2. frames + spectrum (true frame, Type-I, D3)

Banked reproduction (phase 998 stage-0 verification,
`p998_stage0_verification.json`, V3): at the R_NUC
island-pert point (β=1.25, direction 0), with Tcov from
the packaged route:

- D3 fully-true frame: banked 576.7004671775211 →
  reproduced **diff 0.0**.
- D3 hybrid (metric) frame: banked 1173.0204282453778 →
  reproduced **diff 0.0**.

The two values differing by ~2× on the same tensor is
the I-993-1 frame effect, preserved deliberately.

Supporting fresh cross-check (phase 998's V1 form; the
banked V1 record itself was 8.5e-15 on its own point
set): packaged `margins_f64` vs packaged `margins_mp`
on the island point's true-frame That agree to max abs
diff **2.4e-15**, Type-I verdicts equal.

Unit anchors: perfect-fluid margins exact in both
implementations; a complex eigenvalue pair is refused
Type-I; cubic discriminant exact on a diagonal block;
both mp frames orthonormal to <1e-42 when they should
be, and the metric frame measurably NOT orthonormal
(Phi) on a wrapped metric; `check_frame_mp` separates
the two (error > 0.1 vs < 1e-42 at Phi = 1.4).

## 3. einstein (time-dependent Einstein core)

Banked-form controls (phase 1003 stage 1,
`p1003_stage1.json`), re-run fresh against the packaged
code by `verification/verify_einstein_banked.py`:

- V-b1 form (FLRW margins vs analytic, dust / radiation
  / de Sitter at t = 0.8, 1.7): worst rel err
  **3.8e-16** (banked 1.39e-17; the packaged chain's
  extra float→mp frame conversion accounts for the
  difference in the last digits — same form, roundoff
  scale). Note: the read must use the TRUE frame here —
  FLRW's spatial metric a²δ has tangential eigenvalue
  a² ≠ 1, which is exactly the metric-frame trap.
- V-c form (static reduction vs a stationary-only core
  on Schwarzschild derivative tensors): max rel dG
  **0.0** (banked 0.0).
- V-b2 form (manufactured time-dependent metric vs
  sympy): max rel dev **2.1e-16** (banked 7.56e-16).

Unit anchors: Schwarzschild G = 0 against sympy
derivative tensors; FLRW dust and de Sitter G against
closed forms; `einstein_mp` matches `einstein_td` to
float64 roundoff on a manufactured metric.

## 4. certificate (margin-variation sampled cell assessment)

Banked reproduction (phase 987 stage 1,
`p987_stage1_partial.json`), via packaged
`cell_certificate` over packaged point reads:

- thin_sec cell, β=0.1363, r ∈ [2.5, 2.51],
  θ ∈ [0, 0.3142] (not positive; dust-scale margins):
  margin leg sampled 3.7619841114737356e-56, B
  1.428889211551491e-33 — **diff 0.0** on both; D leg
  sampled 1.0270238369883877e-27, B
  5.081590766870569e-28 — **diff 0.0**; cell not
  SAMPLED_POSITIVE, as banked (banked verdict False).
- band_left cell, β=1.0, r ∈ [12.3, 12.34],
  θ ∈ [0, 0.3927] (banked positive): margin leg sampled
  1.1150298509837859e-4, B 1.986564776366371e-6 —
  **diff 0.0**; D leg sampled 6.12937507210728e-12, B
  4.597925069132402e-12 — **diff 0.0**; cell
  SAMPLED_POSITIVE, as banked (banked verdict True).

Context from the banked record (not re-run): the full
stage-1 sweep retrodicted 1,534/1,534 banked violation
points with 0 falsifications.

**Limitation (v0.2.0, audit finding TP-003).** The
banked "verdicts" above are the v0.1.0 boolean
`certified`; v0.2.0 replaced it with a sampled status
(see AUDIT_v0.1.0.md). The sampled assessment cannot
rule out variation between its sample and stencil
points: the audit's counterexample field is 1.0 at
every sample and stencil point of the cell
[0, 1] × [0, 1] yet reaches −1.0 at the interior point
(0.2, 0.2), and v0.1.0 returned certified=True with
B = 0.0 on it. The 1,534/1,534 retrodictions are an
empirical record on that corpus, not evidence the
assessment bounds the continuum.

## 5. Unit suite

27 tests (`tests/test_stress_audit.py`, unittest; 21
from stage 1 plus 6 front-end tests), all passing under
both interpreters. Three examples in `examples/` run
clean (Schwarzschild max |T| = 7.1e-54 at 50 digits;
the assessment example returns SAMPLED_POSITIVE for a
gentle field and SAMPLED_NEGATIVE for a dipping one; the front-end example prints
its differencing estimate alongside the read).

*v0.2.0 update:* the suite is now **53 tests** — the 27
above plus 26 audit-regression tests in
`tests/test_audit_regressions.py` (the six v0.1.0 audit
constructions and the v0.2.0 semantics tests; see
`AUDIT_v0.1.0.md`). Full run: 53 tests, all passing.
Four of the 27 were reworded for the v0.2.0 semantics
(the three certificate status assertions and the
mpf-literal comparisons in the spectrum test), each
with the reason recorded in its commit.

## 6. frontend (metric-callable front end, stage 2a)

Verified by `verification/verify_frontend.py` on two
standard spacetimes through BOTH derivative paths
(mp-valued metric callables, dps = 50). The front end
is additive: it orchestrates `einstein_mp`, the TRUE
frame and `margins_mp`, and touches none of them.

**Supplied-derivative path** (no differencing anywhere):
the front end's G is the core's G — deviation from
`einstein_mp` fed the same derivative tensors directly
is **0.0** on all three cases below.

- Schwarzschild (M = 1) at (0, 5, π/3, 1): max |G| =
  9.9e-52, all four margins −1.4e-54 — vacuum at
  working precision, the same anchor behaviour as the
  tcov route's Schwarzschild read (section 1). Frame
  orthonormality defect 2.7e-51.
- FLRW dust (a = t^(2/3)) at t = 0.8: margins vs the
  analytic V-b1 values, worst rel err **1.7e-16** —
  the float64 scale of the comparison values
  themselves (the margins pass through float on the
  way out, as everywhere in this package).
- FLRW radiation (a = t^(1/2)) at t = 0.8: worst rel
  err **0.0** against the same analytic form.

**Differenced path** (derivatives from `g` alone;
Richardson extrapolation, step halving, safety factor
2). The reported estimates against the ACTUAL max
deviation of the differenced derivative tensors from
the supplied ones — the estimate must bracket the
deviation, and does on every case:

| case | est dg | actual | est d2 | actual |
|---|---|---|---|---|
| Schwarzschild | 5.3e-31 | 1.8e-32 | 2.1e-31 | 7.0e-33 |
| FLRW dust | 3.8e-33 | 1.3e-34 | 5.8e-33 | 1.4e-34 |
| FLRW radiation | 3.4e-48 | 2.7e-51 | 1.4e-46 | 5.9e-48 |

Audit-level agreement between the paths: max |ΔG| =
9.0e-33 (Schwarzschild; margin deviation 9.3e-36),
4.2e-34 (dust), 5.9e-48 (radiation) — each below the
larger derivative estimate of its case. All three
cases are `within_tol` at the default `diff_tol`
1e-12.

One honest entry: on FLRW radiation the true d2
entries vanish identically (a² = t is linear), so the
differenced sequence sits at the evaluation-roundoff
floor, and the bare Richardson residual (3.2e-48)
UNDERSTATED the actual deviation (5.9e-48) — the
successive extrapolations wander around the true
value there instead of converging to it. The shipped
estimate therefore floors each stencil's residual by
its roundoff amplification K·eps·S/h^p (K = 16); with
the floor, the radiation d2 estimate is 1.4e-46 and
brackets, as the table shows. The floor assumes the
callable evaluates at working precision.

The float64 floor is visible, as documented: the same
Schwarzschild point through a float64 numpy callable
gives max |G| = 5.5e-11 (pure differencing noise on a
vacuum), an estimate of 1.9e-9 on d2, and — the
estimate exceeding the default tolerance — the plain
`diff_warning` with `within_tol = False`. The result
is still returned; it is flagged, not hidden. Forcing
an impossible tolerance (1e-40) on an mp callable
flags the same way, and supplying exactly one of
(dg, ddg) raises instead of mixing paths silently —
both behaviours are unit-tested.

## Rejected during selection (not shipped)

- **assembly_carr / assembly_cpl** (carrier-line
  phases): assemble one specific four-sector scalar
  model's residual rows; inseparable from that model's
  packed contexts (built by three other phase-specific
  libraries). Model-specific tooling, not a general
  instrument. The general lesson they carry (never feed
  float extra blocks into an mp FD Jacobian) is a
  documentation note, not code.
- The lineage FD Einstein route (`einstein_at`):
  superseded by the derivative-tensor core (einstein).
- Phase-998 wrapper layer and phase-987 spend plumbing /
  metric builders / exact-at-radius helpers: thin
  wrappers and phase scaffolding; their substance is
  included via frames/spectrum/tcov.
