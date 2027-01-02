# Changelog

## 0.2.0 (unreleased — repair branch, pending external re-audit)

The external audit of v0.1.0 (see `AUDIT_v0.1.0.md`) found
six defects. v0.2.0 is the repair pass; it changes the
*claims and semantics* of the instruments where the audit
showed the old ones were unsupportable, and keeps the
underlying numerics wherever they were sound.

- **TP-005 (differencing).** `frontend.metric_derivatives`
  error estimates are now explicitly heuristic, cross-checked
  against two non-dyadic step schedules at higher precision.
  On disagreement the result is `error_status: 'unresolved'`
  with a widened estimate, and `audit_metric` reports
  `derivatives_status: 'INDETERMINATE'`. Agreement is never
  presented as a bound or as verification. Differenced calls
  are ~4× slower.
- **TP-003 (cell assessment).** `certificate.cell_certificate`
  no longer returns `certified`. It returns a sampled status
  (`SAMPLED_POSITIVE` / `SAMPLED_NEGATIVE` /
  `INDETERMINATE`) with an `assumptions` block carried as
  data. The sampling algebra is unchanged.
- **TP-001 (precision).** `spectrum.margins_mp` returns
  mpmath values end to end; `frontend.audit_metric` and
  `tcov.point_read_mp` propagate mp margins. The new
  `spectrum.margins_to_floats` is the only float boundary
  and is documented as lossy.
- **TP-002 (frames).** `frames.frame_mp_true` is built by
  metric Gram–Schmidt with conditioning checks and raises
  `frames.FrameError` on unsafe constructions;
  `frame_mp_true_checked` returns diagnostics.
  `audit_metric` returns `frame_status: 'FRAME_INVALID'`
  with no margins when construction is unsafe.
- **TP-004 (classification).** `margins_mp` / `classify_mp`
  are three-state: `typeI` may be None with
  `classification: 'INDETERMINATE'`, structurally distinct
  from a physical non-Type-I result. Boosted tensors no
  longer flip classification at the working precision; where
  a classification cannot be decided it says so. The SEC
  margin convention (minimum slack across the SEC
  inequalities) is documented.
- **REL-001 (identity).** The distribution is `tensorproof`
  (README install line fixed); version 0.2.0. The import
  package remains `stress_audit`.

Test suite: 27 → 53 tests, including the six audit
constructions as regression tests in
`tests/test_audit_regressions.py`.

## 0.1.0 (2026-12-25)

Initial release: front end, frames, spectrum, Einstein
cores, tcov route, cell certificate. Audited externally;
see `AUDIT_v0.1.0.md`.
