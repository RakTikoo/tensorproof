"""Banked reproduction: the true adapted frame + D3 read
vs phase 998 stage 0's V3 record (p998_stage0_
verification.json): at the R_NUC island-pert point
(beta=1.25, dir 0), D3 in the fully-true frame was
banked at 576.7004671775211 and in the hybrid (metric)
frame at 1173.0204282453778.

Tcov comes from the packaged tcov_mp on the packaged
member jets (lineage builder + phase 993's pert wrapper,
read-only); the frames and the D3 read are the packaged
ones.  Run with the warp venv python.
"""
import json
import os
import sys

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_RECORDS_ROOT = os.environ.get('STRESS_AUDIT_RECORDS_ROOT')
_RESULTS_DIR = (os.path.join(_RECORDS_ROOT, 'phase998', 'results')
                if _RECORDS_ROOT else '')
if not _RECORDS_ROOT or not os.path.isdir(_RESULTS_DIR):
    print('banked records are not available; this check is skipped.')
    sys.exit(0)

sys.path.insert(0, os.path.join(_RECORDS_ROOT, 'phase993', 'work'))
sys.path.insert(0, os.path.join(_RECORDS_ROOT, 'phase987', 'work'))
sys.path.insert(0, _REPO_ROOT)

from mpmath import mp  # noqa: E402
mp.dps = 50

import p993_lib as L993  # noqa: E402
from tensorproof import frames, spectrum, tcov  # noqa: E402

builder = L993._PertBuilder(L993.builder_member(),
                            L993.ISLAND)
PROFILES = {
    'a': lambda r: builder.carrier('_a').eval_mp(r, mp),
    'm': lambda r: builder.carrier('_m').eval_mp(r, mp),
    'S': lambda r: builder.carrier('_S').eval_mp(r, mp),
    'sigma': lambda r: builder.carrier('_sigma').eval_mp(r, mp),
}
beta = 1.25
r = L993.R_NUC
pt = (L993.DIRS26[0] * float(r))
pt = [float(v) for v in pt]
Tcov, g, loc = tcov.tcov_mp(PROFILES, beta, pt)
n = loc['n']

F_true = frames.frame_mp_true(g, n)
That_true = F_true.T * Tcov * F_true
That_true = (That_true + That_true.T) / 2
D3_true = float(spectrum.cubic_disc_mp(
    spectrum.block_of_mp(That_true)))

F_met = frames.frame_mp_metric(g, n)
That_hyb = F_met.T * Tcov * F_met
That_hyb = (That_hyb + That_hyb.T) / 2
D3_hyb = float(spectrum.cubic_disc_mp(
    spectrum.block_of_mp(That_hyb)))

banked = json.load(open(
    os.path.join(_RESULTS_DIR, 'p998_stage0_verification.json')))['V3_island_D3']
print('banked D3_fully_true ', banked['D3_fully_true'])
print('repro  D3_fully_true ', D3_true,
      'diff', abs(D3_true - banked['D3_fully_true']))
print('banked D3_hybrid     ', banked['D3_hybrid'])
print('repro  D3_hybrid     ', D3_hyb,
      'diff', abs(D3_hyb - banked['D3_hybrid']))

# Supporting fresh cross-check (not a banked record):
# the packaged f64 margins vs the packaged mp margins on
# this point's true-frame That -- the phase-998 V1 form
# (banked max abs diff 8.5e-15 on its own point set).
import numpy as np  # noqa: E402
That_np = np.array([[float(That_true[i, j])
                     for j in range(4)] for i in range(4)])
mg_mp = spectrum.margins_mp(That_true)
mg_f64 = spectrum.margins_f64(That_np)
diffs = {k: abs(float(mg_f64[k]) - mg_mp[k])
         for k in ('nec', 'wec', 'sec', 'dec')
         if mg_mp.get(k) is not None}
print('fresh V1-form cross-check (f64 vs mp margins):',
      'typeI mp', mg_mp.get('typeI'), 'f64',
      bool(mg_f64['typeI']), 'max abs diff',
      max(diffs.values()) if diffs else None)
