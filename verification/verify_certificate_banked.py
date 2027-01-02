"""Banked reproduction: the packaged sampled cell
assessment vs two banked cells of phase 987 stage 1
(p987_stage1_partial.json): the first thin_sec /
beta=0.1363 cell (not positive; dust-scale margins) and
the first banked-positive band_left / beta=1.0 cell.

The banked records predate v0.2.0 and carry a boolean
'certified' (the v0.1.0 semantics, withdrawn by the
TP-003 audit finding); the comparison below maps
banked certified=True to the v0.2.0 status
SAMPLED_POSITIVE and certified=False to
not-SAMPLED_POSITIVE, and compares the sampled minima
and allowances numerically as before.

The point read is the packaged point_read_mp in the
987 banked form (frame='radial') on the lineage member
jets, with a cache (the banked route cached identically).
Run with the warp venv python.
"""
import json
import sys

sys.path.insert(0, '/home/hatch/workspace/warp-pilot/phase987/work')
sys.path.insert(0, '/home/hatch/workspace/warp-library')

from mpmath import mp  # noqa: E402
mp.dps = 50

import p987_lib as S987  # noqa: E402
from stress_audit import certificate, tcov  # noqa: E402

builder = S987.build_member()
PROFILES = {
    'a': lambda r: builder.carrier('_a').eval_mp(r, mp),
    'm': lambda r: builder.carrier('_m').eval_mp(r, mp),
    'S': lambda r: builder.carrier('_S').eval_mp(r, mp),
    'sigma': lambda r: builder.carrier('_sigma').eval_mp(r, mp),
}
_CACHE = {}


def read(beta, r, theta):
    key = (float(beta), float(r), float(theta))
    if key not in _CACHE:
        _CACHE[key] = tcov.point_read_mp(
            PROFILES, beta, r, theta, frame='radial')
    return _CACHE[key]


partial = json.load(open(
    '/home/hatch/workspace/warp-pilot/phase987/results/'
    'p987_stage1_partial.json'))['windows']

targets = []
targets.append(partial['thin_sec:0.1363']['cells'][0])
for c in partial['band_left:1.0']['cells']:
    if c['certified']:
        targets.append(c)
        break

for banked in targets:
    got = certificate.cell_certificate(
        read, banked['beta'], banked['r_lo'],
        banked['r_hi'], banked['th_lo'], banked['th_hi'])
    print(f"cell beta={banked['beta']} "
          f"r=[{banked['r_lo']}, {banked['r_hi']}] "
          f"th=[{banked['th_lo']:.4f}, {banked['th_hi']:.4f}]")
    for leg in ('m', 'D'):
        b = banked['legs'][leg]
        g = got['legs'][leg]
        ds = (None if b['sampled'] is None
              else abs(g['sampled'] - b['sampled']))
        dB = (None if b['B'] is None
              else abs(g['B'] - b['B']))
        print(f"  leg {leg}: banked sampled={b['sampled']} "
              f"B={b['B']} cert={b['certified']} | "
              f"repro sampled={g['sampled']} B={g['B']} "
              f"status={g['status']} | diffs sampled={ds} "
              f"B={dB}")
    print(f"  positive: banked certified "
          f"{banked['certified']} repro status "
          f"{got['status']} "
          f"(match: {(got['status'] == 'SAMPLED_POSITIVE')"
          f" == bool(banked['certified'])})")
