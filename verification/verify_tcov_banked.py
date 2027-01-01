"""Banked reproduction: packaged tcov point reads vs
phase 987's banked stage-0 records (p987_entry.json).

The member jets come from the lineage builder (read-only
imports; nothing in the phase tree is called that charges
spend -- the packaged read path is used throughout).
Run with the warp venv python.
"""
import json
import os
import sys

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_RECORDS_ROOT = os.environ.get('STRESS_AUDIT_RECORDS_ROOT')
_RESULTS_DIR = (os.path.join(_RECORDS_ROOT, 'phase987', 'results')
                if _RECORDS_ROOT else '')
if not _RECORDS_ROOT or not os.path.isdir(_RESULTS_DIR):
    print('banked records are not available; this check is skipped.')
    sys.exit(0)

sys.path.insert(0, os.path.join(_RECORDS_ROOT, 'phase987', 'work'))
sys.path.insert(0, _REPO_ROOT)

from mpmath import mp  # noqa: E402
mp.dps = 50

import p987_lib as S987  # noqa: E402
from tensorproof import tcov  # noqa: E402

builder = S987.build_member()
PROFILES = {
    'a': lambda r: builder.carrier('_a').eval_mp(r, mp),
    'm': lambda r: builder.carrier('_m').eval_mp(r, mp),
    'S': lambda r: builder.carrier('_S').eval_mp(r, mp),
    'sigma': lambda r: builder.carrier('_sigma').eval_mp(r, mp),
}

entry = json.load(open(
    os.path.join(_RESULTS_DIR, 'p987_entry.json')))
s0 = entry['stage0_first_run']

rows = []
for p in s0['probes']:
    rec_r = tcov.point_read_mp(PROFILES, p['beta'], p['r'],
                               p['theta'], frame='radial')
    rec_t = tcov.point_read_mp(PROFILES, p['beta'], p['r'],
                               p['theta'], frame='true')
    banked = p['min_margin_sound']
    rows.append({
        'beta': p['beta'], 'r': p['r'], 'theta': p['theta'],
        'banked_min_margin': banked,
        'radial_min_margin': rec_r['min_margin'],
        'true_min_margin': rec_t['min_margin'],
        'diff_radial': (None if banked is None
                        or rec_r['min_margin'] is None
                        else abs(rec_r['min_margin'] - banked)),
        'diff_true': (None if banked is None
                      or rec_t['min_margin'] is None
                      else abs(rec_t['min_margin'] - banked)),
        'typeI_banked': p['typeI_sound'],
        'typeI_radial': rec_r['typeI'],
        'typeI_true': rec_t['typeI'],
    })
    print(f"probe b={p['beta']} r={p['r']} th={p['theta']:.4f} "
          f"banked={banked} radial_diff={rows[-1]['diff_radial']} "
          f"true_diff={rows[-1]['diff_true']}")

ec2 = s0['EC2_break_reproduction']
rec = tcov.point_read_mp(PROFILES, ec2['beta'], ec2['r'],
                         ec2['theta'], frame='radial')
print('EC2 banked mp_min_margin', ec2['mp_min_margin'],
      'reproduced', rec['min_margin'],
      'diff', abs(rec['min_margin'] - ec2['mp_min_margin']),
      'typeI', rec['typeI'], 'banked typeI', ec2['mp_typeI'])

out = {'probes': rows,
       'EC2': {'banked': ec2['mp_min_margin'],
               'reproduced': rec['min_margin'],
               'diff': abs(rec['min_margin']
                           - ec2['mp_min_margin']),
               'typeI': rec['typeI']}}
print(json.dumps({'max_probe_diff_radial':
                  max(r['diff_radial'] for r in rows
                      if r['diff_radial'] is not None),
                  'max_probe_diff_true':
                  max(r['diff_true'] for r in rows
                      if r['diff_true'] is not None),
                  'EC2_diff': out['EC2']['diff']}))
