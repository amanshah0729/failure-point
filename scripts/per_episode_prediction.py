import sys, json; sys.path.insert(0,'src')
import numpy as np
from pathlib import Path
from sklearn.metrics import roc_auc_score

EARLY = 20   # first chunk only -- before failure can have manifested
rows = []
for d in sorted(Path('runs/battery').glob('*_t*')):
    trials = {json.loads(l)['key']: json.loads(l) for l in (d/'trials.jsonl').open()}
    arr = d/'arrays'
    ctrl = {}
    for k, r in trials.items():
        if r['axis_name'] == 'control':
            f = arr/f"{k}.npz"
            if f.exists(): ctrl[r['seed']] = np.load(f)['actions']
    for k, r in trials.items():
        if r['axis_name'] == 'control': continue
        f = arr/f"{k}.npz"
        if not f.exists() or r['seed'] not in ctrl: continue
        a = np.load(f)['actions']; c = ctrl[r['seed']]
        n = min(EARLY, len(a), len(c))
        if n < 5: continue
        dev = float(np.linalg.norm(a[:n]-c[:n], axis=1).mean())
        rows.append(dict(task=d.name, axis=r['axis_name'], seed=r['seed'],
                         dev=dev, fail=int(not r['success'])))

import collections
print('trials with a matched control: %d across %d tasks' % (len(rows), len({r['task'] for r in rows})))
dev = np.array([r['dev'] for r in rows]); fail = np.array([r['fail'] for r in rows])
print('failure rate: %.0f%%' % (100*fail.mean()))
print()
print('=== 1. POOLED (can it separate failures at all?) ===')
print('  AUC = %.3f' % roc_auc_score(fail, dev))

print()
print('=== 2. WITHIN-AXIS (the honest test: does it beat just knowing the axis?) ===')
per_axis=collections.defaultdict(list)
for r in rows: per_axis[r['axis']].append(r)
aucs=[]
for ax, rs in sorted(per_axis.items()):
    f=np.array([r['fail'] for r in rs]); v=np.array([r['dev'] for r in rs])
    if 0 < f.mean() < 1:
        a=roc_auc_score(f,v); aucs.append(a)
        print('  %-11s n=%3d  fail=%2.0f%%  AUC=%.3f' % (ax,len(rs),100*f.mean(),a))
    else:
        print('  %-11s n=%3d  fail=%2.0f%%  (no variance)' % (ax,len(rs),100*f.mean()))
print('  mean within-axis AUC = %.3f' % np.mean(aucs))

print()
print('=== 3. WITHIN TASK x AXIS (strictest: same task, same perturbation) ===')
cell=collections.defaultdict(list)
for r in rows: cell[(r['task'],r['axis'])].append(r)
ca=[]
for k,rs in cell.items():
    f=np.array([r['fail'] for r in rs]); v=np.array([r['dev'] for r in rs])
    if 0 < f.mean() < 1 and len(rs)>=8: ca.append(roc_auc_score(f,v))
print('  cells with both outcomes: %d' % len(ca))
print('  mean AUC = %.3f  median = %.3f' % (np.mean(ca), np.median(ca)))
from scipy.stats import wilcoxon
print('  Wilcoxon vs 0.5: p=%.4f' % wilcoxon(np.array(ca)-0.5).pvalue)
