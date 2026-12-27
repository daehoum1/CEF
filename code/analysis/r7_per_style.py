"""Per-style recall of CEF and tuned ZLaP from the recovered predictions (Reviewer 2, optional idea)."""
import json
import numpy as np, pandas as pd
from r7_artist_overlap_v2 import ROOT, PRED, AUDIT
rows = []
audit = pd.read_csv(AUDIT)
for j in json.loads((ROOT / 'analysis/r4_cache/manifest.json').read_text()):
    ds = j['dataset']
    names = [str(x) for x in np.load(ROOT / 'analysis/r4_cache' / j['file'], allow_pickle=True)['class_names']]
    named = audit[audit.dataset == ds].groupby('style').is_named_reference.sum()
    for seed in range(42, 47):
        p = np.load(PRED / f"{ds}_{j['tag']}_{seed}.npz")
        for c, n in enumerate(names):
            m = p['labels'] == c
            rows.append(dict(dataset=ds, backbone=j['backbone'], seed=seed, style=n, named=int(named[n]),
                             zlap=(p['zlap'][m] == c).mean(), cef=(p['cef'][m] == c).mean()))
out = ROOT / 'results/supplementary/r7_per_style'; out.mkdir(exist_ok=True)
pd.DataFrame(rows).to_csv(out / 'per_style.csv', index=False); print(len(rows), 'rows')
