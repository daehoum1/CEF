"""Upper bound for logistic regression at 1% and 2% labels (diagnostic for r7_probe_v2).

With one labeled image in a style, cross-validation is impossible and r7_probe_v2 falls
back to C=100, which is not favorable to the baseline. Here C is chosen on the TEST labels
of each run. This is an oracle, reported only as a bound; no method in the paper is
selected this way. Writes results/supplementary/r7_lr_bound/per_seed.csv.
"""
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
import r7_probe_v2 as r
from r7_labels import labeled_subset, SEEDS
OUT = r.ROOT / 'results/supplementary/r7_lr_bound'
CS = [1e-2, 1e-1, 1., 10., 100., 1e3]


def run(a):
    job, seed = a
    e = r.Experiment(job, seed); rows = []
    for f in (.01, .02):
        i = labeled_subset(e, seed, f); X, y = e.X[e.vi][i], e.y[e.vi][i]; m = None
        for C in CS:
            m = r.lr(X, y, C, m)
            rows.append(dict(dataset=job['dataset'], backbone=job['backbone'], seed=seed, fraction=f, C=C,
                             bAcc=r.bacc(m.predict(e.X[e.ti]), e.y[e.ti], e.c)))
    return rows


if __name__ == '__main__':
    tasks = [(j, s) for j in r.rx.refs() for s in SEEDS]
    with ProcessPoolExecutor(4, mp_context=mp.get_context('spawn')) as p:
        d = pd.DataFrame([x for rows in p.map(run, tasks) for x in rows])
    assert len(d) == 40 * 2 * len(CS)
    OUT.mkdir(exist_ok=True); d.to_csv(OUT / 'per_seed.csv', index=False)
    k = ['dataset', 'backbone', 'seed', 'fraction']
    print((d.groupby(k).bAcc.max().groupby(['dataset', 'fraction']).mean() * 100).round(2).to_dict())
    print((d.groupby(['dataset', 'fraction', 'C']).bAcc.mean().unstack() * 100).round(1).to_string())
    print(d.groupby(k).bAcc.max().groupby(['dataset', 'backbone', 'fraction']).mean().mul(100).round(1).unstack().to_string())
