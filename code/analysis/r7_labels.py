"""Smaller label budgets and a supervised reference point (review round 7).

Reviewer 2 asks where CEF sits between zero-shot and few-shot: extend the
validation-label budget below 10%, and compare with a supervised classifier that
sees exactly the same labeled images and the same frozen embeddings.

  fractions 1% and 2%   the nested class-stratified subsets of reviewer_experiments.labels,
                        continued downward; CEF and tuned ZLaP are reselected on the subset
  Logistic regression   multinomial, L2, fitted on the labeled subset only, with the
                        regularization strength chosen by cross-validation inside that
                        subset, evaluated on the same test pool

Writes to results/supplementary/r7_labels/, leaving the published
reviewer_revision outputs untouched.

    python r7_labels.py --phase labels --workers 8
    python r7_labels.py --phase supervised
"""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ.setdefault(_k, '2')

import numpy as np
import pandas as pd

import current_cef_experiments as core
import reviewer_experiments as rx
from current_cef_experiments import ROOT, Experiment, GRAPH, ZERO, metrics, sha

OUT = ROOT / 'results' / 'supplementary' / 'r7_labels'
FRACTIONS = [0.01, 0.02]
# The published budgets, reproduced here so the curve can be drawn from one file.
PUBLISHED = ROOT / 'results' / 'supplementary' / 'reviewer_revision' / 'labels_per_seed.csv'
SEEDS = [42, 43, 44, 45, 46]


def labeled_subset(e, seed, frac):
    """The same nested, class-stratified subset rule as the published runs."""
    rng = np.random.default_rng(71000 + seed)
    yy = e.y[e.vi]
    return np.concatenate([rng.permutation(np.flatnonzero(yy == c))[:max(1, int(np.ceil((yy == c).sum() * frac)))]
                           for c in range(e.c)])


def labels(args):
    job, seed = args
    ident = rx.identity(job, seed)
    e = Experiment(job, seed)
    original_metric = core.metrics
    for frac in FRACTIONS:
        dest = OUT / 'labels' / f'{ident}_{frac}.json'
        if dest.exists():
            continue
        subset = labeled_subset(e, seed, frac)
        e.memo, e.ev = {}, {}

        def masked(a, y, c, _subset=subset):
            return original_metric(a[_subset], y[_subset], c) if len(y) == len(e.vi) else original_metric(a, y, c)

        core.metrics = masked
        sel = e.select()
        gz = max(GRAPH, key=lambda g: e.vm('phrase', e.cfg(g, ZERO)))
        sf = OUT / 'selections' / f'{ident}_labels_{frac}.json'
        rx.dump(sf, dict(selection=sel, zlap_graph=gz, label_indices=e.vi[subset].tolist(),
                         fraction=frac, test_labels_used=False))
        core.metrics = original_metric
        a = rx.chosen_score(e, sel, 'test')
        z = e.lp('test', gz, e.cosine('test'))
        rows = [dict(dataset=job['dataset'], backbone=job['backbone'], seed=seed, fraction=frac,
                     n_labeled=len(subset), method=m, **metrics(v, e.y[e.ti], e.c))
                for m, v in [('CEF', a), ('ZLaP', z)]]
        rx.dump(dest, dict(rows=rows, selection_sha256=sha(sf)))
        print('labels', ident, frac, len(subset), flush=True)


def supervised(args):
    """Logistic regression on the frozen embeddings, same labeled images as above."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, GridSearchCV
    job, seed = args
    ident = rx.identity(job, seed)
    dest = OUT / 'supervised' / f'{ident}.json'
    if dest.exists():
        return
    e = Experiment(job, seed)
    rows = []
    for frac in FRACTIONS + [0.1, 0.25, 0.5, 1.0]:
        subset = labeled_subset(e, seed, frac)
        Xtr, ytr = e.X[e.vi][subset], e.y[e.vi][subset]
        counts = np.bincount(ytr, minlength=e.c)
        grid = {'C': [0.01, 0.1, 1.0, 10.0, 100.0]}
        base = LogisticRegression(max_iter=2000, multi_class='multinomial')
        if counts.min() >= 3:                      # cross-validate inside the labeled set
            folds = int(min(3, counts[counts > 0].min()))
            search = GridSearchCV(base, grid, cv=StratifiedKFold(folds, shuffle=True, random_state=0),
                                  scoring='balanced_accuracy', n_jobs=1)
            search.fit(Xtr, ytr)
            model, C = search.best_estimator_, search.best_params_['C']
        else:                                      # too few labels to validate: fixed default
            model, C = base.set_params(C=1.0).fit(Xtr, ytr), 1.0
        pred = model.predict(e.X[e.ti])
        recall = [float((pred[e.y[e.ti] == i] == i).mean()) for i in range(e.c) if (e.y[e.ti] == i).any()]
        rows.append(dict(dataset=job['dataset'], backbone=job['backbone'], seed=seed, fraction=frac,
                         n_labeled=len(subset), method='Logistic regression', C=C,
                         bAcc=float(np.mean(recall)), top1=float((pred == e.y[e.ti]).mean())))
        print('supervised', ident, frac, len(subset), f"bAcc {100*rows[-1]['bAcc']:.2f}", flush=True)
    rx.dump(dest, dict(rows=rows))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--phase', choices=['labels', 'supervised'], required=True)
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    (OUT / a.phase).mkdir(parents=True, exist_ok=True)
    tasks = [(j, s) for j in rx.refs() for s in SEEDS]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        list(pool.map(labels if a.phase == 'labels' else supervised, tasks))
    rows = []
    for f in sorted((OUT / a.phase).glob('*.json')):
        rows.extend(json.loads(f.read_text())['rows'])
    pd.DataFrame(rows).to_csv(OUT / f'{a.phase}_per_seed.csv', index=False)
    print('wrote', OUT / f'{a.phase}_per_seed.csv', len(rows), 'rows')


if __name__ == '__main__':
    main()
