"""Tip-Adapter at every label budget, corrected (Reviewer 2 comment 1).

Replaces the Tip-Adapter rows of r7_probe_v2, whose recovered logit scale was NaN when an
image had two tied classes (MP100k MetaCLIP and possibly others), and whose alpha was
selected at the edge of its grid. The scale is now the median over finite rows and must
reproduce the cached scores; alpha reaches 1e4 and beta 100. Labeled subsets, folds and
the no-CV default (alpha 1, beta 5.5) are the same as in r7_probe_v2. Test labels only score.
"""
import os
for _k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ.setdefault(_k, '2')
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
import reviewer_experiments as rx
from current_cef_experiments import ROOT, Experiment
from r7_labels import labeled_subset, SEEDS
from r7_probe_v2 import FRACTIONS, bacc

OUT = ROOT / 'results/supplementary/r7_tip'
ALPHAS, BETAS = [0., .1, .5, 1., 2., 5., 10., 30., 100., 300., 1e3, 1e4], [1., 5.5, 10., 20., 50., 100.]


def logit_scale(Y, cos):
    order = cos.argsort(1); r = np.arange(len(cos)); a, b = order[:, -1], order[:, -2]
    with np.errstate(all='ignore'):
        v = (np.log(Y[r, a]) - np.log(Y[r, b])) / (cos[r, a] - cos[r, b])
    s = float(np.median(v[np.isfinite(v)]))
    z = np.exp(s * (cos - cos.max(1, keepdims=True))); z /= z.sum(1, keepdims=True)
    assert np.isfinite(s) and np.abs(z - Y).max() < 1e-2, f'scale {s} does not reproduce the cached scores'
    return s


def cache_scores(Xq, X, y, c, beta, torch):
    aff = torch.exp(-beta * (1 - Xq @ X.T))
    onehot = torch.nn.functional.one_hot(y, c).to(aff.dtype)
    return aff @ (onehot / onehot.sum(0).clamp(min=1)) * (len(y) / c)


def run(args):
    import torch
    job, seed = args
    dest = OUT / 'runs' / f'{rx.identity(job, seed)}.json'
    if dest.exists():
        return
    e = Experiment(job, seed); c = e.c
    Xv, yv, Xt, yt = e.X[e.vi], e.y[e.vi], e.X[e.ti], e.y[e.ti]
    s = logit_scale(e.Y[e.vi], Xv @ e.clf.T)
    T = lambda a: torch.as_tensor(a, dtype=torch.float64, device='cuda')
    L = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.long, device='cuda')
    gXt, gclf = T(Xt), T(e.clf)
    zs_test = s * gXt @ gclf.T
    rows = []
    for frac in FRACTIONS:
        idx = labeled_subset(e, seed, frac); X, y = Xv[idx], yv[idx]
        k = min(5, int(np.bincount(y, minlength=c).min())); ab, edge = (1., 5.5), None
        if k >= 2:
            score = np.zeros((len(ALPHAS), len(BETAS)))
            for a, b in StratifiedKFold(k, shuffle=True, random_state=0).split(X, y):
                gq = T(X[b]); zs = s * gq @ gclf.T
                for j, be in enumerate(BETAS):
                    ca = cache_scores(gq, T(X[a]), L(y[a]), c, be, torch)
                    for i, al in enumerate(ALPHAS):
                        score[i, j] += bacc((zs + al * ca).argmax(1).cpu().numpy(), y[b], c)
            i, j = np.unravel_index(score.argmax(), score.shape); ab = (ALPHAS[i], BETAS[j])
            edge = bool(i == len(ALPHAS) - 1 or j == len(BETAS) - 1)
        pred = (zs_test + ab[0] * cache_scores(gXt, T(X), L(y), c, ab[1], torch)).argmax(1).cpu().numpy()
        rows.append(dict(dataset=job['dataset'], backbone=job['backbone'], seed=seed, fraction=frac, n_labeled=len(idx),
                         min_per_class=k, method='Tip-Adapter', config=str(ab), at_edge=edge, scale=s,
                         zero_shot=bacc(zs_test.argmax(1).cpu().numpy(), yt, c),
                         bAcc=bacc(pred, yt, c), top1=float((pred == yt).mean())))
    rx.dump(dest, rows)


if __name__ == '__main__':
    tasks = [(j, s) for j in rx.refs() for s in SEEDS]
    with ProcessPoolExecutor(2, mp_context=mp.get_context('spawn')) as p:
        list(p.map(run, tasks))
    d = pd.DataFrame([x for f in sorted((OUT / 'runs').glob('*.json')) for x in __import__('json').loads(f.read_text())])
    assert len(d) == len(tasks) * len(FRACTIONS) and not d.isna().drop(columns='at_edge').any().any()
    d.to_csv(OUT / 'per_seed.csv', index=False)
    print((d.pivot_table(index=['dataset', 'backbone'], columns='fraction', values='bAcc') * 100).round(1).to_string())
    print('zero-shot', (d.groupby(['dataset', 'backbone']).zero_shot.mean() * 100).round(1).to_dict())
    print('selected at grid edge', d.at_edge.sum(), 'of', d.at_edge.notna().sum())
