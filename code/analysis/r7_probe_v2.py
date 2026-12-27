"""Supervised reference points on the same labeled images (replaces r7_labels --phase supervised).

The first version fixed C=1 whenever a class had fewer than three labels. On
unit-norm embeddings that over-regularizes to the majority class, so its 1% and 2%
scores were not a fair baseline. Here:

  Logistic regression  class-balanced, C chosen by cross-validation inside the
                       labeled subset over 1e-2..1e3; C=100 when a class has one label
  Tip-Adapter          training-free cache on top of the zero-shot logits; (alpha, beta)
                       chosen the same way, published defaults (1, 5.5) otherwise

Test labels are used only for scoring. Writes results/supplementary/r7_probe_v2/.
"""
import os
for _k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ.setdefault(_k, '2')
import itertools, json, warnings
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
import reviewer_experiments as rx
from current_cef_experiments import ROOT, Experiment
from r7_labels import labeled_subset, SEEDS

warnings.filterwarnings('ignore')
OUT = ROOT / 'results/supplementary/r7_probe_v2'
FRACTIONS = [.01, .02, .1, .25, .5, 1.]
CS = [1e-2, 1e-1, 1., 10., 100., 1e3]
TIP = list(itertools.product([.1, .5, 1., 2., 5., 10.], [1., 5.5, 20., 50.]))


def bacc(pred, y, c):
    return float(np.mean([(pred[y == i] == i).mean() for i in range(c) if (y == i).any()]))


def logit_scale(Y, cos):
    """Recover the pretrained logit scale from the cached softmax scores."""
    a, b = cos.argmax(1), cos.argsort(1)[:, -2]
    r = np.arange(len(cos))
    return float(np.median((np.log(Y[r, a]) - np.log(Y[r, b])) / (cos[r, a] - cos[r, b])))


class lr:
    """Class-balanced multinomial logistic regression: sklearn's objective, solved on the GPU."""
    def __init__(self, X, y, C, warm=None):
        import torch
        self.t = torch
        X = torch.as_tensor(X, dtype=torch.float64, device='cuda')
        self.labels, yi = np.unique(y, return_inverse=True)
        n = np.bincount(yi)
        w = torch.as_tensor((len(y) / (len(n) * n))[yi], device='cuda')
        yt = torch.as_tensor(yi, device='cuda')
        self.W = torch.zeros(X.shape[1], len(n), dtype=torch.float64, device='cuda', requires_grad=True)
        self.b = torch.zeros(len(n), dtype=torch.float64, device='cuda', requires_grad=True)
        if warm is not None:
            with torch.no_grad():
                self.W.copy_(warm.W); self.b.copy_(warm.b)
        opt = torch.optim.LBFGS([self.W, self.b], lr=1, max_iter=1000, tolerance_grad=1e-6,
                                tolerance_change=1e-12, history_size=20, line_search_fn='strong_wolfe')
        total = float(w.sum()) * C

        def closure():
            opt.zero_grad()
            ce = torch.nn.functional.cross_entropy(X @ self.W + self.b, yt, reduction='none')
            loss = (C * (w * ce).sum() + .5 * (self.W ** 2).sum()) / total
            loss.backward()
            return loss
        opt.step(closure)

    def predict(self, X):
        X = self.t.as_tensor(X, dtype=self.t.float64, device='cuda')
        with self.t.no_grad():
            return self.labels[(X @ self.W + self.b).argmax(1).cpu().numpy()]


def tip(Xte, zs, Xtr, ytr, c, alpha, beta):
    aff = np.exp(-beta * (1 - Xte @ Xtr.T))
    cache = np.stack([aff[:, ytr == i].mean(1) for i in range(c)], 1) * (len(ytr) / c)
    return zs + alpha * cache


def run(args):
    job, seed = args
    dest = OUT / 'runs' / f'{rx.identity(job, seed)}.json'
    if dest.exists():
        return
    e = Experiment(job, seed)
    Xv, yv, Xt, yt, c = e.X[e.vi], e.y[e.vi], e.X[e.ti], e.y[e.ti], e.c
    s = logit_scale(e.Y[e.vi], Xv @ e.clf.T)
    rows = []
    for frac in FRACTIONS:
        idx = labeled_subset(e, seed, frac)
        X, y = Xv[idx], yv[idx]
        k = min(5, int(np.bincount(y, minlength=c).min()))
        C, ab = 100., (1., 5.5)
        if k >= 2:
            folds = list(StratifiedKFold(k, shuffle=True, random_state=0).split(X, y))
            score = np.zeros(len(CS))
            for a, b in folds:                       # regularization path, warm-started from small C
                m = None
                for n, v in enumerate(CS):
                    m = lr(X[a], y[a], v, m)
                    score[n] += bacc(m.predict(X[b]), y[b], c)
            C = CS[int(score.argmax())]
            ab = max(TIP, key=lambda v: np.mean([bacc(tip(X[b], s * X[b] @ e.clf.T, X[a], y[a], c, *v).argmax(1), y[b], c)
                                                 for a, b in folds]))
        for name, pred, cfg in [('Logistic regression', lr(X, y, C).predict(Xt), C),
                                ('Tip-Adapter', tip(Xt, s * Xt @ e.clf.T, X, y, c, *ab).argmax(1), ab)]:
            rows.append(dict(dataset=job['dataset'], backbone=job['backbone'], seed=seed, fraction=frac,
                             n_labeled=len(idx), min_per_class=k, method=name, config=str(cfg), scale=s,
                             bAcc=bacc(pred, yt, c), top1=float((pred == yt).mean())))
    rx.dump(dest, rows)


if __name__ == '__main__':
    tasks = [(j, s) for j in rx.refs() for s in SEEDS]
    with ProcessPoolExecutor(4, mp_context=mp.get_context('spawn')) as p:
        list(p.map(run, tasks))
    d = pd.DataFrame([r for f in sorted((OUT / 'runs').glob('*.json')) for r in json.loads(f.read_text())])
    d.to_csv(OUT / 'per_seed.csv', index=False)
    print(d.groupby('backbone').scale.agg(['min', 'max']).round(2).to_string())
    print((d.pivot_table(index=['dataset', 'fraction'], columns='method', values='bAcc') * 100).round(2).to_string())
    print(d.groupby(['method', 'dataset', 'fraction']).config.agg(lambda x: x.value_counts().to_dict()).to_string())
