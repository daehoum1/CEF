"""Recover per-image test predictions for the reported methods (review round 7).

The saved round5 outputs keep per-class recalls but not predictions, and the
reviewers ask for breakdowns over subsets of images (for example, images whose
artist is named in the dictionary). This replays the frozen evaluation path of
results/supplementary/round5/evaluation_source.py with the selections that were
frozen before test inference, and stores the predictions.

Nothing is selected here: every configuration is read from the saved files, and
each run asserts that the recomputed balanced accuracy equals the published one.

    python r7_predictions.py            # all 40 runs
    python r7_predictions.py --check    # verify an existing dump
"""
import argparse
import itertools
import json
import os
from pathlib import Path

for _k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ.setdefault(_k, '2')

import numpy as np
import pandas as pd

from zlap_impl import precompute_knn, zlap_transductive

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / 'analysis' / 'r4_cache'
ROUND5 = ROOT / 'results' / 'supplementary' / 'round5'
ARTIST = ROOT / 'results' / 'supplementary' / 'artist_disjoint'
OUT = ROOT / 'results' / 'supplementary' / 'r7_predictions'
SEEDS = [42, 43, 44, 45, 46]
GRAPH = list(itertools.product([5, 10, 20, 40, 80], [1., 3., 5.], [.3, .5, .7, .9, .95]))


def norm(a):
    a = np.maximum(a, 0)
    return a / np.maximum(a.sum(1, keepdims=True), 1e-30)


def bacc(pred, y, c):
    return float(np.mean([float((pred[y == i] == i).mean()) for i in range(c)]))


def branch_affinity(name, config, pool, val, base_scores, cosine, full, owner_full, proto):
    """The affinity of one evidence branch, as evaluation_source.py builds it.

    pool, val      image embeddings of the pool being scored and of the validation
                   split the centering statistic is estimated on
    base_scores    the pool's zero-shot logits, used when the fusion base is 'sm'
    """
    if name == 'CEF':
        g, e = config
    else:
        g = config['graph']
        if config['path'] == 'raw':
            w = config['weight']
            return tuple(g), (1 - w) * cosine + w * (pool @ proto.T)
        e = config['evidence']
    tau, w, db, base = e
    b = cosine if base == 'cos' else base_scores
    if not w:
        return tuple(g), b
    tex = full if name == 'CEF' else proto
    s = pool @ tex.T
    if db:
        s = s - (val @ tex.T).mean(0, keepdims=True)
    a = s / tau
    a = np.exp(a - a.max(1, keepdims=True))
    a /= a.sum(1, keepdims=True)
    if name == 'CEF':
        a = np.stack([a[:, owner_full == i].sum(1) for i in range(cosine.shape[1])], 1)
        a /= a.sum(1, keepdims=True) + 1e-12
    if base == 'cos':
        a = a * b.max(1, keepdims=True)
    return tuple(g), (1 - w) * b + w * a


def run_one(dataset, tag, backbone, seed):
    d = np.load(CACHE / f'{dataset}_{tag}.npz', allow_pickle=True)
    X, clf = d['embs'], d['clf']
    c = len(d['class_names'])
    vi, ti = d[f'val_{seed}'], d[f'test_{seed}']
    assert not np.intersect1d(vi, ti).size
    y = d['labels'][ti]
    cosine = X[ti] @ clf.T
    dm, owner = d['dclip'], d['owner_dclip']
    proto = np.stack([dm[owner == i].mean(0) for i in range(c)])
    proto /= np.linalg.norm(proto, axis=1, keepdims=True) + 1e-12

    old = pd.read_csv(ROOT / 'results/supplementary/round4/per_seed_r4.csv',
                      usecols=['dataset', 'backbone', 'seed', 'method', 'metric', 'selected_config'])
    old = old[(old.dataset == dataset) & (old.backbone == backbone) &
              (old.seed == seed) & (old.metric == 'bAcc')]
    cfg = {m: json.loads(old[old.method == m].iloc[0].selected_config)
           for m in ['CEF', 'CuPL fusion']}

    args = dict(pool=X[ti], val=X[vi], base_scores=d['Y'][ti], cosine=cosine,
                full=d['full'], owner_full=d['owner_full'], proto=proto)
    gc, ac = branch_affinity('CEF', cfg['CEF'], **args)
    gu, au = branch_affinity('CuPL fusion', cfg['CuPL fusion'], **args)
    knn = precompute_knn(X[ti], clf, 80)

    def lp(g, a):
        return zlap_transductive(X[ti], clf, *g, cross_affinity=a, knn_cache=knn)

    pc, pu = lp(gc, ac), lp(gu, au)
    nc, nu = norm(pc), norm(pu)
    sc = norm(ac) * cosine.max(1, keepdims=True)
    su = norm(au) * cosine.max(1, keepdims=True)

    chosen = json.loads((ROUND5 / 'select' / f'{dataset}_{tag}_{seed}.json').read_text())
    best = max(chosen['selected'].values(), key=lambda r: r['bAcc'])
    kind, conf = best['kind'], best['config']
    if kind == 'CEF':
        scores = pc
    elif kind == 'CuPL fusion':
        scores = pu
    elif kind == 'output mixture':
        w = conf['weight']
        scores = (1 - w) * nc + w * nu
    elif kind == 'graph mixture':
        w = conf['weight']
        scores = lp(conf['graph'], (1 - w) * sc + w * su)
    else:
        raise ValueError(kind)

    # Tuned ZLaP, with the configuration selected on the same validation split.
    art = pd.read_csv(ARTIST / 'per_seed_results.csv')
    row = art[(art.experiment == 'ZLaP') & (art.dataset == dataset) &
              (art.backbone == backbone) & (art.seed == seed) & (art.metric == 'bAcc')].iloc[0]
    zg, ze = eval(row.selected_config)          # ((k, gamma, alpha), (tau, w, debias, base))
    assert ze[1] == 0, 'the ZLaP arm should carry no evidence weight'
    zlap = lp(tuple(zg), cosine if ze[3] == 'cos' else d['Y'][ti])

    out = dict(cef=scores.argmax(1), zlap=zlap.argmax(1), vanilla=d['Y'][ti].argmax(1),
               labels=y, image_index=ti)

    published = {r['method']: r for r in
                 json.loads((ROUND5 / 'evaluate' / f'{dataset}_{tag}_{seed}.json').read_text())}
    want = published['validation selected hybrid']['bAcc']
    got = bacc(out['cef'], y, c)
    assert abs(got - want) < 1e-9, f'{dataset}/{backbone}/{seed}: CEF {got} vs published {want}'
    assert abs(bacc(out['zlap'], y, c) - row.score) < 1e-9, 'ZLaP differs from the published score'
    return out, dict(dataset=dataset, backbone=backbone, seed=seed, selected_kind=kind,
                     cef_bacc=got, zlap_bacc=float(row.score),
                     vanilla_bacc=bacc(out['vanilla'], y, c))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--check', action='store_true')
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((CACHE / 'manifest.json').read_text())
    rows = []
    for job in manifest:
        for seed in SEEDS:
            dest = OUT / f"{job['dataset']}_{job['tag']}_{seed}.npz"
            if dest.exists() and not a.check:
                continue
            out, meta = run_one(job['dataset'], job['tag'], job['backbone'], seed)
            if not a.check:
                np.savez_compressed(dest, **out)
            rows.append(meta)
            print(f"{meta['dataset']:8} {meta['backbone']:14} seed {seed}: "
                  f"CEF {100*meta['cef_bacc']:.2f} (reproduced), ZLaP {100*meta['zlap_bacc']:.2f}, "
                  f"kind={meta['selected_kind']}", flush=True)
    if rows:
        pd.DataFrame(rows).to_csv(OUT / 'summary.csv', index=False)
        print(f'\n{len(rows)} runs reproduced their published balanced accuracy exactly')


if __name__ == '__main__':
    main()
