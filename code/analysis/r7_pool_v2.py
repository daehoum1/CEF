"""Robustness of the transductive pool: size and out-of-distribution contamination.

Review round 7, Reviewer 1 comment 5. Label propagation sees the whole unlabeled
pool, so its behaviour may depend on how large that pool is and on what else is in
it. Both CEF and tuned ZLaP are run with the configurations already frozen on the
full pool; only the pool changes. Every condition is scored on the SAME core
subset of paintings, so the numbers are comparable across conditions.

  size      the pool is a class-stratified subsample of the test subset, always
            containing the core: 25%, 50%, 75% and 100% of it
  OOD       the full test subset plus unlabeled images from the non-art probe
            domains (DTD, EuroSAT, FGVC-Aircraft, Oxford-IIIT Pet), at 10%, 25%,
            50% and 100% of its size. Those images are never scored.

    python r7_pool.py --workers 6

Writes results/supplementary/r7_pool_v2/per_condition.csv. Version 2 gives the non-art
images softmax scores on the pretrained logit scale; version 1 gave them raw cosines.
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

from r7_predictions import ROOT, CACHE, ROUND5, ARTIST, branch_affinity, norm, bacc
from zlap_impl import precompute_knn, zlap_transductive

OUT = ROOT / 'results' / 'supplementary' / 'r7_pool_v2'
PROBE = ROOT / 'analysis' / 'r3_probe_cache'
OOD_DOMAINS = ['dtd', 'eurosat', 'aircraft', 'pets_s5']
SEEDS = [42, 43, 44, 45, 46]
CORE_FRACTION = 0.25
SIZES = [0.25, 0.5, 0.75, 1.0]
OOD_SHARES = [0.0, 0.1, 0.25, 0.5, 1.0]


def stratified(labels, idx, frac, rng):
    """A class-stratified subsample of idx, keeping at least one image per class."""
    take = []
    for c in np.unique(labels[idx]):
        pool = idx[labels[idx] == c]
        take.append(rng.permutation(pool)[:max(1, int(round(len(pool) * frac)))])
    return np.sort(np.concatenate(take))


def ood_embeddings(tag, rng, n_needed):
    """Unlabeled images from the non-art probe domains, in the same embedding space."""
    parts = []
    for domain in OOD_DOMAINS:
        f = PROBE / f'{domain}_{tag}.npz'
        if f.exists():
            parts.append(np.load(f, allow_pickle=True)['image_embs'].astype(np.float32))
    pool = np.concatenate(parts)
    pool = pool / (np.linalg.norm(pool, axis=1, keepdims=True) + 1e-12)
    pick = rng.choice(len(pool), size=min(n_needed, len(pool)), replace=False)
    return pool[pick]


def run_pair(args):
    dataset, tag, backbone, seed = args
    dest = OUT / 'runs' / f'{dataset}_{tag}_{seed}.json'
    if dest.exists():
        return json.loads(dest.read_text())
    d = np.load(CACHE / f'{dataset}_{tag}.npz', allow_pickle=True)
    X, clf = d['embs'], d['clf']
    c = len(d['class_names'])
    vi, ti = d[f'val_{seed}'], d[f'test_{seed}']
    labels = d['labels']
    dm, owner = d['dclip'], d['owner_dclip']
    proto = np.stack([dm[owner == i].mean(0) for i in range(c)])
    proto /= np.linalg.norm(proto, axis=1, keepdims=True) + 1e-12

    old = pd.read_csv(ROOT / 'results/supplementary/round4/per_seed_r4.csv',
                      usecols=['dataset', 'backbone', 'seed', 'method', 'metric', 'selected_config'])
    old = old[(old.dataset == dataset) & (old.backbone == backbone) &
              (old.seed == seed) & (old.metric == 'bAcc')]
    cfg = {m: json.loads(old[old.method == m].iloc[0].selected_config)
           for m in ['CEF', 'CuPL fusion']}
    chosen = json.loads((ROUND5 / 'select' / f'{dataset}_{tag}_{seed}.json').read_text())
    best = max(chosen['selected'].values(), key=lambda r: r['bAcc'])
    art = pd.read_csv(ARTIST / 'per_seed_results.csv')
    zrow = art[(art.experiment == 'ZLaP') & (art.dataset == dataset) &
               (art.backbone == backbone) & (art.seed == seed) & (art.metric == 'bAcc')].iloc[0]
    zg, ze = eval(zrow.selected_config)

    cos_v = X[vi] @ clf.T
    order = cos_v.argsort(1)
    row, top, second = np.arange(len(vi)), order[:, -1], order[:, -2]
    scale = float(np.median((np.log(d['Y'][vi][row, top]) - np.log(d['Y'][vi][row, second]))
                            / (cos_v[row, top] - cos_v[row, second])))

    def softmax_scores(emb):
        z = scale * (emb @ clf.T)
        z = np.exp(z - z.max(1, keepdims=True))
        return z / z.sum(1, keepdims=True)

    check = float(np.abs(softmax_scores(X[vi]) - d['Y'][vi]).max())
    assert check < 1e-2, f'recovered logit scale {scale} does not reproduce Y ({check})'

    rng = np.random.default_rng(9700 + seed)
    core = stratified(labels, ti, CORE_FRACTION, rng)
    core_set = set(core.tolist())
    rest = np.array([i for i in ti if i not in core_set])

    def evaluate(pool_idx, extra=None, condition='', value=0.0):
        """Score the core images when the pool is pool_idx (+ unlabeled extra rows)."""
        Xp = X[pool_idx] if extra is None else np.concatenate([X[pool_idx], extra])
        cosine = Xp @ clf.T
        knn = precompute_knn(Xp, clf, 80)

        pool_scores = (d['Y'][pool_idx] if extra is None
                       else np.concatenate([d['Y'][pool_idx], softmax_scores(extra)]))
        args = dict(pool=Xp, val=X[vi], base_scores=pool_scores, cosine=cosine,
                    full=d['full'], owner_full=d['owner_full'], proto=proto)

        def affinity(name, config):
            return branch_affinity(name, config, **args)

        def lp(g, a):
            return zlap_transductive(Xp, clf, *g, cross_affinity=a, knn_cache=knn)

        gc, ac = affinity('CEF', cfg['CEF'])
        gu, au = affinity('CuPL fusion', cfg['CuPL fusion'])
        pc, pu = lp(gc, ac), lp(gu, au)
        kind, conf = best['kind'], best['config']
        if kind == 'CEF':
            scores = pc
        elif kind == 'CuPL fusion':
            scores = pu
        elif kind == 'output mixture':
            w = conf['weight']
            scores = (1 - w) * norm(pc) + w * norm(pu)
        else:
            w = conf['weight']
            sc = norm(ac) * cosine.max(1, keepdims=True)
            su = norm(au) * cosine.max(1, keepdims=True)
            scores = lp(conf['graph'], (1 - w) * sc + w * su)
        zl = lp(tuple(zg), cosine if ze[3] == 'cos' else pool_scores)
        in_core = np.isin(pool_idx, core)
        keep = np.concatenate([in_core, np.zeros(0 if extra is None else len(extra), bool)])
        y = labels[pool_idx][in_core]
        return dict(dataset=dataset, backbone=backbone, seed=seed, condition=condition,
                    value=value, pool_size=len(Xp), scored=int(keep.sum()),
                    cef=bacc(scores[keep].argmax(1), y, c),
                    zlap=bacc(zl[keep].argmax(1), y, c),
                    vanilla=bacc(d['Y'][pool_idx][in_core].argmax(1), y, c))

    rows = []
    for frac in SIZES:
        extra_n = int(round(len(rest) * (frac - CORE_FRACTION) / (1 - CORE_FRACTION)))
        pool = np.sort(np.concatenate([core, rng.permutation(rest)[:max(0, extra_n)]]))
        rows.append(evaluate(pool, None, 'pool size', frac))
        print(f'{dataset}/{backbone}/{seed} size {frac}: '
              f"CEF {100*rows[-1]['cef']:.2f} ZLaP {100*rows[-1]['zlap']:.2f}", flush=True)
    for share in OOD_SHARES:
        extra = None if share == 0 else ood_embeddings(tag, rng, int(round(len(ti) * share)))
        rows.append(evaluate(ti, extra, 'ood share', share))
        print(f'{dataset}/{backbone}/{seed} ood {share}: '
              f"CEF {100*rows[-1]['cef']:.2f} ZLaP {100*rows[-1]['zlap']:.2f}", flush=True)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(rows, indent=2) + '\n')
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--seeds', type=int, nargs='+', default=SEEDS)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((CACHE / 'manifest.json').read_text())
    tasks = [(j['dataset'], j['tag'], j['backbone'], s) for j in manifest for s in a.seeds]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        list(pool.map(run_pair, tasks))
    # Always rebuild the table from every cached run, not only this invocation's.
    rows = []
    for f in sorted((OUT / 'runs').glob('*.json')):
        rows.extend(json.loads(f.read_text()))
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / 'per_condition.csv', index=False)
    for condition in ('pool size', 'ood share'):
        sub = frame[frame.condition == condition]
        if sub.empty:
            continue
        agg = sub.groupby('value')[['pool_size', 'vanilla', 'zlap', 'cef']].mean()
        agg[['vanilla', 'zlap', 'cef']] *= 100
        agg['cef - zlap'] = agg.cef - agg.zlap
        print(f'\n{condition} (balanced accuracy on the fixed core subset, percent)')
        print(agg.round(2).to_string())


if __name__ == '__main__':
    main()
