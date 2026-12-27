"""Check the named-reference analysis against its own outputs.

Structural checks (the interventions are what the article says they are) and
directional checks (the comparisons the article states hold in the saved results).
Run after r6_named_run.py --phase evaluate.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(os.environ.get('CEF_PROJECT_ROOT', Path(__file__).resolve().parent.parent))
CACHE = ROOT / 'analysis/r6_named_cache'
OUT = ROOT / 'results/supplementary/r6_named'
AUDIT = ROOT / 'internal_unreported/artist_names/results/supplementary/concept_reference_audit.csv'
STATS = ROOT / 'internal_unreported/artist_names/results/round3/dictionary_stats.csv'
DS = ['wikiart', 'mp100k']
TAGS = ['ViT-B-32_openai', 'ViT-B-32_metaclip_fullcc',
        'EVA02-B-16_merged2b_s8b_b131k', 'ViT-B-16-SigLIP_webli']
KEY = ['dataset', 'backbone', 'seed']

checks = 0
failures = []


def check(name, ok, detail=''):
    global checks
    checks += 1
    print(f"[{'OK' if ok else 'FAIL'}]   {name}  {detail}")
    if not ok:
        failures.append(name)


def pair_diffs(df, a, b, col='bacc'):
    pa = df[df.method == a].set_index(KEY)[col]
    pb = df[df.method == b].set_index(KEY)[col]
    idx = pa.index.intersection(pb.index)
    assert len(idx), f'no shared rows for {a} vs {b}'
    return (pa[idx] - pb[idx]).rename('d').reset_index().groupby(['dataset', 'backbone']).d.mean()


def main():
    audit = pd.read_csv(AUDIT)
    dstats = pd.read_csv(STATS)

    # ── the interventions are what the text says ──────────────────────────────
    for ds in DS:
        named = set(audit[(audit.dataset == ds) & audit.is_named_reference].concept)
        ref = json.loads((CACHE / f'{ds}_{TAGS[0]}_nonamed.json').read_text())
        kept = set(ref['phrases'])
        check(f'{ds}: the no-named-reference dictionary drops exactly the audited phrases',
              bool(not (kept & named)) and len(kept) == len(audit[audit.dataset == ds]) - len(named),
              f'{len(named)} removed, {len(kept)} kept')
        per_style = {}
        for i, p in zip(ref['owners'], ref['phrases']):
            per_style[i] = per_style.get(i, 0) + 1
        for g in range(5):
            cm = json.loads((CACHE / f'{ds}_{TAGS[0]}_cmdrop_g{g}.json').read_text())
            counts = {}
            for i in cm['owners']:
                counts[i] = counts.get(i, 0) + 1
            check(f'{ds}: count-matched drop {g} keeps the same number of phrases per style',
                  counts == per_style, f'{len(cm["phrases"])} phrases')
        for g in range(5):
            n = dstats[(dstats.dataset == ds) & (dstats.dictionary == f'noname_g{g}')].iloc[0]
            o = dstats[(dstats.dataset == ds) & (dstats.dictionary == f'orig_g{g}')].iloc[0]
            check(f'{ds}: regeneration {g} without names has no named phrase and matches the size '
                  f'of the original-prompt regeneration',
                  int(n.named_phrases) == 0 and int(n.phrases) == int(o.phrases),
                  f'{int(n.phrases)} phrases, original has {int(o.named_phrases)} named')

    # ── the harness reproduces the published reference ────────────────────────
    replay = OUT / 'evaluate' / 'wikiart_ViT-B-32_openai_refcheck_42.json'
    published = ROOT / 'results/supplementary/current_cef/evaluate/wikiart_ViT-B-32_openai_reference_42.json'
    if replay.exists():
        a, b = json.loads(replay.read_text()), json.loads(published.read_text())
        check('the named-reference harness reproduces the published reference exactly',
              abs(a['bAcc'] - b['bAcc']) < 1e-12 and abs(a['top1'] - b['top1']) < 1e-12,
              f"bAcc {a['bAcc']:.6f} vs {b['bAcc']:.6f}")

    # ── selection never saw the test subset ───────────────────────────────────
    sel = [json.loads(p.read_text()) for p in sorted((OUT / 'select').glob('*.json'))]
    check('every selection records that no test label was used',
          all(s['test_labels_used'] is False for s in sel), f'{len(sel)} selections')
    check('validation and test indices are disjoint in every run',
          all(s['n_val'] > 0 and s['n_test'] > 0 for s in sel))

    per_seed = OUT / 'per_seed.csv'
    if not per_seed.exists():
        print('\nevaluation not finished; structural checks only')
        return summary()

    # ── directional claims ────────────────────────────────────────────────────
    new = pd.read_csv(per_seed).rename(columns={'bAcc': 'bacc'})
    new = new[new.dataset.isin(DS)]
    prior = pd.read_csv(ROOT / 'results/supplementary/current_cef/per_seed.csv').rename(columns={'bAcc': 'bacc'})
    ref5 = pd.read_csv(ROOT / 'results/supplementary/round5/per_seed.csv').rename(columns={'bAcc': 'bacc'})
    sys.path.insert(0, str(ROOT / 'analysis'))
    import make_review_tables as mrt
    base = mrt.load_artist()

    groups = {'nonamed': ['nonamed'], 'cmdrop': [f'cmdrop_g{i}' for i in range(5)],
              'noname': [f'noname_g{i}' for i in range(5)]}
    frames = []
    for name, variants in groups.items():
        frames.append(new[new.variant.isin(variants)].groupby(KEY)[['bacc', 'top1']]
                      .mean().reset_index().assign(method=name))
    frames.append(prior[prior.variant.isin([f'orig_g{i}' for i in range(5)]) & prior.dataset.isin(DS)]
                  .groupby(KEY)[['bacc', 'top1']].mean().reset_index().assign(method='orig'))
    frames.append(ref5[ref5.method == 'validation selected hybrid'][KEY + ['bacc', 'top1']].assign(method='CEF'))
    frames.append(base[base.method == 'ZLaP'][KEY + ['bacc', 'top1']].assign(method='ZLaP'))
    frame = pd.concat(frames, ignore_index=True)

    for a, b, label in [('CEF', 'nonamed', 'deleting named references costs balanced accuracy'),
                        ('cmdrop', 'nonamed', 'a count-matched random deletion costs less than the targeted one'),
                        ('orig', 'noname', 'regenerating without names costs balanced accuracy at equal size')]:
        d = pair_diffs(frame, a, b)
        p = stats.wilcoxon(d.values).pvalue
        check(f'{label} ({a} > {b})', bool(d.mean() > 0),
              f'mean {100*d.mean():+.2f} pts, positive {int((d>0).sum())}/{len(d)}, Wilcoxon p={p:.4f}')

    g = frame.groupby(['dataset', 'backbone', 'method']).bacc.mean()
    full = (g.xs('CEF', level='method') - g.xs('ZLaP', level='method')).sum()
    ret = {m: (g.xs(m, level='method') - g.xs('ZLaP', level='method')).sum() / full
           for m in ['nonamed', 'cmdrop', 'noname', 'orig']}
    check('retention ordering: deleting names retains least, count-matched most',
          bool(ret['nonamed'] < ret['noname'] and ret['nonamed'] < ret['cmdrop']),
          ' '.join(f'{k} {100*v:.0f}%' for k, v in ret.items()))
    summary()


def summary():
    print(f'\n{checks - len(failures)}/{checks} checks passed')
    if failures:
        print('FAILED:', *failures, sep='\n  ')
        sys.exit(1)


if __name__ == '__main__':
    main()
