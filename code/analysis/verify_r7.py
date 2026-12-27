"""Recompute the round-7 numbers from the raw result files, without r7_tables.py, and
compare them with the macros the manuscript prints."""
import json, os, re, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
R = Path(os.environ.get('CEF_PROJECT_ROOT', Path(__file__).resolve().parent.parent)); S = R / 'results/supplementary'
target = Path(sys.argv[1]) if len(sys.argv) > 1 else R / 'paper3/review_numbers.tex'
M = dict(re.findall(r'\\newcommand\{\\R(\w+)\}\{(.*)\}', target.read_text()))
clean = lambda v: float(v.replace(r'\ensuremath{-}', '-').replace('{,}', '').replace(r'US\$', '').rstrip('k'))
bad, n = [], 0
def eq(name, value, tol):
    global n; n += 1
    if name not in M or abs(clean(M[name]) - value) > tol: bad.append((name, M.get(name), round(float(value), 4)))
P, K = ['dataset', 'backbone'], {'wikiart': 'Wiki', 'mp100k': 'Mp'}
runs = lambda d: pd.DataFrame([x for f in sorted((S / d).glob('*.json')) for x in (lambda j: j if isinstance(j, list) else [j])(json.loads(f.read_text()))])
hyb = pd.read_csv(S / 'round5/per_seed.csv'); hyb = hyb[hyb.method == 'validation selected hybrid']
lab = pd.concat([pd.read_csv(S / 'r7_labels/labels_per_seed.csv'), pd.read_csv(S / 'reviewer_revision/labels_per_seed.csv')])
cef = 100 * hyb.groupby(P).bAcc.mean(); zl = 100 * lab[(lab.method == 'ZLaP') & (lab.fraction == 1)].groupby(P).bAcc.mean()
# strict dictionary, read from the per-run files
st = 100 * runs('r7_strict_v2/evaluate').groupby(P).bAcc.mean(); assert len(st) == 8
eq('StGainMean', (st - zl).mean(), .006); eq('StGainPos', (st > zl).sum(), 0); eq('StCostMean', (cef - st).mean(), .006)
eq('StGainWil', stats.wilcoxon(st - zl).pvalue, 6e-5); eq('StGainMin', (st - zl).min(), .006); eq('StGainMax', (st - zl).max(), .006)
for ds, k in K.items(): eq(f'St{k}Retained', 100 * (st - zl)[ds].mean() / (cef - zl)[ds].mean(), .51)
# supervised baselines, read from the per-run files
lr = runs('r7_probe_v2/runs'); lr = lr[lr.method == 'Logistic regression']; tp = runs('r7_tip/runs')
F = {.01: 'One', .02: 'Two', .1: 'Ten', .25: 'Quarter', .5: 'Half', 1.: 'Full'}
g = lambda d, c='bAcc': 100 * d.groupby(['fraction'] + P)[c].mean()
L, T, C = g(lr), g(tp), g(lab[lab.method == 'CEF']); Lt, Ct = g(lr, 'top1'), g(lab[lab.method == 'CEF'], 'top1')
for f, fk in F.items():
    for ds, k in K.items():
        eq(f'Lb{k}{fk}Cef', C[f, ds].mean(), .006); eq(f'Lb{k}{fk}Probe', L[f, ds].mean(), .006); eq(f'Lb{k}{fk}Tip', T[f, ds].mean(), .006)
        eq(f'Lb{k}{fk}TopBehind', Lt[f, ds].mean() - Ct[f, ds].mean(), .006)
eq('LbFullProbeWins', (L[1.] > C[1.]).sum(), 0)
assert all((C[f] > L[f]).all() for f in (.01, .02, .1)), 'CEF must lead on all pairs up to 10 percent'
assert (C > T).all(), 'CEF must lead Tip-Adapter everywhere'
for ds, k in K.items():
    eq(f'Lb{k}Cross', 100 * min(f for f in F if L[f, ds].mean() > C[f, ds].mean()), 0); eq(f'Lb{k}TopCross', 100 * min(f for f in F if Lt[f, ds].mean() > Ct[f, ds].mean()), 0)
    b = pd.read_csv(S / 'r7_lr_bound/per_seed.csv').groupby(P + ['seed', 'fraction']).bAcc.max(); eq(f'Lb{k}OneBound', 100 * b.xs(.01, level='fraction')[ds].mean(), .006)
    n10 = lab[(lab.dataset == ds) & (lab.fraction == .1)].n_labeled; eq(f'Lb{k}TenMin', n10.min(), 0); eq(f'Lb{k}TenMax', n10.max(), 0)
# pool
pl = pd.read_csv(S / 'r7_pool_v2/per_condition.csv')
for c, k, lo, hi in [('pool size', 'Size', .25, 1.), ('ood share', 'Ood', 0., 1.)]:
    q = pl[pl.condition == c]
    for v, e in [(lo, 'Min'), (hi, 'Max')]:
        for m in ('cef', 'zlap'): eq(f'Pl{k}{e}{m.capitalize()}', 100 * q[q.value == v].groupby(P)[m].mean().mean(), .006)
w = pl[pl.condition == 'ood share'].groupby(['value'] + P)[['cef', 'zlap']].mean(); w = w.cef - w.zlap; eq('PlOodWiden', (w[1.] > w[0.]).sum(), 0)
assert ((lambda q: q.cef > q.zlap)(pl.groupby(['condition', 'value'] + P)[['cef', 'zlap']].mean())).all()
# search budget
r4 = pd.read_csv(S / 'round4/per_seed_r4.csv'); r4 = r4[(r4.metric == 'bAcc') & r4.dataset.isin(K)].pivot_table(index=P + ['seed'], columns='method', values='val_evals')
rec = lambda d, k: [j[k] for f in (S / d).rglob('*.json') if isinstance(j := json.loads(f.read_text()), dict) and k in j]
eq('BgCefTotalMean', (r4['CEF'] + r4['CuPL fusion']).mean() + np.mean([len(v) for v in rec('round5/select', 'validation_candidates')]), .51)
eq('BgSelectorMean', (r4['DCLIP fusion'] + r4['CuPL fusion']).mean() - 75 + np.mean(rec('reviewer_revision', 'alternative_evaluations')), .51)
# phrase count
if (S / 'r7_ten/per_seed.csv').exists():
    ten = 100 * runs('r7_ten/evaluate').groupby(P).bAcc.mean(); cc = pd.read_csv(S / 'current_cef/per_seed.csv')
    tw = 100 * cc[cc.variant.str.startswith('orig_g') & cc.dataset.isin(K)].groupby(P).bAcc.mean()
    for key, d in [('CtTenTwelve', ten - tw), ('CtRefTen', cef - ten), ('CtRefTwelve', cef - tw), ('CtTenZlap', ten - zl)]:
        eq(key + 'Mean', d.mean(), .006); eq(key + 'Pos', (d > 0).sum(), 0); eq(key + 'Wil', stats.wilcoxon(d).pvalue, 6e-5)
else: print('phrase-count runs not finished: skipped')
print(f'{n - len(bad)}/{n} macros agree with the raw results'); [print('  MISMATCH', *b) for b in bad]; sys.exit(bool(bad))
