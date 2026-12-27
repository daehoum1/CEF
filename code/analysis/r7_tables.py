"""Tables and macros for the round-7 revision.

Four blocks, one per reviewer request:

  Ov*   how far the dictionary's named painters reach into the test pool, and the
        gain split by whether a painting's painter is named (R1-2, R2-2)
  St*   the dictionary with every test-pool painter removed (R1-2)
  Lb*   label budgets down to 1% and a supervised probe on the same labels (R2-1)
  Pl*   pool size and out-of-distribution contamination (R1-5)
  Bg*   validation configurations evaluated per method (R1-4, R2-4)
"""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(os.environ.get('CEF_PROJECT_ROOT', Path(__file__).resolve().parent.parent))
SUPP = ROOT / 'results' / 'supplementary'
DS = ['wikiart', 'mp100k']
BB = ['CLIP (OpenAI)', 'MetaCLIP', 'EVA02-CLIP', 'SigLIP']
LABEL = {'wikiart': 'WikiArt', 'mp100k': 'MP100k'}


def pts(x):
    return f'{x:.2f}'


def pair_stats(mrt, frame, a, b, key, col='bacc'):
    """Mean/range/win-count/tests over the eight dataset-backbone pairs."""
    pa = frame[frame.method == a].set_index(['dataset', 'backbone', 'seed'])[col]
    pb = frame[frame.method == b].set_index(['dataset', 'backbone', 'seed'])[col]
    idx = pa.index.intersection(pb.index)
    diff = (pa[idx] - pb[idx]).rename('d').reset_index().groupby(['dataset', 'backbone']).d.mean()
    mrt.M(key + 'Mean', pts(100 * diff.mean()))
    mrt.M(key + 'Min', pts(100 * diff.min()))
    mrt.M(key + 'Max', pts(100 * diff.max()))
    mrt.M(key + 'Pos', str(int((diff > 0).sum())))
    mrt.M(key + 'Wil', f'{stats.wilcoxon(diff.values).pvalue:.4f}')
    return diff


def emit(mrt):
    # ── reach of the named painters, and the gain split by it ────────────────
    overlap_file = SUPP / 'r7_artist_overlap_v2' / 'overlap.csv'
    if overlap_file.exists():
        ov = pd.read_csv(overlap_file)
        for ds, key in [('wikiart', 'Wiki'), ('mp100k', 'Mp')]:
            sub = ov[ov.dataset == ds]
            mrt.M(f'Ov{key}Named', str(int(sub.dictionary_painters.iloc[0])))
            mrt.M(f'Ov{key}InPool', str(int(sub.painters_in_pool.iloc[0])))
            mrt.M(f'Ov{key}TestPainters', f'{sub.test_painters_named.mean():.0f}')
            mrt.M(f'Ov{key}Images', f'{sub.test_images_by_named_painter.mean():.0f}')
            mrt.M(f'Ov{key}Share', f'{100 * sub.share_named.mean():.1f}')

        gains = pd.read_csv(SUPP / 'r7_artist_overlap_v2' / 'gain_by_group.csv')
        rows = []
        for group, key in [('artist named in dictionary', 'Named'), ('artist not named', 'Other')]:
            sub = gains[gains.group == group]
            pair = sub.groupby(['dataset', 'backbone'])[['cef_bacc', 'zlap_bacc', 'vanilla_bacc']].mean()
            diff = 100 * (pair.cef_bacc - pair.zlap_bacc)
            mrt.M(f'Ov{key}Gain', pts(diff.mean()))
            mrt.M(f'Ov{key}GainMin', pts(diff.min()))
            mrt.M(f'Ov{key}GainMax', pts(diff.max()))
            mrt.M(f'Ov{key}GainPos', str(int((diff > 0).sum())))
            mrt.M(f'Ov{key}Images', f'{sub.n_images.mean():.0f}')
            rows.append([{'Named': 'Painter named in the dictionary',
                          'Other': 'Painter not named'}[key],
                         f'{sub.n_images.mean():.0f}',
                         pts(100 * pair.vanilla_bacc.mean()), pts(100 * pair.zlap_bacc.mean()),
                         pts(100 * pair.cef_bacc.mean()), pts(diff.mean())])
        mrt.w('tab_overlap.tex', '\n'.join(
            [r'\begin{tabular}{lrrrrr}', r'\toprule',
             r'Test paintings & Images & Vanilla & ZLaP & CEF & CEF $-$ ZLaP \\', r'\midrule']
            + [' & '.join(r) + r' \\' for r in rows]
            + [r'\bottomrule', r'\end{tabular}']))

    # ── dictionary without any painter who appears in the test pool ──────────
    strict_file = SUPP / 'r7_strict_v2' / 'per_seed.csv'
    if strict_file.exists():
        strict = pd.read_csv(strict_file).rename(columns={'bAcc': 'bacc'})
        base = mrt.load_artist()
        ref = pd.read_csv(SUPP / 'round5' / 'per_seed.csv').rename(columns={'bAcc': 'bacc'})
        key_cols = ['dataset', 'backbone', 'seed']
        frame = pd.concat([
            strict[key_cols + ['bacc']].assign(method='strict'),
            ref[ref.method == 'validation selected hybrid'][key_cols + ['bacc']].assign(method='CEF'),
            base[base.method == 'ZLaP'][key_cols + ['bacc']].assign(method='ZLaP')], ignore_index=True)
        pair_stats(mrt, frame, 'CEF', 'strict', 'StCost')
        pair_stats(mrt, frame, 'strict', 'ZLaP', 'StGain')
        g = frame.groupby(['dataset', 'backbone', 'method']).bacc.mean()
        full = (g.xs('CEF', level='method') - g.xs('ZLaP', level='method')).sum()
        kept = (g.xs('strict', level='method') - g.xs('ZLaP', level='method')).sum()
        mrt.M('StRetained', f'{100 * kept / full:.0f}')
        for ds, key in [('wikiart', 'Wiki'), ('mp100k', 'Mp')]:
            q = g[ds].unstack()
            mrt.M(f'St{key}Retained', f"{100 * (q.strict - q.ZLaP).sum() / (q.CEF - q.ZLaP).sum():.0f}")
            mrt.M(f'St{key}Cost', pts(100 * (q.CEF - q.strict).mean()))
            mrt.M(f'St{key}Gain', pts(100 * (q.strict - q.ZLaP).mean()))
        counts = pd.read_csv(SUPP / 'r7_strict_v2' / 'removal_counts.csv')
        for ds, key in [('wikiart', 'Wiki'), ('mp100k', 'Mp')]:
            sub = counts[counts.dataset == ds]
            mrt.M(f'St{key}Removed', f'{sub.removed.mean():.1f}')
            mrt.M(f'St{key}Painters', f'{sub.painters_removed.mean():.0f}')
        rows = []
        for ds in DS:
            for bb in BB:
                rows.append([LABEL[ds], bb] + [pts(100 * g[ds, bb, m]) for m in ('ZLaP', 'strict', 'CEF')])
        mrt.w('tab_strict.tex', '\n'.join(
            [r'\begin{tabular}{llrrr}', r'\toprule',
             r'Dataset & Backbone & ZLaP & Without test-pool painters & \textbf{CEF} \\', r'\midrule']
            + [' & '.join(r) + r' \\' for r in rows]
            + [r'\bottomrule', r'\end{tabular}']))

    # ── label budgets and a supervised probe on the same labels ──────────────
    small = SUPP / 'r7_labels' / 'labels_per_seed.csv'
    if small.exists():
        lb = pd.concat([pd.read_csv(small),
                        pd.read_csv(SUPP / 'reviewer_revision' / 'labels_per_seed.csv')])
        # Tip-Adapter comes from r7_tip: the r7_probe_v2 rows used a NaN logit scale on some runs
        probe = pd.read_csv(SUPP / 'r7_probe_v2' / 'per_seed.csv')
        tip = pd.read_csv(SUPP / 'r7_tip' / 'per_seed.csv')
        sup = pd.concat([probe[probe.method == 'Logistic regression'], tip])
        assert (sup.groupby(['method', 'dataset', 'fraction']).size() == 20).all()
        table = lb.pivot_table(index=['dataset', 'fraction'], columns='method', values='bAcc') * 100
        for m in ('Logistic regression', 'Tip-Adapter'):
            table[m] = sup[sup.method == m].groupby(['dataset', 'fraction']).bAcc.mean() * 100
        top = lb.pivot_table(index=['dataset', 'fraction'], columns='method', values='top1') * 100
        top['Logistic regression'] = probe[probe.method == 'Logistic regression'].groupby(['dataset', 'fraction']).top1.mean() * 100
        by = ['dataset', 'fraction', 'backbone']
        ahead = (lb[lb.method == 'CEF'].groupby(by).bAcc.mean()
                 > probe[probe.method == 'Logistic regression'].groupby(by).bAcc.mean()).groupby(['dataset', 'fraction']).sum()
        tip_max = (sup[sup.method == 'Tip-Adapter'].groupby(by).bAcc.mean() - lb[lb.method == 'CEF'].groupby(by).bAcc.mean()).max()
        assert tip_max < 0, 'Tip-Adapter leads somewhere: revise the text'
        table['labeled'] = lb.groupby(['dataset', 'fraction']).n_labeled.mean().round(0)
        rows = []
        for ds in DS:
            for frac in sorted(table.loc[ds].index):
                r = table.loc[(ds, frac)]
                rows.append([LABEL[ds], f'{100 * frac:g}\\%', f"{r['labeled']:.0f}",
                             pts(r['ZLaP']), pts(r['Tip-Adapter']), pts(r['Logistic regression']), pts(r['CEF']),
                             str(int(ahead[(ds, frac)]))])
        mrt.w('tab_labels_small.tex', '\n'.join(
            [r'\begin{tabular}{llrrrrrr}', r'\toprule',
             r'Dataset & Labels & Images & ZLaP & Tip & LR & \textbf{CEF} & Ahead \\', r'\midrule']
            + [' & '.join(r) + r' \\' for r in rows]
            + [r'\bottomrule', r'\end{tabular}']))
        bound = pd.read_csv(SUPP / 'r7_lr_bound' / 'per_seed.csv')       # oracle C, diagnostic only
        bound = bound.groupby(['dataset', 'backbone', 'seed', 'fraction']).bAcc.max().groupby(['dataset', 'fraction']).mean() * 100
        for ds, key in [('wikiart', 'Wiki'), ('mp100k', 'Mp')]:
            for frac, fkey in [(0.01, 'One'), (0.02, 'Two')]:
                assert bound[(ds, frac)] < table.loc[(ds, frac), 'CEF']
                mrt.M(f'Lb{key}{fkey}Bound', pts(bound[(ds, frac)]))
        mrt.M('LbFullProbeWins', str(8 - int(ahead.xs(1.0, level='fraction').sum())))
        mrt.M('LbTenCefWins', str(int(ahead.xs(0.1, level='fraction').sum())))
        for ds, key in [('wikiart', 'Wiki'), ('mp100k', 'Mp')]:
            for frac, fkey in [(0.01, 'One'), (0.02, 'Two'), (0.1, 'Ten'), (0.25, 'Quarter'), (0.5, 'Half'), (1.0, 'Full')]:
                r = table.loc[(ds, frac)]
                mrt.M(f'Lb{key}{fkey}Images', f"{r['labeled']:.0f}")
                mrt.M(f'Lb{key}{fkey}Cef', pts(r['CEF']))
                mrt.M(f'Lb{key}{fkey}Probe', pts(r['Logistic regression']))
                mrt.M(f'Lb{key}{fkey}Tip', pts(r['Tip-Adapter']))
                mrt.M(f'Lb{key}{fkey}Lead', pts(r['CEF'] - r['Logistic regression']))
                mrt.M(f'Lb{key}{fkey}Behind', pts(r['Logistic regression'] - r['CEF']))
                mrt.M(f'Lb{key}{fkey}TopBehind', pts(top.loc[(ds, frac), 'Logistic regression'] - top.loc[(ds, frac), 'CEF']))
            ten = lb[(lb.dataset == ds) & (lb.fraction == 0.1)].n_labeled
            mrt.M(f'Lb{key}TenMin', str(int(ten.min())))
            mrt.M(f'Lb{key}TenMax', str(int(ten.max())))
            mrt.M(f'Lb{key}CefDrop', pts(table.loc[(ds, 1.0), 'CEF'] - table.loc[(ds, 0.01), 'CEF']))
            cross = [f for f in sorted(table.loc[ds].index) if table.loc[(ds, f), 'Logistic regression'] > table.loc[(ds, f), 'CEF']]
            tcross = [f for f in sorted(table.loc[ds].index) if top.loc[(ds, f), 'Logistic regression'] > top.loc[(ds, f), 'CEF']]
            mrt.M(f'Lb{key}TopCross', f'{100 * tcross[0]:g}' if tcross else 'none')
            mrt.M(f'Lb{key}Cross', f'{100 * cross[0]:g}' if cross else 'none')
            mrt.M(f'Lb{key}FullAhead', str(4 - int(ahead[(ds, 1.0)])))
            mrt.M(f'Lb{key}TenAhead', str(int(ahead[(ds, 0.1)])))
            mrt.M(f'Lb{key}ProbeGap', pts(table.loc[(ds, 1.0), 'CEF'] - table.loc[(ds, 1.0), 'Logistic regression']))

    # ── pool size and out-of-distribution contamination ──────────────────────
    pool_file = SUPP / 'r7_pool_v2' / 'per_condition.csv'
    if pool_file.exists():
        pl = pd.read_csv(pool_file)
        rows = []
        for cond, name in [('pool size', 'Pool size'), ('ood share', 'Non-art')]:
            sub = pl[pl.condition == cond]
            for value in sorted(sub.value.unique()):
                v = sub[sub.value == value]
                pair = v.groupby(['dataset', 'backbone'])[['cef', 'zlap']].mean()
                rows.append([name, f'{100 * value:g}\\%', f'{v.pool_size.mean():.0f}',
                             pts(100 * v.zlap.mean()), pts(100 * v.cef.mean()),
                             pts(100 * (pair.cef - pair.zlap).mean()),
                             str(int((pair.cef > pair.zlap).sum()))])
        mrt.w('tab_pool.tex', '\n'.join(
            [r'\begin{tabular}{llrrrrr}', r'\toprule',
             r'Condition & Level & Pool & ZLaP & CEF & Gain & Ahead \\', r'\midrule']
            + [' & '.join(r) + r' \\' for r in rows]
            + [r'\bottomrule', r'\end{tabular}']))
        for cond, key in [('pool size', 'Size'), ('ood share', 'Ood')]:
            sub = pl[pl.condition == cond]
            lo, hi = sub.value.min(), sub.value.max()
            for value, vkey in [(lo, 'Min'), (hi, 'Max')]:
                v = sub[sub.value == value]
                pair = v.groupby(['dataset', 'backbone'])[['cef', 'zlap']].mean()
                mrt.M(f'Pl{key}{vkey}Cef', pts(100 * v.cef.mean()))
                mrt.M(f'Pl{key}{vkey}Zlap', pts(100 * v.zlap.mean()))
                mrt.M(f'Pl{key}{vkey}Gap', pts(100 * (pair.cef - pair.zlap).mean()))
                mrt.M(f'Pl{key}{vkey}Pos', str(int((pair.cef > pair.zlap).sum())))
                mrt.M(f'Pl{key}{vkey}Pool', f'{v.pool_size.mean():,.0f}'.replace(',', '{,}'))
            mrt.M(f'Pl{key}Pool', f"{sub[sub.value == hi].pool_size.mean():,.0f}".replace(',', '{,}'))

    # ── cost of generating the dictionaries ──────────────────────────────────
    import collections
    import glob
    tok, cost, calls = collections.Counter(), 0.0, 0
    records = [g for d in ('r3_dicts', 'r7_dicts') for g in glob.glob(str(ROOT / 'assets' / d / 'raw*/*/*.json'))]
    # dictionaries regenerated without names; the second path is their place in the released archive
    records += (glob.glob(str(ROOT / 'internal_unreported/artist_names/assets/r3_dicts/raw/*noname_g*/*.json'))
                or glob.glob(str(ROOT / 'assets/r6_noname_records/*/*.json')))
    for f in records:
        for a in json.load(open(f))['attempts']:
            calls += 1
            for name, u in a.get('modelUsage', {}).items():
                if name != 'claude-sonnet-5':      # the CLI's own helper model
                    continue
                tok['in'] += u.get('inputTokens', 0)
                tok['out'] += u.get('outputTokens', 0)
                cost += u.get('costUSD', 0.0)
    if calls:
        mrt.M('GenCalls', str(calls))
        mrt.M('GenTokensIn', f"{tok['in'] / 1000:.0f}k")
        mrt.M('GenTokensOut', f"{tok['out'] / 1000:.0f}k")
        mrt.M('GenCost', f'US\\${cost:.2f}')

    if pool_file.exists():
        q = pl[pl.condition == 'ood share'].groupby(['value', 'dataset', 'backbone'])[['cef', 'zlap']].mean()
        gap = (q.cef - q.zlap).unstack('value')
        mrt.M('PlOodWiden', str(int((gap[1.0] > gap[0.0]).sum())))

    # ── validation configurations evaluated per method ───────────────────────
    r4 = pd.read_csv(SUPP / 'round4' / 'per_seed_r4.csv')
    r4 = r4[(r4.metric == 'bAcc') & r4.dataset.isin(DS)]
    for method, key in [('ZLaP', 'Zlap'), ('CEF', 'Cef'), ('DCLIP fusion', 'Dclip'),
                        ('CuPL fusion', 'Cupl'), ('DCLIP calibrated fusion', 'DclipCal'),
                        ('CuPL calibrated fusion', 'CuplCal')]:
        sub = r4[r4.method == method]
        if len(sub):
            mrt.M(f'Bg{key}Mean', f'{sub.val_evals.mean():.0f}')
            mrt.M(f'Bg{key}Max', f'{sub.val_evals.max():.0f}')
    ev = r4.pivot_table(index=['dataset', 'backbone', 'seed'], columns='method', values='val_evals')
    comb = {}
    for f in (SUPP / 'round5' / 'select').glob('*.json'):
        rec = json.loads(f.read_text())
        comb[rec['dataset'], rec['backbone'], rec['seed']] = len(rec['validation_candidates'])
    total = ev['CEF'] + ev['CuPL fusion'] + pd.Series(comb).rename_axis(ev.index.names)
    assert total.notna().sum() == 40
    mrt.M('BgCefTotalMean', f'{total.mean():.0f}')
    mrt.M('BgCefTotalMax', f'{total.max():.0f}')
    # both raw grids contain ZLaP's 75 graph settings (weight 0), so these are counted once
    alt = [n for f in (SUPP / 'reviewer_revision').rglob('*.json')
           if isinstance(rec := json.loads(f.read_text()), dict) and (n := rec.get('alternative_evaluations'))]
    assert len(alt) == 40
    selector = (ev['DCLIP fusion'] + ev['CuPL fusion'] - 75).mean() + np.mean(alt)
    mrt.M('BgSelectorMean', f'{selector:,.0f}'.replace(',', '{,}'))

    # ── per-style recall ─────────────────────────────────────────────────────
    ps_file = SUPP / 'r7_per_style' / 'per_style.csv'
    if ps_file.exists():
        t = pd.read_csv(ps_file).groupby(['dataset', 'style'])[['named', 'zlap', 'cef']].mean()
        t['gain'] = t.cef - t.zlap
        rows = []
        for ds in DS:
            q = t.loc[ds].sort_values('gain', ascending=False)
            for style, r in q.iterrows():
                rows.append([LABEL[ds], style, f'{r.named:.0f}', f'{100 * r.zlap:.1f}', f'{100 * r.cef:.1f}',
                             f'{100 * r.gain:+.1f}'.replace('-', r'$-$').replace('+', r'$+$')])
            key = {'wikiart': 'Wiki', 'mp100k': 'Mp'}[ds]
            mrt.M(f'Ps{key}Up', str(int((q.gain > 0).sum())))
            mrt.M(f'Ps{key}N', str(len(q)))
            mrt.M(f'Ps{key}TopTwo', f'{100 * q.gain.head(2).sum() / len(q):.1f}')
            mrt.M(f'Ps{key}Rho', f'{stats.spearmanr(q.gain, q.named).statistic:.2f}')
            mrt.M(f'Ps{key}RhoP', f'{stats.spearmanr(q.gain, q.named).pvalue:.2f}')
        half = [r for r in rows if r[0] == LABEL['wikiart']], [r for r in rows if r[0] == LABEL['mp100k']]
        body = []
        for i in range(max(map(len, half))):
            left = half[0][i][1:] if i < len(half[0]) else [''] * 5
            body.append(' & '.join(left + half[1][i][1:]) + r' \\')
        mrt.w('tab_perstyle.tex', '\n'.join(
            [r'\begin{tabular}{lrrrr@{\hskip 2em}lrrrr}', r'\toprule',
             r'\multicolumn{5}{c}{WikiArt} & \multicolumn{5}{c}{MultitaskPainting100k} \\',
             ' & '.join(['Style', 'Named', 'ZLaP', 'CEF', 'Gain'] * 2) + r' \\', r'\midrule']
            + body + [r'\bottomrule', r'\end{tabular}']))

    # ── phrase count: fresh draws with exactly ten phrases per style ──────────
    ct_file = SUPP / 'r7_ten' / 'per_seed.csv'
    if ct_file.exists():
        key_cols = ['dataset', 'backbone', 'seed']
        ten = pd.read_csv(ct_file).rename(columns={'bAcc': 'bacc'})
        twelve = pd.read_csv(SUPP / 'current_cef' / 'per_seed.csv').rename(columns={'bAcc': 'bacc'})
        twelve = twelve[twelve.variant.str.startswith('orig_g') & twelve.dataset.isin(DS)]
        assert len(ten) == 120 and len(twelve) == 200   # three and five draws x 8 pairs x 5 seeds
        ref = pd.read_csv(SUPP / 'round5' / 'per_seed.csv').rename(columns={'bAcc': 'bacc'})
        base = mrt.load_artist()
        frame = pd.concat([
            ten.groupby(key_cols).bacc.mean().reset_index().assign(method='ten'),
            twelve.groupby(key_cols).bacc.mean().reset_index().assign(method='twelve'),
            ref[ref.method == 'validation selected hybrid'][key_cols + ['bacc']].assign(method='CEF'),
            base[base.method == 'ZLaP'][key_cols + ['bacc']].assign(method='ZLaP')], ignore_index=True)
        pair_stats(mrt, frame, 'ten', 'twelve', 'CtTenTwelve')
        pair_stats(mrt, frame, 'CEF', 'ten', 'CtRefTen')
        pair_stats(mrt, frame, 'CEF', 'twelve', 'CtRefTwelve')
        pair_stats(mrt, frame, 'ten', 'ZLaP', 'CtTenZlap')
        g = frame.groupby(['dataset', 'backbone', 'method']).bacc.mean()
        # the ten-phrase draws become one more column of the regeneration table
        path = ROOT / 'paper3' / 'tables' / 'tab_r3_gens.tex'
        out, seen = [], 0
        for line in path.read_text().splitlines():
            cells = line.split(' & ')
            if line.startswith(r'\begin{tabular}'):
                line = line.replace('}', '}', 1).rstrip('}') + 'r}'
            elif len(cells) == 7:
                raise AssertionError('column already present')
            elif cells[0].strip() == 'Dataset':
                line = line.replace(r'\\', r'& CEF (3 draws, 10 phrases) \\')
            elif cells[0].strip() in LABEL.values():
                ds = {v: k for k, v in LABEL.items()}[cells[0].strip()]
                key = (ds, cells[1].strip())
                sd = 100 * ten[(ten.dataset == ds) & (ten.backbone == key[1])].groupby('variant').bacc.mean().std(ddof=1)
                line = line.replace(r'\\', rf"& {pts(100 * g[(*key, 'ten')])}\,$\pm$\,{sd:.2f} \\")
                seen += 1
            out.append(line)
        assert seen == 8
        path.write_text('\n'.join(out))

    # ── image and text encoding time ─────────────────────────────────────────
    ec_file = SUPP / 'r7_encoding_cost' / 'cost.csv'
    if ec_file.exists():
        ec = pd.read_csv(ec_file)
        assert len(ec) == 8
        for ds, key in [('wikiart', 'Wiki'), ('mp100k', 'Mp')]:
            q = ec[ec.dataset == ds].pool_minutes
            mrt.M(f'Ec{key}Min', f'{q.min():.1f}')
            mrt.M(f'Ec{key}Max', f'{q.max():.1f}')
        mrt.M('EcTextMax', f'{ec.text_s.max():.1f}')
        mrt.M('EcSample', '2{,}048')
