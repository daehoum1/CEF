"""Table and macros for the named-reference interventions (review round 6).

Reads results/supplementary/r6_named/per_seed.csv, produced by r6_named_run.py
with the complete CEF method, and compares three interventions against the
reference dictionary and against the concept-free tuned ZLaP baseline:

  nonamed      reference dictionary minus the audited named references
  cmdrop_g0-4  the same number of phrases per style removed at random
  noname_g0-4  dictionaries regenerated under a prompt that forbids names

Retention is a variant's balanced-accuracy gain over tuned ZLaP as a share of
CEF's gain over the same baseline, pooled over the eight dataset-backbone pairs.
"""
from pathlib import Path

import pandas as pd

from current_cef_tables import ROOT, KEY

DS = ['wikiart', 'mp100k']
BB = ['CLIP (OpenAI)', 'MetaCLIP', 'EVA02-CLIP', 'SigLIP']
OUT = ROOT / 'results/supplementary/r6_named/per_seed.csv'
GROUPS = {'nonamed': ['nonamed'],
          'cmdrop': [f'cmdrop_g{i}' for i in range(5)],
          'noname': [f'noname_g{i}' for i in range(5)]}
# Regenerations under the original prompt, already reported in the appendix. They have
# the same phrase count as the name-free regenerations, so the pair differs only in
# whether the prompt allowed names.
ORIG = [f'orig_g{i}' for i in range(5)]


def cell(x, bold=False):
    s = f'{100 * x:.2f}'
    return r'\textbf{' + s + '}' if bold else s


def emit(mrt):
    if not OUT.exists():
        return
    new = pd.read_csv(OUT).rename(columns={'bAcc': 'bacc'})
    new = new[new.dataset.isin(DS) & new.variant.isin(sum(GROUPS.values(), []))]
    expected = {v: 40 for v in sum(GROUPS.values(), [])}
    if any(len(new[new.variant == v]) != n for v, n in expected.items()):
        print('r6_named: incomplete results, skipping')
        return

    prior = pd.read_csv(ROOT / 'results/supplementary/current_cef/per_seed.csv').rename(columns={'bAcc': 'bacc'})
    prior = prior[prior.dataset.isin(DS) & prior.variant.isin(ORIG)]
    if any(len(prior[prior.variant == v]) != 40 for v in ORIG):
        print('r6_named: original-prompt regenerations missing, skipping')
        return
    ref = pd.read_csv(ROOT / 'results/supplementary/round5/per_seed.csv').rename(columns={'bAcc': 'bacc'})
    cef = ref[ref.method == 'validation selected hybrid'][KEY + ['bacc', 'top1']]
    base = mrt.load_artist()
    zlap = base[base.method == 'ZLaP'][KEY + ['bacc', 'top1']]

    # One row per (dataset, backbone, seed, group): the generations are averaged.
    rows = []
    for name, variants in list(GROUPS.items()) + [('orig', ORIG)]:
        source = prior if name == 'orig' else new
        g = (source[source.variant.isin(variants)]
             .groupby(KEY)[['bacc', 'top1']].mean().reset_index().assign(method=name))
        rows.append(g)
    frame = pd.concat(rows + [cef.assign(method='CEF'), zlap.assign(method='ZLaP')], ignore_index=True)

    pair = frame.groupby(['dataset', 'backbone', 'method'])[['bacc', 'top1']].mean()
    for col, suffix in [('bacc', ''), ('top1', 'Top')]:
        full = (pair.xs('CEF', level='method')[col] - pair.xs('ZLaP', level='method')[col]).sum()
        for name, key in [('nonamed', 'NoRef'), ('cmdrop', 'Cm'), ('noname', 'Regen'), ('orig', 'Orig')]:
            got = (pair.xs(name, level='method')[col] - pair.xs('ZLaP', level='method')[col]).sum()
            mrt.M(f'NrRet{key}{suffix}', f'{100 * got / full:.0f}')
            mrt.emit_cmp(frame, 'CEF', name, f'NrFull{key}{suffix}', col=col)
            mrt.emit_cmp(frame, name, 'ZLaP', f'NrZero{key}{suffix}', col=col)
        mrt.emit_cmp(frame, 'cmdrop', 'nonamed', f'NrCmOverNoRef{suffix}', col=col)
        mrt.emit_cmp(frame, 'noname', 'nonamed', f'NrRegenOverNoRef{suffix}', col=col)
        # Same prompt family, same phrase count, names allowed or forbidden.
        mrt.emit_cmp(frame, 'orig', 'noname', f'NrOrigOverRegen{suffix}', col=col)

    stats = pd.read_csv(ROOT / 'internal_unreported/artist_names/results/round3/dictionary_stats.csv')
    for ds, key in [('wikiart', 'Wiki'), ('mp100k', 'Mp')]:
        g = stats[(stats.dataset == ds) & stats.dictionary.str.startswith('orig_g')]
        n = stats[(stats.dataset == ds) & stats.dictionary.str.startswith('noname_g')]
        mrt.M(f'NrGen{key}Phrases', str(int(g.phrases.iloc[0])))
        mrt.M(f'NrGen{key}NamedMin', str(int(g.named_phrases.min())))
        mrt.M(f'NrGen{key}NamedMax', str(int(g.named_phrases.max())))
        mrt.M(f'NrGen{key}NoNameMax', str(int(n.named_phrases.max())))
    counts = pd.read_csv(ROOT / 'analysis/r6_named_cache/dictionary_counts.csv')
    for ds, key in [('wikiart', 'Wiki'), ('mp100k', 'Mp')]:
        c = counts[counts.dataset == ds].iloc[0]
        mrt.M(f'Nr{key}Total', str(int(c.phrases)))
        mrt.M(f'Nr{key}Removed', str(int(c.named)))
        mrt.M(f'Nr{key}Pct', f'{100 * c.named / c.phrases:.0f}')
    audit = pd.read_csv(ROOT / 'internal_unreported/artist_names/results/supplementary/'
                        'concept_reference_audit.csv')
    kept_caps = audit[~audit.is_named_reference & audit.concept.str.contains(r'\b[A-Z][a-z]+', regex=True)]
    mrt.M('NrKeptReviewed', str(int(kept_caps.concept.nunique())))
    mrt.M('NrPerStyleMin', str(int(counts.per_style_min.min())))
    mrt.M('NrPerStyleMax', str(int(counts.per_style_max.max())))
    mrt.M('NrDraws', str(len(GROUPS['cmdrop'])))
    mrt.M('NrGenerations', str(len(GROUPS['noname'])))

    order = [('ZLaP', 'ZLaP'), ('nonamed', 'No named refs'), ('cmdrop', 'Count-matched drop'),
             ('orig', 'Regen. with names'), ('noname', 'Regen. without names'),
             ('CEF', r'\textbf{CEF}')]
    lines = [r'\begin{tabular}{ll' + 'r' * len(order) + '}', r'\toprule',
             'Dataset & Backbone & ' + ' & '.join(label for _, label in order) + r' \\', r'\midrule']
    for ds in DS:
        for bb in BB:
            vals = [pair.loc[(ds, bb, m), 'bacc'] for m, _ in order]
            best = max(vals)
            lines.append(('WikiArt' if ds == 'wikiart' else 'MP100k') + ' & ' + bb + ' & '
                         + ' & '.join(cell(v, v == best) for v in vals) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}']
    mrt.w('tab_namedrefs.tex', '\n'.join(lines))
