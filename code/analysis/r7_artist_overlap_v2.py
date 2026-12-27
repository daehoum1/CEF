"""Do the dictionary's named artists overlap the test pool, and does the gain follow them?

Review round 7 (Reviewer 1 comment 2, Reviewer 2 comment 2). The artist-disjoint
protocol keeps an artist out of selection and scoring at once, but it does not keep
the artists named in the dictionary out of the test pool. This measures that overlap
and splits the gain by it:

  * which painters the dictionary names, and how many of them paint in each test pool
  * how many test images are by a named painter
  * CEF and tuned ZLaP accuracy on those images and on the rest

Reads the per-image predictions recovered by r7_predictions.py. Writes
results/supplementary/r7_artist_overlap_v2/.
"""
import json
import re
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PRED = ROOT / 'results' / 'supplementary' / 'r7_predictions'
AUDIT = ROOT / 'internal_unreported' / 'artist_names' / 'results' / 'supplementary' / 'concept_reference_audit.csv'
OUT = ROOT / 'results' / 'supplementary' / 'r7_artist_overlap_v2'
SEEDS = [42, 43, 44, 45, 46]
DATASETS = ['wikiart', 'mp100k']


def normalize(name):
    """Fold case, accents and punctuation so dictionary names and pool names compare.

    The WikiArt metadata stores some painters with mis-encoded accents, so the
    comparison keeps letters only.
    """
    text = unicodedata.normalize('NFKD', str(name))
    text = ''.join(ch for ch in text if not unicodedata.combining(ch))
    return re.sub(r'[^a-z ]', '', text.lower()).strip()


# Dictionary spellings that differ from the pool metadata, checked by hand against
# every pool painter. Version 1 matched exact strings only and missed these.
ALIASES = {'wikiart': {'jeanhonore fragonard': 'jean honore fragonard'},
           'mp100k': {'botticelli': 'sandro botticelli', 'hokusai': 'katsushika hokusai',
                      'picasso': 'pablo picasso', 'ruben': 'peter paul rubens'}}


def named_people(audit, dataset):
    """Painters and groups the dictionary names, from the released per-phrase audit."""
    rows = audit[(audit.dataset == dataset) & audit.is_named_reference]
    people = {}
    for _, r in rows.iterrows():
        m = re.search(r"'([^']+)'", str(r.reason))
        if m:
            name = normalize(m.group(1))
            people.setdefault(ALIASES[dataset].get(name, name), set()).add(r.concept)
    return people


def surname(name):
    parts = name.split()
    return parts[-1] if parts else name


def main():
    sys.path.insert(0, str(ROOT / 'analysis'))
    import cef_paths; cef_paths.add_bundled_paths()
    from artist_split import pool_artists
    import cgpr_lab

    OUT.mkdir(parents=True, exist_ok=True)
    audit = pd.read_csv(AUDIT)
    manifest = json.loads((ROOT / 'analysis/r4_cache/manifest.json').read_text())

    overlap_rows, gain_rows = [], []
    for dataset in DATASETS:
        names = cgpr_lab.get_class_names(dataset)
        artists = np.array([normalize(a) for a in pool_artists(dataset, names)])
        people = named_people(audit, dataset)
        # A dictionary painter counts as present when the pool lists that painter.
        pool_set = set(artists)
        present = {p for p in people if p in pool_set}
        # Surnames are checked separately: they are reported, never used for the split.
        by_surname = {p for p in set(people) - present
                      if any(surname(p) and surname(p) == surname(a) for a in pool_set)}
        named_mask = np.isin(artists, list(present))

        for seed in SEEDS:
            d = np.load(ROOT / 'analysis/r4_cache' / f'{dataset}_ViT-B-32_openai.npz', allow_pickle=True)
            ti = d[f'test_{seed}']
            overlap_rows.append(dict(
                dataset=dataset, seed=seed,
                dictionary_painters=len(people),
                painters_in_pool=len(present),
                painters_matched_by_surname_only=len(by_surname),
                test_painters=len(set(artists[ti])),
                test_painters_named=len(set(artists[ti]) & present),
                test_images=len(ti),
                test_images_by_named_painter=int(named_mask[ti].sum()),
                share_named=float(named_mask[ti].mean())))

        for job in [j for j in manifest if j['dataset'] == dataset]:
            for seed in SEEDS:
                f = PRED / f"{dataset}_{job['tag']}_{seed}.npz"
                if not f.exists():
                    continue
                p = np.load(f)
                idx, y = p['image_index'], p['labels']
                group = named_mask[idx]
                for label, mask in [('artist named in dictionary', group), ('artist not named', ~group)]:
                    if not mask.any():
                        continue
                    row = dict(dataset=dataset, backbone=job['backbone'], seed=seed, group=label,
                               n_images=int(mask.sum()))
                    for method in ('vanilla', 'zlap', 'cef'):
                        pred = p[method][mask]
                        truth = y[mask]
                        recalls = [float((pred[truth == c] == c).mean())
                                   for c in np.unique(truth)]
                        row[f'{method}_bacc'] = float(np.mean(recalls))
                        row[f'{method}_top1'] = float((pred == truth).mean())
                    gain_rows.append(row)

    overlap = pd.DataFrame(overlap_rows)
    gains = pd.DataFrame(gain_rows)
    overlap.to_csv(OUT / 'overlap.csv', index=False)
    gains.to_csv(OUT / 'gain_by_group.csv', index=False)

    print('Dictionary painters present in the pool, and how much of the test set they cover\n')
    print(overlap.groupby('dataset')[['dictionary_painters', 'painters_in_pool',
                                      'painters_matched_by_surname_only', 'test_painters',
                                      'test_painters_named', 'test_images_by_named_painter',
                                      'share_named']].mean().round(3).to_string())
    if gains.empty:
        print('\nno predictions yet: run r7_predictions.py first')
        return
    print('\n\nAccuracy by whether the painting\'s artist is named in the dictionary '
          '(percent, mean over 8 pairs x 5 seeds)\n')
    agg = gains.groupby('group')[['n_images', 'vanilla_bacc', 'zlap_bacc', 'cef_bacc',
                                  'vanilla_top1', 'zlap_top1', 'cef_top1']].mean()
    agg[[c for c in agg.columns if c != 'n_images']] *= 100
    print(agg.round(2).to_string())
    pair = gains.groupby(['group', 'dataset', 'backbone'])[['cef_bacc', 'zlap_bacc']].mean()
    diff = ((pair.cef_bacc - pair.zlap_bacc) * 100).groupby('group')
    print('\nCEF minus tuned ZLaP, balanced accuracy (percentage points)')
    print(diff.agg(['mean', 'min', 'max', 'count']).round(2).to_string())


if __name__ == '__main__':
    main()
