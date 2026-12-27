"""Dictionary with every reference to a test-pool painter removed (review round 7).

Reviewer 1 comment 2: the artist-disjoint protocol keeps an artist out of selection
and scoring at once, but the dictionary may still name painters who appear in the
test pool. This removes, per seed, every phrase that names a painter present in
that seed's test subset, and re-runs the complete method with its own validation
selection. The phrases are a subset of the reference dictionary, so the phrase
embeddings are reused; the class prototypes are rebuilt from the surviving
class-templated embeddings.

    python r7_strict_dict_v2.py --phase prepare
    python r7_strict_dict_v2.py --phase select --workers 8
    python r7_strict_dict_v2.py --phase evaluate --workers 8

Outputs go to results/supplementary/r7_strict_v2/, leaving earlier results untouched.
"""
import argparse
import json
import os
import re
import sys
import unicodedata
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ.setdefault(_k, '2')

import numpy as np
import pandas as pd

import current_cef_experiments as cce
from r7_artist_overlap_v2 import named_people, normalize

OUT = cce.ROOT / 'results' / 'supplementary' / 'r7_strict_v2'
CACHE = cce.ROOT / 'analysis' / 'r7_strict_cache_v2'
AUDIT = cce.ROOT / 'internal_unreported/artist_names/results/supplementary/concept_reference_audit.csv'
SEEDS = [42, 43, 44, 45, 46]
cce.OUT = OUT
cce.CACHE = CACHE


def prepare():
    """One dictionary per (dataset, backbone, seed): the reference minus test-pool painters."""
    import cef_paths; cef_paths.add_bundled_paths()
    from artist_split import pool_artists
    import cgpr_lab

    CACHE.mkdir(parents=True, exist_ok=True)
    audit = pd.read_csv(AUDIT)
    manifest = json.loads((cce.ROOT / 'analysis/r4_cache/manifest.json').read_text())
    jobs, counts = [], []
    for dataset in ['wikiart', 'mp100k']:
        names = cgpr_lab.get_class_names(dataset)
        artists = np.array([normalize(a) for a in pool_artists(dataset, names)])
        people = named_people(audit, dataset)
        for job in [j for j in manifest if j['dataset'] == dataset]:
            d = np.load(cce.ROOT / 'analysis/r4_cache' / job['file'], allow_pickle=True)
            phrases = np.load(cce.ROOT / 'analysis/raw_concept_embs' / job['file'],
                              allow_pickle=True)['phrases'].tolist()
            owner, full, templated = d['owner_full'], d['full'], d['dclip']
            n_classes = len(d['class_names'])
            for seed in SEEDS:
                test_artists = set(artists[d[f'test_{seed}']])
                drop_phrases = set()
                for person, owned in people.items():
                    if person in test_artists:
                        drop_phrases |= owned
                keep = np.array([p not in drop_phrases for p in phrases])
                dest = CACHE / f"{dataset}_{job['tag']}_strict{seed}.npz"
                if not dest.exists():
                    proto = np.stack([templated[keep][owner[keep] == i].mean(0)
                                      if (owner[keep] == i).any()
                                      else np.zeros(templated.shape[1], dtype=templated.dtype)
                                      for i in range(n_classes)])
                    proto /= np.linalg.norm(proto, axis=1, keepdims=True) + 1e-12
                    np.savez(dest, full=full[keep], owner=owner[keep], proto=proto)
                    dest.with_suffix('.json').write_text(json.dumps(dict(
                        removed=sorted(drop_phrases), kept=int(keep.sum()),
                        painters_removed=sorted(p for p in people if p in test_artists),
                        seed=seed, dataset=dataset, tag=job['tag']), indent=2) + '\n')
                jobs.append(dict(dataset=dataset, tag=job['tag'], backbone=job['backbone'],
                                 variant=f'strict{seed}', seed=seed,
                                 image_cache='analysis/r4_cache/' + job['file'],
                                 evidence_cache=dest.name))
                counts.append(dict(dataset=dataset, backbone=job['backbone'], seed=seed,
                                   phrases=len(phrases), removed=int((~keep).sum()),
                                   painters_removed=sum(1 for p in people if p in test_artists)))
    (CACHE / 'manifest.json').write_text(json.dumps(jobs, indent=2) + '\n')
    frame = pd.DataFrame(counts)
    frame.to_csv(CACHE / 'removal_counts.csv', index=False)
    print(frame.groupby('dataset')[['phrases', 'removed', 'painters_removed']].mean().round(2).to_string())
    print(f'\n{len(jobs)} jobs prepared')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--phase', choices=['prepare', 'select', 'evaluate'], required=True)
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    if a.phase == 'prepare':
        return prepare()

    jobs = json.loads((CACHE / 'manifest.json').read_text())
    (OUT / a.phase).mkdir(parents=True, exist_ok=True)
    # Each job already carries its seed: the dictionary is seed-specific.
    tasks = [(job, job['seed'], a.phase) for job in jobs]
    if a.phase == 'evaluate':
        missing = [t for t in tasks if not (OUT / 'select' /
                   f"{t[0]['dataset']}_{t[0]['tag']}_{t[0]['variant']}_{t[1]}.json").exists()]
        assert not missing, f'{len(missing)} selections missing; run --phase select first'
    print(f'{a.phase}: {len(tasks)} tasks on {a.workers} workers', flush=True)
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        list(pool.map(cce.worker, tasks))
    if a.phase == 'evaluate':
        rows = [json.loads(Path(f).read_text()) for f in sorted((OUT / 'evaluate').glob('*.json'))]
        pd.DataFrame(rows).to_csv(OUT / 'per_seed.csv', index=False)
        print('wrote', OUT / 'per_seed.csv', len(rows), 'rows')


if __name__ == '__main__':
    main()
