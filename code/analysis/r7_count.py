"""Does the phrase count explain the gap between the reference dictionary and fresh draws?

Review round 7, Reviewer 2 comment 3. The reference dictionary has ten phrases per
style and scores higher than the five independent regenerations, which have twelve.
Two explanations are confounded: the count, and the fact that the reference
dictionary is the one the method was developed on. Truncating each regeneration to
its first ten phrases per style separates them, because it changes the count while
holding the draw fixed.

    python r7_count.py --phase prepare          # GPU, re-encodes the templated phrases
    python r7_count.py --phase select --workers 8
    python r7_count.py --phase evaluate --workers 8

Writes results/supplementary/r7_count/, leaving earlier results untouched.
"""
import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ.setdefault(_k, '2')

import numpy as np
import pandas as pd

import current_cef_experiments as cce

OUT = cce.ROOT / 'results' / 'supplementary' / 'r7_count'
CACHE = cce.ROOT / 'analysis' / 'r7_count_cache'
R3EMB = cce.ROOT / 'analysis' / 'r3_embs'
KEEP_PER_STYLE = 10
DRAWS = range(5)
SPECS = {
    'ViT-B-32_openai': ('ViT-B-32', 'openai'),
    'ViT-B-32_metaclip_fullcc': ('ViT-B-32', 'metaclip_fullcc'),
    'EVA02-B-16_merged2b_s8b_b131k': ('EVA02-B-16', 'merged2b_s8b_b131k'),
    'ViT-B-16-SigLIP_webli': ('ViT-B-16-SigLIP', 'webli'),
}
cce.OUT = OUT
cce.CACHE = CACHE


def prepare():
    import cef_paths; cef_paths.add_bundled_paths()
    from vlm_comparison import VLMEncoder

    CACHE.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((cce.ROOT / 'analysis/r4_cache/manifest.json').read_text())
    jobs, counts, encoder = [], [], None
    for tag, (model, pretrained) in SPECS.items():
        for job in [j for j in manifest if j['tag'] == tag]:
            ds = job['dataset']
            d = np.load(cce.ROOT / 'analysis/r4_cache' / job['file'], allow_pickle=True)
            names = [str(x) for x in d['class_names']]
            for g in DRAWS:
                e = np.load(R3EMB / f'{ds}_orig_g{g}_{tag}.npz', allow_pickle=True)
                phrases = e['phrases'].tolist()
                owner = np.array([names.index(x) for x in e['styles']])
                # Keep the first KEEP_PER_STYLE phrases of each style, in generated order.
                keep = np.zeros(len(phrases), dtype=bool)
                for c in range(len(names)):
                    keep[np.flatnonzero(owner == c)[:KEEP_PER_STYLE]] = True
                dest = CACHE / f'{ds}_{tag}_trunc_g{g}.npz'
                if not dest.exists():
                    if encoder is None:
                        encoder = VLMEncoder(model, pretrained)
                    kept_owner, kept_phrases = owner[keep], [p for p, k in zip(phrases, keep) if k]
                    templated = encoder.encode_texts(
                        [f'{names[o]}, which has {p}' for o, p in zip(kept_owner, kept_phrases)])
                    proto = np.stack([templated[kept_owner == i].mean(0) for i in range(len(names))])
                    proto /= np.linalg.norm(proto, axis=1, keepdims=True) + 1e-12
                    np.savez(dest, full=e['embs'][keep], owner=kept_owner, proto=proto)
                    dest.with_suffix('.json').write_text(json.dumps(
                        dict(phrases=kept_phrases, kept=int(keep.sum()), of=len(phrases),
                             draw=g, dataset=ds, tag=tag), indent=2) + '\n')
                jobs.append(dict(dataset=ds, tag=tag, backbone=job['backbone'],
                                 variant=f'trunc_g{g}',
                                 image_cache='analysis/r4_cache/' + job['file'],
                                 evidence_cache=dest.name))
                counts.append(dict(dataset=ds, backbone=job['backbone'], draw=g,
                                   phrases=len(phrases), kept=int(keep.sum())))
            print('prepared', ds, tag, flush=True)
        if encoder is not None:
            del encoder
            encoder = None
            import torch
            torch.cuda.empty_cache()
    (CACHE / 'manifest.json').write_text(json.dumps(jobs, indent=2) + '\n')
    pd.DataFrame(counts).to_csv(CACHE / 'counts.csv', index=False)
    print(pd.DataFrame(counts).groupby('dataset')[['phrases', 'kept']].mean().to_string())
    print(f'{len(jobs)} jobs prepared')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--phase', choices=['prepare', 'select', 'evaluate'], required=True)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44, 45, 46])
    a = ap.parse_args()
    if a.phase == 'prepare':
        return prepare()
    jobs = json.loads((CACHE / 'manifest.json').read_text())
    (OUT / a.phase).mkdir(parents=True, exist_ok=True)
    tasks = [(j, s, a.phase) for j in jobs for s in a.seeds]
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
