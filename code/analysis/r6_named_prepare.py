"""Prepare dictionary variants that separate named references from visual descriptions.

Review round 6 (R2, concern 3). Three interventions on the reference dictionary,
each applied to BOTH evidence branches exactly as the existing dictionary
interventions are (phrase embeddings and class-templated prototypes):

  nonamed      the reference dictionary minus every phrase the audit marks as a
               named artist/artwork reference
  cmdrop_g0-4  the same number of phrases per style, removed at random instead,
               five independent draws, matching what is removed in size but not
               in content
  noname_g0-4  five dictionaries regenerated from scratch under a prompt that
               forbids artist names, person names and artwork titles

Phrase-branch embeddings and class-templated embeddings of the reference
dictionary are reused by row subsetting, so nonamed and cmdrop need no encoder.
The regenerated dictionaries have their own phrase embeddings; only their
templated embeddings are encoded here.

Writes evidence caches and a manifest to analysis/r6_named_cache/, leaving the
existing current_cef cache and results untouched.
"""
import os
for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ.setdefault(k, '2')
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from current_cef_experiments import ROOT

CACHE = ROOT / 'analysis' / 'r6_named_cache'
INTERNAL = ROOT / 'internal_unreported' / 'artist_names'
AUDIT = INTERNAL / 'results' / 'supplementary' / 'concept_reference_audit.csv'
REGEN_EMBS = INTERNAL / 'embs'
SPECS = {
    "ViT-B-32_openai": ("ViT-B-32", "openai"),
    "ViT-B-32_metaclip_fullcc": ("ViT-B-32", "metaclip_fullcc"),
    "EVA02-B-16_merged2b_s8b_b131k": ("EVA02-B-16", "merged2b_s8b_b131k"),
    "ViT-B-16-SigLIP_webli": ("ViT-B-16-SigLIP", "webli"),
}
DROP_SEEDS = range(5)
GENERATIONS = range(5)


def prototypes(templated, owner, n_classes):
    """Class prototype = mean templated embedding of the phrases a class owns."""
    proto = np.stack([templated[owner == i].mean(0) if (owner == i).any()
                      else np.zeros(templated.shape[1], dtype=templated.dtype)
                      for i in range(n_classes)])
    return proto / (np.linalg.norm(proto, axis=1, keepdims=True) + 1e-12)


def write(dest, full, owner, templated, n_classes, phrases, names, variant, extra=None):
    np.savez(dest, full=full, owner=owner, proto=prototypes(templated, owner, n_classes))
    dest.with_suffix('.json').write_text(json.dumps(
        dict(phrases=list(phrases), owners=np.asarray(owner).tolist(), class_names=names,
             variant=variant, **(extra or {})), indent=2) + '\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--datasets', nargs='+', default=['wikiart', 'mp100k'])
    a = ap.parse_args()
    CACHE.mkdir(exist_ok=True)
    audit = pd.read_csv(AUDIT)
    base = json.loads((ROOT / 'analysis/r4_cache/manifest.json').read_text())
    jobs, counts, encoder = [], [], None

    for tag, (model, pretrained) in SPECS.items():
        for item in [j for j in base if j['tag'] == tag and j['dataset'] in a.datasets]:
            ds = item['dataset']
            d = np.load(ROOT / 'analysis/r4_cache' / item['file'], allow_pickle=True)
            raw = np.load(ROOT / 'analysis/raw_concept_embs' / item['file'], allow_pickle=True)
            names = d['class_names'].tolist()
            c = len(names)
            phrases = raw['phrases'].tolist()
            owner = d['owner_full']
            full, templated = d['full'], d['dclip']
            assert len(phrases) == len(owner) == len(full) == len(templated)

            au = audit[audit.dataset == ds].set_index('concept')
            missing = [p for p in phrases if p not in au.index]
            assert not missing, f'{ds}: {len(missing)} phrases absent from the audit'
            named = np.array([bool(au.loc[p, 'is_named_reference']) for p in phrases])
            per_style = {i: int(named[owner == i].sum()) for i in range(c)}
            counts.append(dict(dataset=ds, tag=tag, phrases=len(phrases), named=int(named.sum()),
                               per_style_min=min(per_style.values()), per_style_max=max(per_style.values())))

            defs = {}
            keep = ~named
            defs['nonamed'] = (full[keep], owner[keep], templated[keep],
                               [p for p, k in zip(phrases, keep) if k],
                               dict(removed=int(named.sum()), rule='audited named references'))
            for s in DROP_SEEDS:
                rng = np.random.default_rng(1000 + s)
                drop = np.zeros(len(phrases), dtype=bool)
                for i in range(c):
                    idx = np.flatnonzero(owner == i)
                    n = per_style[i]
                    if n:
                        drop[rng.choice(idx, size=n, replace=False)] = True
                k = ~drop
                defs[f'cmdrop_g{s}'] = (full[k], owner[k], templated[k],
                                        [p for p, kk in zip(phrases, k) if kk],
                                        dict(removed=int(drop.sum()), rule=f'count-matched random drop, seed {1000 + s}'))
            for g in GENERATIONS:
                f = REGEN_EMBS / f'{ds}_noname_g{g}_{tag}.npz'
                if not f.exists():
                    print('missing regenerated embeddings:', f)
                    continue
                e = np.load(f, allow_pickle=True)
                o = np.array([names.index(x) for x in e['styles']])
                defs[f'noname_g{g}'] = (e['embs'], o, None, e['phrases'].tolist(),
                                        dict(rule='regenerated without names'))

            for variant, (fl, ow, tp, ph, extra) in defs.items():
                dest = CACHE / f'{ds}_{tag}_{variant}.npz'
                if not dest.exists():
                    if tp is None:
                        if encoder is None:
                            import cef_paths; cef_paths.add_bundled_paths()
                            from vlm_comparison import VLMEncoder
                            encoder = VLMEncoder(model, pretrained)
                        tp = encoder.encode_texts([f'{names[o]}, which has {p}' for o, p in zip(ow, ph)])
                    write(dest, fl, ow, tp, c, ph, names, variant, extra)
                jobs.append(dict(dataset=ds, tag=tag, backbone=item['backbone'], variant=variant,
                                 image_cache='analysis/r4_cache/' + item['file'],
                                 evidence_cache=dest.name))
            print('prepared', ds, tag, len(defs), 'variants', flush=True)
        if encoder is not None:
            del encoder
            encoder = None
            import torch
            torch.cuda.empty_cache()

    (CACHE / 'manifest.json').write_text(json.dumps(jobs, indent=2) + '\n')
    pd.DataFrame(counts).to_csv(CACHE / 'dictionary_counts.csv', index=False)
    print('jobs:', len(jobs))


if __name__ == '__main__':
    main()
