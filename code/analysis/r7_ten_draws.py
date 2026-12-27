"""Fresh dictionary draws with ten phrases per style (Reviewer 2 comment 3).

Same model, route and prompt as the five regenerations of the appendix; the only change
is "List 10 to 12" -> "List exactly 10". r7_count.py tried to answer the question by
truncating the twelve-phrase draws, but the prompt lists artists last, so truncation also
removed about half of the named artists. That result confounds count with content and is
not used.

    python r7_ten_draws.py --phase generate|encode|select|evaluate
"""
import argparse, json, os, re, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
for _k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ.setdefault(_k, '2')
import numpy as np, pandas as pd
import current_cef_experiments as cce
from r7_count import SPECS

ROOT = cce.ROOT
OUT, CACHE, DICTS = ROOT / 'results/supplementary/r7_ten', ROOT / 'analysis/r7_ten_cache', ROOT / 'assets/r7_dicts'
cce.OUT, cce.CACHE = OUT, CACHE
DRAWS, DATASETS = range(3), ['wikiart', 'mp100k']


def generate():
    import r3_generate_dicts as g
    g.OUT = str(DICTS); g.RUNDIR = os.environ.get('GEN_RUNDIR') or __import__('tempfile').mkdtemp()
    prompt = g.TEMPLATE['orig']
    assert prompt.count('List 10 to 12 short') == 1
    g.TEMPLATE['ten'] = prompt.replace('List 10 to 12 short', 'List exactly 10 short')
    parse = g.parse
    def exactly_ten(text):
        p = parse(text); assert len(p) == 10, f'{len(p)} phrases'; return p
    g.parse = exactly_ten
    for ds in DATASETS:
        for d in DRAWS:
            g.build(ds, 'ten', d, 10)


def encode():
    import cef_paths; cef_paths.add_bundled_paths()
    from vlm_comparison import VLMEncoder
    from concept_hypergraph import flatten_concepts, load_style_concepts
    CACHE.mkdir(exist_ok=True); jobs = []
    man = json.loads((ROOT / 'analysis/r4_cache/manifest.json').read_text())
    for tag, spec in SPECS.items():
        enc = VLMEncoder(*spec)
        for job in [j for j in man if j['tag'] == tag]:
            ds = job['dataset']
            names = [str(x) for x in np.load(ROOT / 'analysis/r4_cache' / job['file'], allow_pickle=True)['class_names']]
            for d in DRAWS:
                phrases, styles = flatten_concepts(load_style_concepts(str(DICTS / f'{ds}_ten_g{d}.json')), names)
                owner = np.array([names.index(s) for s in styles]); assert (np.bincount(owner) == 10).all()
                tmpl = enc.encode_texts([f'{names[o]}, which has {p}' for o, p in zip(owner, phrases)])
                proto = np.stack([tmpl[owner == i].mean(0) for i in range(len(names))])
                proto /= np.linalg.norm(proto, axis=1, keepdims=True) + 1e-12
                f = f'{ds}_{tag}_ten_g{d}.npz'
                np.savez(CACHE / f, full=enc.encode_texts(list(phrases)), owner=owner, proto=proto)
                jobs.append(dict(dataset=ds, tag=tag, backbone=job['backbone'], variant=f'ten_g{d}',
                                 image_cache='analysis/r4_cache/' + job['file'], evidence_cache=f))
    (CACHE / 'manifest.json').write_text(json.dumps(jobs, indent=2)); print(len(jobs), 'jobs')


def run(phase, workers):
    (OUT / phase).mkdir(parents=True, exist_ok=True)
    tasks = [(j, s, phase) for j in json.loads((CACHE / 'manifest.json').read_text()) for s in range(42, 47)]
    with ProcessPoolExecutor(workers) as p:
        list(p.map(cce.worker, tasks))
    if phase == 'evaluate':
        rows = [json.loads(f.read_text()) for f in sorted((OUT / 'evaluate').glob('*.json'))]
        pd.DataFrame(rows).to_csv(OUT / 'per_seed.csv', index=False); print(len(rows), 'rows')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--phase', required=True); ap.add_argument('--workers', type=int, default=9)
    a = ap.parse_args()
    {'generate': generate, 'encode': encode}.get(a.phase, lambda: run(a.phase, a.workers))()
