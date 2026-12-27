"""Run the named-reference dictionary interventions with the complete CEF method.

Reuses current_cef_experiments unchanged — same branch searches, same staged
selection, same combination selector, same per-seed validation-only selection —
and only redirects the evidence cache and the output directory, so nothing in
results/supplementary/current_cef is read for writing or overwritten.

  python r6_named_run.py --phase select
  python r6_named_run.py --phase evaluate

--refcheck replays the reference dictionary through this harness for one
dataset/backbone/seed and compares it with the published current_cef result.
"""
import os
for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ.setdefault(k, '2')
import argparse
import json
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

import current_cef_experiments as cce

OUT = cce.ROOT / 'results' / 'supplementary' / 'r6_named'
CACHE = cce.ROOT / 'analysis' / 'r6_named_cache'
cce.OUT = OUT
cce.CACHE = CACHE


def refcheck(dataset, tag, seed):
    """Replay the reference dictionary here and compare with the published result."""
    src = cce.ROOT / 'analysis/current_cef_cache' / f'{dataset}_{tag}_reference.npz'
    shutil.copy2(src, CACHE / f'{dataset}_{tag}_refcheck.npz')
    base = json.loads((cce.ROOT / 'analysis/r4_cache/manifest.json').read_text())
    item = [j for j in base if j['dataset'] == dataset and j['tag'] == tag][0]
    job = dict(dataset=dataset, tag=tag, backbone=item['backbone'], variant='refcheck',
               image_cache='analysis/r4_cache/' + item['file'],
               evidence_cache=f'{dataset}_{tag}_refcheck.npz')
    for phase in ['select', 'evaluate']:
        (OUT / phase).mkdir(parents=True, exist_ok=True)
        cce.worker((job, seed, phase))
    got = json.loads((OUT / 'evaluate' / f'{dataset}_{tag}_refcheck_{seed}.json').read_text())
    want = json.loads((cce.ROOT / 'results/supplementary/current_cef/evaluate' /
                       f'{dataset}_{tag}_reference_{seed}.json').read_text())
    print(f"refcheck {dataset}/{tag}/seed {seed}: "
          f"bAcc {got['bAcc']:.6f} vs published {want['bAcc']:.6f} "
          f"(diff {got['bAcc'] - want['bAcc']:+.2e}), "
          f"top1 {got['top1']:.6f} vs {want['top1']:.6f}")
    assert abs(got['bAcc'] - want['bAcc']) < 1e-12 and abs(got['top1'] - want['top1']) < 1e-12, \
        'reference replay does not reproduce the published result'
    print('refcheck OK: the harness reproduces the published reference exactly')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--phase', choices=['select', 'evaluate'])
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--variants', nargs='+')
    ap.add_argument('--datasets', nargs='+')
    ap.add_argument('--tags', nargs='+')
    ap.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44, 45, 46])
    ap.add_argument('--refcheck', action='store_true')
    a = ap.parse_args()

    if a.refcheck:
        refcheck('wikiart', 'ViT-B-32_openai', 42)
        return
    assert a.phase, 'pass --phase select or --phase evaluate'

    (OUT / a.phase).mkdir(parents=True, exist_ok=True)
    jobs = json.loads((CACHE / 'manifest.json').read_text())
    jobs = [j for j in jobs
            if (not a.variants or j['variant'] in a.variants)
            and (not a.datasets or j['dataset'] in a.datasets)
            and (not a.tags or j['tag'] in a.tags)]
    tasks = [(j, s, a.phase) for j in jobs for s in a.seeds]
    if a.phase == 'evaluate':
        missing = [t for t in tasks if not (OUT / 'select' /
                   f"{t[0]['dataset']}_{t[0]['tag']}_{t[0]['variant']}_{t[1]}.json").exists()]
        assert not missing, f'{len(missing)} selections are missing; run --phase select first'
    protocol = dict(graph=cce.GRAPH, evidence=cce.EVID, weights=cce.WEIGHTS, selection_metric='bAcc',
                    intervention='Named-reference dictionary interventions; both branches are affected.',
                    harness_sha256=cce.sha(cce.__file__), runner_sha256=cce.sha(__file__),
                    status='Review round 6 follow-up on previously inspected benchmarks.')
    pf = OUT / 'protocol.json'
    if pf.exists():
        stored = json.loads(pf.read_text())
        assert stored == json.loads(json.dumps(protocol)), 'protocol changed since the first run'
    else:
        pf.write_text(json.dumps(protocol, indent=2) + '\n')
    print(f'{a.phase}: {len(tasks)} tasks on {a.workers} workers', flush=True)
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        list(pool.map(cce.worker, tasks))
    if a.phase == 'evaluate':
        rows = [json.loads(Path(f).read_text()) for f in sorted((OUT / 'evaluate').glob('*.json'))]
        pd.DataFrame(rows).to_csv(OUT / 'per_seed.csv', index=False)
        print('wrote', OUT / 'per_seed.csv', len(rows), 'rows')


if __name__ == '__main__':
    main()
