"""Wall-clock cost of encoding images and dictionary text (Reviewer 1 comment 7). Run on an idle machine.

    python r7_encoding_cost.py
"""
import sys, time, json
import cef_paths; cef_paths.add_bundled_paths()
import numpy as np, torch, open_clip, pandas as pd
from PIL import Image
import cgpr_lab
from concurrent.futures import ThreadPoolExecutor
torch.set_num_threads(1)
from r7_count import SPECS
Image.MAX_IMAGE_PIXELS = None
N, B, WORKERS = 2048, 64, 8

def batches(pool, paths, pre):
    """Decode and preprocess in threads (/dev/shm is too small here for DataLoader workers), one batch ahead."""
    load = lambda p: pre(Image.open(p).convert('RGB'))
    jobs = [[pool.submit(load, p) for p in paths[i:i + B]] for i in range(0, len(paths), B)]
    for job in jobs:
        yield torch.stack([f.result() for f in job]); job.clear()

rows = []
for tag, (mn, pt) in SPECS.items():
    model, _, pre = open_clip.create_model_and_transforms(mn, pretrained=pt)
    model = model.eval().cuda(); tok = open_clip.get_tokenizer(mn)
    for ds in ['wikiart', 'mp100k']:
        d = np.load(f'r4_cache/{ds}_{tag}.npz', allow_pickle=True)
        names = [str(x) for x in d['class_names']]
        paths = cgpr_lab.pool_paths(ds, names)
        pick = np.random.default_rng(1).choice(len(paths), N, replace=False)
        chosen = [paths[i] for i in pick]
        pool = ThreadPoolExecutor(WORKERS)
        warm = torch.stack([pre(Image.open(p).convert('RGB')) for p in chosen[:2]])
        with torch.no_grad():
            model.encode_image(torch.zeros(B, 3, *warm.shape[-2:]).cuda()); torch.cuda.synchronize()
            t = time.perf_counter(); g = 0.
            for x in batches(pool, chosen, pre):
                x = x.cuda(); torch.cuda.synchronize(); q = time.perf_counter()
                model.encode_image(x); torch.cuda.synchronize(); g += time.perf_counter() - q
            total = time.perf_counter() - t
            ph = np.load(f'raw_concept_embs/{ds}_{tag}.npz', allow_pickle=True)
            text = list(ph['phrases']) + [f'{s}, which has {p}' for s, p in zip(ph['styles'], ph['phrases'])]
            t = time.perf_counter()
            for i in range(0, len(text), B): model.encode_text(tok(text[i:i + B]).cuda())
            torch.cuda.synchronize(); tx = time.perf_counter() - t
        rows.append(dict(backbone=tag, dataset=ds, pool=len(paths), images_per_s=N / total, gpu_images_per_s=N / g,
                         pool_minutes=len(paths) / N * total / 60, texts=len(text), text_s=tx))
        print({k: round(v, 2) if isinstance(v, float) else v for k, v in rows[-1].items()}, flush=True)
import os
os.makedirs('../results/supplementary/r7_encoding_cost', exist_ok=True)
pd.DataFrame(rows).to_csv('../results/supplementary/r7_encoding_cost/cost.csv', index=False)
