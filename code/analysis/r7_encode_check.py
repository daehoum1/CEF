"""Re-encode a random sample per backbone and dataset; compare with the cached embeddings."""
import sys
import cef_paths; cef_paths.add_bundled_paths()
import numpy as np, torch, open_clip
from PIL import Image
import cgpr_lab
from r7_count import SPECS
Image.MAX_IMAGE_PIXELS = None
tag = sys.argv[1]
model, _, pre = open_clip.create_model_and_transforms(SPECS[tag][0], pretrained=SPECS[tag][1])
model = model.eval().cuda()
for ds in ['wikiart', 'mp100k']:
    d = np.load(f'r4_cache/{ds}_{tag}.npz', allow_pickle=True)
    paths = cgpr_lab.pool_paths(ds, [str(x) for x in d['class_names']])
    pick = np.random.default_rng(0).choice(len(paths), 64, replace=False)
    x = torch.stack([pre(Image.open(paths[i]).convert('RGB')) for i in pick]).cuda()
    with torch.no_grad():
        f = model.encode_image(x).float(); f = (f / f.norm(dim=-1, keepdim=True)).cpu().numpy()
    w = d['embs'][pick]
    print('CHECK', tag, ds, f'n={len(pick)} max|diff|={np.abs(f-w).max():.1e} min cos={(f*w).sum(1).min():.6f}', flush=True)
