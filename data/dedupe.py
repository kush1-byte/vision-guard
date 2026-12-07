"""
Near-duplicate detection across fundus datasets.

Several Kaggle collections are re-packagings of the same public sources (the
"eye diseases classification" set, for one, is partly built from ODIR). If the
same eye sits in train via one dataset and in val via another, validation is
inflated. Exact file hashes miss these copies because they were resized and
re-encoded, so we compare image content instead.

A plain perceptual hash does not work on fundus photographs: every one is an
orange disc with a bright optic disc, so a coarse brightness pattern puts
different eyes as close together as true copies. What IS unique to an eye is
its vessel tree. The fingerprint is therefore the green channel (best vessel
contrast), border-cropped and shrunk, with a blur subtracted to strip the
illumination, restricted to the CENTRAL disc (the bright rim of the fundus is
the same in every photograph and otherwise dominates), then normalised so two
images compare by cosine similarity.

Measured on these datasets (2026-11): distinct ODIR eyes almost never exceed
0.7 against each other (~2% do, mostly the fellow eye), while ~1,500 images of
the Kaggle "eye diseases" set match an ODIR image at >= 0.9.
"""
from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from PIL import Image

from preprocessing.fundus_preprocess import crop_dark_borders

SIDE = 96           # fingerprint resolution
BLUR_SIGMA = 2      # high-pass: keeps vessels, drops illumination
CENTER_RADIUS = 0.6 # fraction of the disc radius used; excludes the rim

_yy, _xx = np.mgrid[:SIDE, :SIDE]
_CENTER = np.hypot(_yy - (SIDE - 1) / 2, _xx - (SIDE - 1) / 2) / (SIDE / 2) < CENTER_RADIUS


def _thumbnail(path: str) -> np.ndarray:
    """Border-cropped 128x128 green channel, uint8. This is what gets cached."""
    with Image.open(path) as im:
        im.draft("RGB", (512, 512))         # JPEG: decode at reduced size, fast
        rgb = np.asarray(im.convert("RGB"))
    rgb = crop_dark_borders(rgb)
    return cv2.resize(rgb[:, :, 1], (128, 128), interpolation=cv2.INTER_AREA)


def fingerprint(thumb: np.ndarray) -> np.ndarray:
    """Unit-length vessel-pattern vector from a cached thumbnail."""
    g = cv2.resize(thumb, (SIDE, SIDE), interpolation=cv2.INTER_AREA).astype(np.float32)
    hp = g - cv2.GaussianBlur(g, (0, 0), BLUR_SIGMA)
    v = hp[_CENTER]
    v = v - v.mean()
    return v / (np.linalg.norm(v) + 1e-6)


def fingerprints(paths, cache_npz=None, workers=6) -> np.ndarray:
    """(N, D) fingerprints for `paths`, in order. Thumbnails are cached to
    `cache_npz`: decoding a few thousand full-size ODIR photographs is the slow
    part, and the manifest is rebuilt more than once."""
    cache = {}
    if cache_npz and os.path.exists(cache_npz):
        z = np.load(cache_npz, allow_pickle=False)
        cache = dict(zip(z["paths"].tolist(), z["thumbs"]))
    todo = [p for p in dict.fromkeys(paths) if p not in cache]
    if todo:
        print(f"    decoding {len(todo)} images for duplicate check...")
        with ProcessPoolExecutor(workers) as pool:
            for p, t in zip(todo, pool.map(_thumbnail, todo, chunksize=32)):
                cache[p] = t
        if cache_npz:
            np.savez(cache_npz, paths=np.array(list(cache)),
                     thumbs=np.stack(list(cache.values())))
    return np.stack([fingerprint(cache[p]) for p in paths])


def best_match(query: np.ndarray, reference: np.ndarray, chunk: int = 1024):
    """For each query fingerprint: (index of closest reference, its similarity)."""
    idx = np.empty(len(query), dtype=np.int64)
    sim = np.empty(len(query), dtype=np.float32)
    for s in range(0, len(query), chunk):
        c = query[s:s + chunk] @ reference.T
        idx[s:s + chunk] = c.argmax(1)
        sim[s:s + chunk] = c.max(1)
    return idx, sim


def internal_duplicates(f: np.ndarray, min_similarity: float) -> np.ndarray:
    """Boolean mask: True for each row that copies an EARLIER row of `f`.
    Keeping only the False rows leaves one image per duplicate group."""
    dup = np.zeros(len(f), dtype=bool)
    for s in range(0, len(f), 1024):
        c = f[s:s + 1024] @ f.T
        for k in range(c.shape[0]):
            i = s + k
            dup[i] = (c[k, :i] >= min_similarity).any()
    return dup
