"""
One-time shrink of oversized source images.

Training is CPU-bound on image decoding. The DR-severity set ships at 600 px,
but ODIR photographs are ~3000x2000, and balanced sampling draws the rare-
disease images (mostly ODIR) up to 10x per epoch -- so a few thousand huge
JPEGs dominated loading time and left the GPU half idle.

Any image whose long side exceeds MAX_SIDE is border-cropped and resized to
SIDE x SIDE once, saved under OUT_DIR, and the manifests are pointed at the
copy. This is the same crop and squash that preprocess_fundus does at load
time, just done once at a size above the 512 px training resolution, so the
model sees effectively the same image. Originals are not touched.

    python -m data.shrink_images        # rewrites the three manifests in place
"""
from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor

import cv2
import pandas as pd
from PIL import Image

from preprocessing.fundus_preprocess import crop_dark_borders

MAX_SIDE = 700
SIDE = 640
OUT_DIR = "datasets/resized"
MANIFESTS = ["datasets/train_manifest.csv", "datasets/val_manifest.csv",
             "datasets/test_manifest.csv"]


def _target(path: str) -> str:
    rel = os.path.relpath(os.path.abspath(path), os.path.abspath("datasets"))
    return os.path.join(OUT_DIR, os.path.splitext(rel)[0] + ".jpg")


def _shrink(path: str) -> str:
    """Path to use for `path`: itself if small enough, else the shrunk copy."""
    with Image.open(path) as im:
        if max(im.size) <= MAX_SIDE:
            return path
    out = _target(path)
    if not os.path.exists(out):
        bgr = cv2.imread(path, cv2.IMREAD_COLOR)
        rgb = crop_dark_borders(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        small = cv2.resize(rgb, (SIDE, SIDE), interpolation=cv2.INTER_AREA)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        tmp = out + ".tmp.jpg"               # never leave a half-written image
        cv2.imwrite(tmp, cv2.cvtColor(small, cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, 95])
        os.replace(tmp, out)
    return out


def shrink_paths(paths, workers=3) -> dict:
    """{original path: path to train on}. Skips the DR-severity set, which is
    already 600 px, to avoid opening 130k files for nothing."""
    todo = [p for p in dict.fromkeys(paths) if not p.startswith("D:/Eye_detection")]
    with ProcessPoolExecutor(workers) as pool:
        new = list(pool.map(_shrink, todo, chunksize=16))
    return dict(zip(todo, new))


def apply_to_manifests():
    for m in MANIFESTS:
        df = pd.read_csv(m)
        mapping = shrink_paths(df["image_path"].tolist())
        changed = sum(mapping[p] != p for p in mapping)
        df["image_path"] = df["image_path"].map(lambda p: mapping.get(p, p))
        df.to_csv(m, index=False)            # same rows, same order
        print(f"{m}: {changed} images now read from {OUT_DIR}")


if __name__ == "__main__":
    apply_to_manifests()
