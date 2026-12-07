"""
Resolution-robustness check: does the model's answer depend on photo quality?

The rare-disease training data mixes sharp ~3000 px ODIR photographs with
~250 px Kaggle images that are almost all diseased. A model can score well on
mixed-source validation by learning "small blurry photo = disease", and then
refer every healthy eye a user uploads from a phone or a web page. This script
measures that directly, on ODIR validation images only (one camera source, so
there is no shortcut available inside the comparison):

  1. HEALTHY eyes (all five labels 0) at the original size and degraded to
     smaller sizes: the mean score per disease and the share that would be
     referred. A robust model's numbers barely move.
  2. AUROC per disease on ODIR images, original vs degraded: the model should
     still find disease in a low-quality photo, not just stop flagging.

    python -m evaluation.robustness                       # vision_guard_best.pt
    python -m evaluation.robustness --checkpoint checkpoints/other.pt

A model can fail in two opposite directions, and the verdict checks both:
  - OVER-CALLING: healthy eyes look diseased once degraded (the shortcut).
    Limits: MAX_SCORE_SHIFT per reported disease, MAX_REFERRAL_SHIFT overall.
  - GOING BLIND: degraded photos stop being flagged at all, real disease
    included. A model doing this looks great on healthy eyes alone, so the
    AUROC of every reported disease may fall by at most MAX_AUROC_DROP.

The verdict is taken at CFG.min_fundus_side, the smallest retina the app will
auto-clear; smaller photos are always sent to a human by the quality gate, so
the model's behaviour there cannot clear a patient. The 256 px result is still
printed, as a measure of how far below that size the model can be trusted.
"""
from __future__ import annotations

import argparse

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from config import CFG
from data.datasets import FundusDataset
from data.label_map import TARGET_DISEASES
from models.vision_guard_net import VisionGuardNet
from preprocessing.transforms import FixedDegrade, val_transforms

SIZES = [None, 512, 256, 224]      # None = the image as stored
JPEG_QUALITY = 75
MAX_SCORE_SHIFT = 0.10
MAX_REFERRAL_SHIFT = 0.15
MAX_AUROC_DROP = 0.10


@torch.no_grad()
def scores(model, df_path, rows, degrade, device):
    ds = FundusDataset(df_path, val_transforms(CFG.image_size), CFG.image_size,
                       CFG.use_clahe, CFG.use_denoise, degrade=degrade)
    ds.df = ds.df.loc[rows].reset_index(drop=True)
    out = []
    for b in DataLoader(ds, batch_size=CFG.batch_size, num_workers=CFG.num_workers):
        with torch.amp.autocast("cuda", enabled=device == "cuda"):
            logits = model(b["image"].to(device))["disease_logits"]
        out.append(torch.sigmoid(logits.float()).cpu().numpy())
    return np.concatenate(out)


def referred(probs, scope):
    """Same rule as inference.safety: any in-scope disease at or above the
    referral threshold, or inside the uncertain band, sends the eye to review."""
    idx = [TARGET_DISEASES.index(d) for d in scope]
    p = probs[:, idx]
    return ((p >= CFG.refer_threshold)
            | ((p > CFG.uncertain_low) & (p < CFG.uncertain_high))).any(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=str(CFG.checkpoint_dir / "vision_guard_best.pt"))
    args = ap.parse_args()

    device = CFG.device if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = VisionGuardNet(ckpt.get("backbone", CFG.backbone), CFG.num_diseases,
                           CFG.num_severity, pretrained=False)
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()

    import pandas as pd
    df = pd.read_csv(CFG.manifest_val)
    odir = df[df.image_path.str.contains("ODIR")]
    healthy = odir[(odir[list(TARGET_DISEASES)] == 0).all(axis=1)]
    scope = list(CFG.reported_diseases or TARGET_DISEASES)

    print(f"Checkpoint: {args.checkpoint}")
    print(f"ODIR validation images: {len(odir)} ({len(healthy)} healthy). "
          f"Degraded = shrunk to N px, JPEG quality {JPEG_QUALITY}.")
    print(f"Referral uses the reported diseases: {', '.join(scope)}\n")

    sizes = sorted(set(SIZES[1:]) | {CFG.min_fundus_side}, reverse=True)
    sizes = [None] + sizes
    by_size = {}
    for s in sizes:
        deg = None if s is None else FixedDegrade(s, JPEG_QUALITY)
        by_size[s] = scores(model, CFG.manifest_val, odir.index, deg, device)

    pos = {i: k for k, i in enumerate(odir.index)}
    h = [pos[i] for i in healthy.index]

    print("1) HEALTHY eyes: mean score per disease, and share referred")
    print(f"{'size':>9} " + " ".join(f"{d[:12]:>12}" for d in TARGET_DISEASES) + "  referred")
    base_mean = base_ref = None
    for s in sizes:
        p = by_size[s][h]
        mean, ref = p.mean(0), referred(p, scope).mean()
        if s is None:
            base_mean, base_ref = mean, ref
        print(f"{str(s or 'original'):>9} " + " ".join(f"{v:12.2f}" for v in mean)
              + f"  {ref:8.0%}")

    print("\n2) AUROC on ODIR images (positives / negatives), original vs degraded")
    print(f"{'disease':>26} {'n':>9} " + " ".join(f"{str(s or 'original'):>9}" for s in sizes))
    auc = {}
    for k, d in enumerate(TARGET_DISEASES):
        known = (odir[d] != -1).to_numpy()
        y = odir[d].to_numpy()[known]
        if len(np.unique(y)) < 2:
            continue
        auc[d] = {s: roc_auc_score(y, by_size[s][known, k]) for s in sizes}
        print(f"{d:>26} {f'{int(y.sum())}/{int((y == 0).sum())}':>9} "
              + " ".join(f"{auc[d][s]:9.3f}" for s in sizes))

    def verdict(size):
        p = by_size[size][h]
        problems = [f"healthy {d} score +{v:.2f}" for d in scope
                    if (v := p[:, TARGET_DISEASES.index(d)].mean()
                        - base_mean[TARGET_DISEASES.index(d)]) > MAX_SCORE_SHIFT]
        ref_shift = referred(p, scope).mean() - base_ref
        if ref_shift > MAX_REFERRAL_SHIFT:
            problems.append(f"healthy referral rate {ref_shift:+.0%}")
        problems += [f"{d} AUROC -{drop:.3f}" for d in scope if d in auc
                     if (drop := auc[d][None] - auc[d][size]) > MAX_AUROC_DROP]
        print(f"  {size} px: " + ("; ".join(problems) if problems else
              f"within limits (healthy referral {ref_shift:+.0%} vs original)"))
        return not problems

    print(f"\nLimits: healthy score +{MAX_SCORE_SHIFT}, referral "
          f"+{MAX_REFERRAL_SHIFT:.0%}, AUROC -{MAX_AUROC_DROP}")
    ok = verdict(CFG.min_fundus_side)
    if 256 in by_size and CFG.min_fundus_side != 256:
        print("  (below the quality gate, for information -- these photos always go to a human)")
        verdict(256)
    print(f"RESULT at {CFG.min_fundus_side} px:",
          "PASS -- quality does not drive the answer" if ok
          else "FAIL -- low-quality photos change the answer")


if __name__ == "__main__":
    main()
