"""
Central configuration for Vision Guard.

Everything tunable lives here so you never hunt through the code to change a
path, an image size, or a threshold. Import `CFG` anywhere you need a setting.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Config:
    # ----- paths -----
    project_root: Path = Path(__file__).parent
    data_root: Path = Path("./datasets")          # where the raw datasets live
    manifest_train: Path = Path("./datasets/train_manifest.csv")
    manifest_val: Path = Path("./datasets/val_manifest.csv")
    cache_dir: Path = Path("./datasets/preprocessed")  # deterministic-preprocessing cache
    checkpoint_dir: Path = Path("./checkpoints")

    # ----- image / preprocessing -----
    image_size: int = 512
    use_clahe: bool = True
    clahe_clip_limit: float = 2.0
    clahe_tile_grid: int = 8
    use_denoise: bool = False   # slow; leave off unless images are noisy (see notes)

    # ----- model -----
    # any timm backbone name works here; these two are the ones from the spec
    backbone: str = "efficientnet_b0"   # or "resnet50"
    pretrained: bool = True
    dropout: float = 0.3

    # ----- label schema -----
    num_diseases: int = 5
    num_severity: int = 5   # No_DR, Mild, Moderate, Severe, Proliferative

    # ----- reporting scope -----
    # Which trained heads are considered validated enough to report. Judged on
    # the 2026-12-07 resolution-robust run (vision_guard_best.pt, epoch 4):
    #   DR        test AUROC 0.955        Glaucoma  test AUROC 0.961
    #   Cataract  val AUROC 0.965 (sharp ODIR images only)
    #   AMD       val AUROC 0.940 (ODIR only, 40 positives) -- preliminary
    #   Hypertensive retinopathy: 0.889 on just 21 positives, wide CI --
    #   held back.
    # ODIR-only figures are quoted because the low-res Kaggle positives make the
    # mixed-source numbers optimistic (see evaluation notes).
    #
    # Set to None to report every trained head.
    reported_diseases: tuple = ("DR", "Glaucoma", "Cataract", "AMD")
    # Reported, but shown with a "lower confidence" note in the UI.
    preliminary_diseases: tuple = ("AMD",)

    # ----- training -----
    # 12 epochs at 1e-4 is a fine-tune from init_checkpoint: the 2026-11-20 run
    # at 3e-4 peaked at epoch 3 and then overfit the small AMD/HTN sets. The
    # cosine schedule spans `epochs`, so this also decays the rate properly.
    # A from-scratch (ImageNet) run wants ~30 epochs at 3e-4.
    epochs: int = 12
    batch_size: int = 16
    lr: float = 1e-4
    weight_decay: float = 1e-4
    severity_loss_weight: float = 0.5
    num_workers: int = 4
    use_amp: bool = True    # mixed precision on GPU
    early_stop_patience: int = 4

    # Resolution robustness (see fundus_preprocess.degrade_quality). Half of
    # all training images, of every class, are shrunk to a random size and
    # re-compressed before preprocessing, so "small, blurry photo" stops being
    # evidence of disease.
    degrade_p: float = 0.5
    degrade_side_range: tuple = (200, 640)
    degrade_quality_range: tuple = (40, 95)
    # Validation also runs a second pass with every image at this size and
    # quality; the best epoch is chosen on the MEAN of the clean and degraded
    # macro-AUROC, so an epoch cannot win by exploiting resolution.
    val_degraded_side: int = 256
    val_degraded_quality: int = 75

    # Oversample the rare diseases (see training.train.balanced_sample_weights).
    # Each rare disease's positives are drawn ~balance_target times per epoch,
    # capped at balance_max_repeat draws per image on average.
    balance_sampling: bool = True
    balance_target: int = 8000
    balance_max_repeat: float = 5.0     # 10 let the model memorise 107 HTN images

    # Start a FRESH run from these weights instead of ImageNet (ignored when
    # last.pt exists -- resuming takes priority). None = ImageNet init.
    init_checkpoint: Path | None = Path("./checkpoints/vision_guard_5disease_odir_0.9501.pt")

    # ----- inference / safety thresholds -----
    # A screening tool should err toward "send to a human". These defaults are
    # deliberately conservative; calibrate them on your validation set.
    # Image-quality gate. These are measured, not guessed: see
    # `python -m evaluation.calibrate_quality`. Laplacian variance is not
    # scale-free -- it depends on image size and on CLAHE -- so the textbook
    # "blurry below 100" flagged 86% of ordinary fundus photographs here. 8 is
    # the 5th percentile of this dataset, i.e. it flags the worst 5%.
    min_sharpness: float = 8.0
    min_brightness: float = 25.0
    max_brightness: float = 230.0
    min_fundus_fraction: float = 0.15
    # Smallest retina (longer side of the non-black area, in pixels) the model
    # is trusted to auto-clear. Measured with evaluation.robustness: at 512 px
    # healthy-eye scores barely move, at 256 px DR detection AUROC falls from
    # 0.94 to 0.81 and half of healthy eyes are flagged. Below this the photo
    # is still scored, but always goes to a human.
    min_fundus_side: int = 512

    refer_threshold: float = 0.50       # prob >= this  -> treat as a positive screen
    uncertain_low: float = 0.35         # the "grey zone" that gets flagged as
    uncertain_high: float = 0.65        # low-confidence
    min_top_confidence: float = 0.60    # if nothing is confidently normal/abnormal, review

    device: str = "cuda"  # falls back to cpu automatically in the code


CFG = Config()
