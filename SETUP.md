# Getting Vision Guard running

Everything you need to run the web app is in this repo, including a trained
model. **You do not need to download any datasets or train anything** — that
part only matters if you want to retrain it yourself (see the end).

Tested on Windows 11 with Python 3.11. macOS/Linux work too; where the commands
differ it is noted.

---

## 1. Requirements

- **Python 3.11** — `python --version` to check. 3.12 also works; 3.13 may not,
  because some of the pinned packages have no wheels for it yet.
- **~6 GB of disk** — almost all of it PyTorch.
- **A GPU is optional.** The app runs fine on CPU (a prediction takes a second
  or two instead of milliseconds). A GPU only matters for retraining.

---

## 2. Clone and create a virtual environment

```powershell
git clone https://github.com/kush1-byte/vision-guard.git
cd vision-guard

python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux
```

Your prompt should now start with `(.venv)`. Everything below assumes that.

---

## 3. Install the dependencies

**On Windows, run these three in order.** Plain
`pip install -r requirements.txt` fails here, and the error it prints points at
the wrong thing entirely — see the note below.

```powershell
pip install --upgrade pip

# CPU-only is fine and much smaller (~200 MB instead of ~2.7 GB):
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
# ...or, if you have an NVIDIA GPU and want to retrain:
# pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

pip install "stringzilla==5.1.1" "albumentations>=1.4.18,<2"
pip install -r requirements.txt
```

<details>
<summary>Why those two pins (worth reading if it still fails)</summary>

`albumentations` depends on `albucore`, which depends on `stringzilla`. The
newest stringzilla release ships as source only, so pip tries to compile it and
dies with:

```
error: Microsoft Visual C++ 14.0 or greater is required
```

That message suggests you need Visual Studio build tools. You don't —
`stringzilla==5.1.1` has a prebuilt Windows wheel. Pinning it avoids the
compile entirely.

The `albumentations<2` pin is separate: `requirements.txt` says `>=1.3`, so pip
would otherwise install 2.x, whose API differs from what this code uses.
</details>

---

## 4. Create a login account

The app requires you to sign in.

```powershell
python -m api.auth add yourname
```

It asks for a password twice (hidden, minimum 8 characters). Also available:
`python -m api.auth list` and `python -m api.auth remove <name>`.

Passwords are stored as salted PBKDF2 hashes — nothing is kept in plaintext.

---

## 5. Run it

```powershell
uvicorn api.main:app --port 8000
```

Open **<http://localhost:8000>** and sign in with the account you just made.

You should see `Loaded model from checkpoints\vision_guard_best.pt` in the
terminal. If it says the checkpoint is missing, you cloned without Git LFS or
the file did not download — check `checkpoints/` contains a ~16 MB
`vision_guard_best.pt`.

### Using it

Drag in a retinal fundus photograph and press **Analyze**. You get:

- scores for **diabetic retinopathy, glaucoma, cataract and AMD**, with the
  0.35–0.65 uncertainty band drawn behind each bar. AMD carries a "lower
  confidence" tag (few validation examples); hypertensive retinopathy is shown
  as *on hold* -- it is trained but not reliable enough to report yet
- a diabetic-retinopathy severity stage
- an image-quality report
- a referral verdict — the app is a *screening* tool, so anything uncertain,
  positive or poor-quality goes to a human
- **Grad-CAM heatmaps** showing which part of the retina drove each score

> **Use full-resolution fundus photographs.** If the retina in the photo is
> under 512 px across, the quality report shows `low resolution` and the eye
> always goes to a human: below that size the model still finds glaucoma and
> cataract well, but DR detection drops (AUROC 0.94 -> 0.81 at 256 px) and
> about half of healthy eyes get flagged. See `python -m evaluation.robustness`.

No fundus images handy? Search "fundus photograph" or grab a few from the
public ODIR-5K dataset on Kaggle. Ordinary photographs will be rejected by the
quality gate, which is the intended behaviour.

---

## 6. Optional: Google sign-in

Only if you want it — the password login above is enough.

Create an OAuth client at <https://console.cloud.google.com/apis/credentials>
(Web application), add `http://localhost:8000/auth/google/callback` **and**
`http://127.0.0.1:8000/auth/google/callback` as authorized redirect URIs, add
your own Gmail as a Test user on the consent screen, then create
`oauth_config.json` in the project root:

```json
{
  "google": { "client_id": "...", "client_secret": "..." },
  "redirect_base": "http://localhost:8000",
  "allowed_emails": ["your.address@gmail.com"]
}
```

Restart the server and a "Continue with Google" button appears.

> `allowed_emails` is not optional. "Sign in with Google" authenticates anyone
> on the internet with a Google account — it establishes *who you are*, never
> *whether you may enter*. An empty allowlist therefore denies everyone rather
> than admitting everyone.

Never commit that file. It is already in `.gitignore`.

---

## 7. Optional: retrain it yourself

Only worth doing with an NVIDIA GPU (install the CUDA build of torch in step 3).
On a laptop RTX 4060 an epoch takes ~21 minutes; a full run is 3-5 hours.
Keep the laptop plugged in, in its performance power mode, with sleep off --
power-saving modes throttle the CPU, and data loading is CPU-bound.

### Datasets

All free, all need a Kaggle account. Put the four Kaggle ones under
`datasets/` exactly as shown (that folder is git-ignored):

| Dataset | Gives | Put it at |
|---|---|---|
| A **DR-severity** set in class-folder layout (`train/0` … `train/4`, `val/…`, `test/…`) | DR + severity | anywhere; set `DR_ROOT` in `data/prepare_manifest.py` (currently `D:/Eye_detection`) |
| [ODIR-5K](https://www.kaggle.com/datasets/andrewmvd/ocular-disease-recognition-odir5k) | all 5 diseases | `datasets/ODIR/` (`full_df.csv` + `ODIR-5K/`) |
| [EyePACS-AIROGS light v2](https://www.kaggle.com/datasets/deathtrooper/glaucoma-dataset-eyepacs-airogs-light-v2) | glaucoma | `datasets/AIROGS/` |
| [AMDNet23](https://www.kaggle.com/datasets/orvile/macular-degeneration-disease-dataset) | AMD, cataract | `datasets/AMDNet23/` |
| [Eye diseases classification](https://www.kaggle.com/datasets/gunavenkatdoddi/eye-diseases-classification) | cataract, glaucoma | `datasets/EyeDiseases/` |

With the Kaggle CLI (`pip install kaggle`, API token in `~/.kaggle/kaggle.json`):

```powershell
kaggle datasets download -d andrewmvd/ocular-disease-recognition-odir5k -p datasets/ODIR --unzip
kaggle datasets download -d deathtrooper/glaucoma-dataset-eyepacs-airogs-light-v2 -p datasets/AIROGS --unzip
kaggle datasets download -d orvile/macular-degeneration-disease-dataset -p datasets/AMDNet23 --unzip
kaggle datasets download -d gunavenkatdoddi/eye-diseases-classification -p datasets/EyeDiseases --unzip
```

### Build, train, check

```powershell
python -m data.prepare_manifest      # ~10-20 min the first time
python -u -m training.train *> train_robust.log
python -m evaluation.robustness      # must say PASS before you use the model
python -m evaluation.evaluate        # held-out test metrics
```

`prepare_manifest` does more than list files: the two smaller Kaggle sets are
largely re-packaged ODIR/EyePACS images, so it removes copies by comparing
each eye's blood-vessel pattern (`data/dedupe.py`), and it caches resized
copies of the ~3000 px ODIR photographs (`data/shrink_images.py`) so training
is not stuck decoding them.

Training starts from `checkpoints/vision_guard_5disease_odir_0.9501.pt` (set by
`init_checkpoint` in `config.py`) and writes `checkpoints/last.pt` every epoch:
if the machine dies, rerun the same command and it continues. Delete `last.pt`
to start over. To watch progress from a second terminal:
`powershell -ExecutionPolicy Bypass -File watch_training.ps1`.

---

## What the numbers mean

On a held-out test set (used for neither training nor model selection):

| | |
|---|---|
| Diabetic retinopathy AUROC (12,871 images) | **0.955** (95% CI 0.952–0.959) |
| Glaucoma AUROC (770 images) | **0.961** (95% CI 0.948–0.972) |
| DR severity, quadratic-weighted kappa | **0.846** |
| DR severity, exact accuracy | 0.740 |

Cataract, AMD and hypertensive retinopathy have no test labels. On validation
images from ODIR only -- one camera source, the honest comparison -- they reach
0.965, 0.940 and 0.889, resting on 39, 40 and 21 positive examples. Mixed-source
validation scores are higher but inflated (see `README.md`, Limitations).

**This is a research project, not a medical device.** Do not use it to diagnose
anyone.
