---
title: Fake Image Detector (XAI)
emoji: 🔍
colorFrom: indigo
colorTo: red
sdk: gradio
sdk_version: 6.34.0
python_version: "3.12"
app_file: app.py
pinned: false
license: mit
short_description: Real vs AI-generated images, Grad-CAM + occlusion
---

# Fake Image Detection with Deep Learning and Explainable AI

Upload any image and the app rates it as **REAL**, **FAKE** (AI-generated) or **UNCERTAIN**, shows P(fake) for each
model, and explains the decision with **two independent methods**, Grad-CAM and occlusion sensitivity, which
the app compares with each other and checks against random maps.

This is the practical deliverable of the master's thesis *"Fake Image Detection Using Deep Learning and Explainable
AI Techniques"* (كشف الصور المزيفة باستخدام التعلم العميق وتقنيات الذكاء الاصطناعي القابل للتفسير),
Mohammed Suleiman Al-Nassirat, supervised by Dr. Basel Al-Khatib, Syrian Virtual University (MSc Web Science).

The same code runs **locally** (`python app.py`) and as a **Hugging Face Space** (Gradio SDK).

## Interface

* **Arabic and English.** The switch at the top re-renders every label, the verdict card and the explanation notes,
  and flips the page to right-to-left. Switching language does not re-run the models. All text lives in
  `detector/i18n.py`.
* **Light and dark.** The page follows the system setting. The “Light / dark” button switches it, and
  `?__theme=dark` or `?__theme=light` in the URL forces one.
* **Design.** The page is styled like a photo-forensics examination sheet: a cool grey light table in light mode and a
  slate screening room in dark mode. It uses one typeface, Readex Pro (Google Fonts), drawn for Arabic and Latin
  together; without internet the system font is used. The verdict is shown on a 0-100% scale whose shaded middle band
  is the “uncertain” zone, with a marker for each model and a diamond for their average. Theme and CSS are in
  `detector/ui_style.py`.

## Privacy

* Gradio's anonymous usage statistics are switched off (`GRADIO_ANALYTICS_ENABLED=False`, set in `app.py`).
* Uploaded images and generated heatmaps are kept in Gradio's temporary folder only while needed: every 10 minutes,
  files older than 10 minutes are deleted, so nothing stays on the server for more than about 20 minutes
  (`CACHE_CLEANUP` in `app.py`). On a Hugging Face Space the disk is also wiped on every restart.
* There is no database, no accounts, no flagging and no upload history. Logs record events (model loaded, errors),
  never image contents.
* The page states this under the Analyse button.

## The two models

| | Model A: thesis model | Model B: UnivFD (second opinion) |
|---|---|---|
| What | DenseNet121 (ImageNet-pretrained, fine-tuned), one logit, `sigmoid = P(fake)` | Frozen CLIP ViT-L/14 + linear probe, one logit, `sigmoid = P(fake)` |
| Trained on | Faces: GAN-Faces (StyleGAN) + DeepFakeFace (Stable Diffusion 1.5), 142k images | ProGAN real/fake images (20 LSUN categories) |
| Strength | 99.09% (GAN-Faces) / 98.49% (DFF) test accuracy, in-domain | Designed to generalise to unseen GANs and diffusion models |
| Input | optional face crop → `Resize((224,224))` → ImageNet normalisation | whole image → `Resize(256, bicubic)` → `CenterCrop(224)` → CLIP normalisation |
| Explanation | Grad-CAM on `features.norm5` (target = the single logit) **and** occlusion | occlusion (optional, slower) |
| Weights | `weights/joint_densenet121.pth` (**you add it**) | 4 KB probe included; CLIP backbone downloaded on first use |

**Why two models?** The thesis showed that a detector trained on one generator family (GAN or diffusion) falls to
about **50% accuracy** on the other family. Model A is therefore not reliable on images from generators it never saw
(Midjourney, DALL·E 3, Flux, ...). Model B is a published detector built for that situation.

## The two explanations (XAI)

| | Grad-CAM | Occlusion sensitivity |
|---|---|---|
| Family | gradient-based (looks inside the network) | perturbation-based (only uses inputs and outputs) |
| How | gradients of the fake logit at `features.norm5` | blur one window (1/4 of the side) at 7 × 7 positions, measure the drop of the fake **logit** |
| Models | Model A only | Model A (always) and Model B (optional checkbox) |
| Time on 2 CPU cores (measured) | ~0.15 s | ~1.7 s (Model A), ~32 s (Model B, CLIP ViT-L/14) |
| Code | `detector/gradcam.py` | `detector/xai.py` |

**Why occlusion and not SHAP.** Both are perturbation methods, and recent work found perturbation methods more faithful
than gradient maps on deepfake detectors (Tsigos et al. 2024). Occlusion was chosen for the app because it is
deterministic, fast enough to run live on a free CPU, and measures the logit, so it still works when P(fake) is
saturated near 0 or 1 (the thesis found SHAP maps on probabilities were often flat for that reason). SHAP stays in the
thesis notebook for offline figures.

**How the app checks the explanations.**

* *Agreement:* Spearman ρ between the Grad-CAM and occlusion maps on a 14 × 14 grid (as Grad-CAM vs SHAP in the thesis).
  ≥ 0.6 strong, ≥ 0.3 moderate, ≥ 0.1 weak, otherwise none or contradicting.
* *Faithfulness (optional checkbox, ~6 s):* the thesis deletion / insertion test (10 steps, Gaussian-blur baseline) for
  each map **and for 3 smooth random maps**. Score = insertion AUC − deletion AUC. A map counts as faithful on an
  image only if it beats **every** random map by at least 0.02. Otherwise the app says that neither explanation is
  reliable for that image. (With an untrained model, both maps fail this test, as they should.)

### Verdict rule (also explained in the UI)

* Per model: P(fake) ≥ 65% → FAKE, ≤ 35% → REAL, otherwise UNCERTAIN (threshold 0.5 ± 0.15).
* Combined: if one model says FAKE and the other REAL → **UNCERTAIN (models disagree)**; otherwise the verdict of the
  **average** P(fake). With only one model available, its own verdict.
* The margin is `UNCERTAIN_MARGIN` in `detector/config.py`.

### Model B details

* **Paper:** Utkarsh Ojha, Yuheng Li, Yong Jae Lee. *Towards Universal Fake Image Detectors that Generalize Across
  Generative Models.* CVPR 2023, pp. 24480-24489.
* **Code and probe weights:** https://github.com/WisconsinAIVision/UniversalFakeDetect, file
  `pretrained_weights/fc_weights.pth` (`{"weight": [1, 768], "bias": [1]}`), **MIT License**. A copy is included as
  `weights/univfd_fc_weights.pth` (SHA-256 `4771007457…94c7847`); if it is missing it is re-downloaded from GitHub
  and checked against that hash.
* **Backbone:** OpenAI CLIP ViT-L/14 (MIT License). The image encoder code is vendored in `detector/clip_vit.py`. Its
  weights are fetched on first use from, in order: `UNIVFD_CLIP_PATH` (a local file), the cache
  (`~/.cache/clip/ViT-L-14.pt`), Hugging Face `timm/vit_large_patch14_clip_224.openai`, then OpenAI's CDN
  (`openaipublic.azureedge.net/.../ViT-L-14.pt`, SHA-256 checked). Download size is about 0.9-1.7 GB, once.
* **Output:** in the official `validate.py`, `sigmoid(fc(clip.encode_image(x)))` is the fake score, labels are
  `0_real` / `1_fake`, threshold 0.5. That is the same convention as Model A.
* **Preprocessing:** the paper evaluates with `CenterCrop(224)` (no resize) on ~256 px benchmark images and CLIP
  mean/std. Uploads are often much larger, so the app first resizes the short side to 256 (identical for 256 px
  images). Set `UNIVFD_PREPROCESS=crop` for the exact paper pipeline.
* If the backbone cannot be downloaded, the app keeps working with Model A and shows why Model B is unavailable.

## Run locally

Requirements: Python 3.10-3.13, about 3 GB of free disk space, no GPU needed.

### Windows: two double-clicks

1. Unzip the app to a normal folder (for example `C:\fake-detector`, not inside OneDrive).
2. Copy `joint_densenet121.pth` and `joint_densenet121.json` into `weights\`.
3. Double-click **`setup_windows.bat`** once. It finds Python 3.10-3.13, creates `.venv`, installs everything and
   checks the install. If Python is missing it tells you where to get it.
4. Double-click **`run_app.bat`** whenever you want to use the app. The page opens in your browser.

No activation of the environment is needed: both files call `.venv\Scripts\python.exe` directly, which also
avoids PowerShell's "running scripts is disabled" error.

### 1. Get the code and create a virtual environment

**Windows (PowerShell)**

```powershell
cd path\to\app
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

**macOS / Linux**

```bash
cd path/to/app
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

> **CPU-only torch (Linux, optional).** Plain `pip install torch` on Linux downloads the CUDA build (~2.5 GB).
> For a smaller install: `pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu`
> and then `pip install -r requirements.txt`. Windows and macOS get CPU builds by default.

### 2. Add the thesis checkpoint

Copy your jointly trained model file (saved with `torch.save(model.state_dict(), path)`) to:

```
weights/joint_densenet121.pth
```

or point to it with an environment variable (`MODEL_A_PATH`). See `weights/README.md` for the formats the loader
accepts and for `model_config.json` (for a future retrained model).

### 3. Start the app

```bash
python app.py
```

Open **http://127.0.0.1:7860**. The first analysis with Model B downloads the CLIP backbone (once). To skip
Model B: `ENABLE_MODEL_B=0 python app.py` (PowerShell: `$env:ENABLE_MODEL_B="0"; python app.py`).
Options: `python app.py --port 7861`, `--host 0.0.0.0` (LAN access), `--share` (temporary public link).

### 4. Run the tests (optional)

```bash
pip install -r requirements-dev.txt
python -m pytest -q tests        # or: python tests/test_smoke.py
```

The tests build a **random** DenseNet121/ResNet50 in a temporary folder and check the loader (all checkpoint
variants), inference, Grad-CAM, the deletion/insertion metric, occlusion (including a toy model whose answer is known:
the map must light up the right region, beat random maps, and its inverse must not), the face crop, the pipeline with both models (Model B
with a tiny stand-in encoder, so nothing is downloaded), the Gradio handler and a real request to the server.

## Deploy to Hugging Face Spaces (free, ZeroGPU)

Since 2026 a free Hugging Face account can host **Static** Spaces, plus **up to 2 Gradio Spaces on ZeroGPU** if the
account is older than 30 days and its email is verified. CPU-basic Gradio Spaces need PRO. This app is ready for
ZeroGPU: `app.py` wraps the analysis in `@spaces.GPU`, which ZeroGPU requires. The models stay on the CPU, so a request
only holds a GPU slot for its few seconds (daily ZeroGPU quota per visitor: 2 min anonymous, 5 min with a free account).

Hugging Face rejects `git push` of files over 10 MB, so **the model goes in its own model repo** and the Space
downloads it at start-up. The Space itself then only contains small files.

1. **Put the model in a model repo.** On https://huggingface.co/new create a *model* repo, e.g.
   `<your-user>/fake-face-densenet121`. Upload `joint_densenet121.pth` and `joint_densenet121.json` with the
   web uploader (*Files → Add file → Upload files*), or from a terminal (this handles large files):

   ```bash
   pip install -U huggingface_hub
   hf auth login                     # paste a token with write permission
   hf upload <your-user>/fake-face-densenet121 weights/joint_densenet121.pth joint_densenet121.pth
   hf upload <your-user>/fake-face-densenet121 weights/joint_densenet121.json joint_densenet121.json
   ```
2. **Create the Space.** On https://huggingface.co/new-space choose **SDK: Gradio** and hardware **ZeroGPU**.
3. **Tell the Space where the model is.** *Settings → Variables and secrets → New variable*:
   `MODEL_A_REPO` = `<your-user>/fake-face-densenet121`. (If the model repo is private, also add a secret
   `HF_TOKEN` with read permission.)
4. **Upload the app** (everything except `weights/joint_densenet121.pth`): `app.py`, `README.md`,
   `requirements.txt`, `packages.txt`, `detector/`, `weights/univfd_fc_weights.pth` (4 KB), `weights/README.md`,
   `examples/`, `THIRD_PARTY_NOTICES.md`. Web: *Files → Add file → Upload files*. Git: clone the Space, copy the
   files in, `git add . && git commit -m "app" && git push`.
5. **Build and wait.** The Space installs `requirements.txt`, downloads Model A from the model repo and Model B's
   CLIP backbone (about 1.7 GB, once per start), then serves the page. The status line shows whether each model is
   ready. A Space sleeps after 48 hours without visitors; the next visit wakes it (a few minutes).

Troubleshooting: *"Model A weights not found"* → `MODEL_A_REPO` is not set or misspelt. *"404 … Repository Not
Found"* → the repo name is wrong, or it is private and `HF_TOKEN` is missing. *"No @spaces.GPU function detected"*
→ an old `app.py` was uploaded. An error mentioning `libGL.so.1` → keep `packages.txt`. To save start-up time and
GPU quota, set `ENABLE_MODEL_B=0`.

## Configuration (environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `MODEL_A_PATH` | `weights/joint_densenet121.pth` | Model A checkpoint |
| `MODEL_A_REPO` | unset | Hugging Face model repo to download Model A from when the local file is missing |
| `MODEL_A_FILE` | `joint_densenet121.pth` | File name inside `MODEL_A_REPO` |
| `MODEL_A_REVISION` | `main` | Branch, tag or commit of `MODEL_A_REPO` |
| `MODEL_A_CONFIG` | `<weights>.json` or `weights/model_config.json` | Model A description (arch, size, mean/std, threshold, names) |
| `MODEL_A_ALLOW_PICKLE` | `0` | Allow full pickled models (trusted files only) |
| `ENABLE_MODEL_B` | `1` | Turn Model B off with `0` |
| `PRELOAD_MODEL_B` | `1` on Spaces, `0` locally | Load Model B in the background at start-up |
| `UNIVFD_CLIP_PATH` | (none) | Local CLIP ViT-L/14 checkpoint, e.g. a manually downloaded `ViT-L-14.pt` |
| `UNIVFD_PREPROCESS` | `resize256` | `crop` = paper-exact centre crop |
| `CLIP_CACHE_DIR` | `~/.cache/clip` | Where the OpenAI checkpoint is cached |
| `HAAR_CASCADE_PATH` | OpenCV's bundled file | Custom Haar cascade XML for the face crop |

If `huggingface.co` is not reachable from your network, Model B falls back to OpenAI's CDN. You can also download
`ViT-L-14.pt` on another connection and set `UNIVFD_CLIP_PATH` to it.

## How to read the results / limitations

* **Model A is a specialist** for face photos from StyleGAN and Stable Diffusion 1.5. On other generators the thesis
  measured cross-family accuracy around 50% (chance). Keep "crop to the largest face" on; without a face the input
  is out of its training domain (the UI says so).
* **Model B is a general detector**, but it is not ground truth either. Its accuracy also drops on some newer
  generators.
* **Grad-CAM** (Model A) shows regions that pushed the single "fake" logit up. For a confident REAL prediction the
  map can be nearly flat (nothing pushes towards fake). Maps are rescaled per image, so colours are relative.
  The optional deletion/insertion check (thesis §3.6.2) measures how faithful the map is: lower deletion AUC and
  higher insertion AUC = more faithful.
* **Occlusion** shows regions whose blurring lowered the fake score. Its windows are 1/4 of the side, so the map is
  coarse (blocky) by design. When Grad-CAM and occlusion disagree, or neither beats random maps, do not read the
  highlighted regions as "where the fake is".
* **Neither model is proof.** JPEG re-compression, resizing, screenshots, filters and editing change the scores.
  Use the result as one piece of evidence alongside the source and context of the image.
* The face crop uses OpenCV's Haar cascade (frontal faces). Profile or very small faces may be missed; the app then
  analyses the whole image.

## Project structure

```
app.py                  Gradio UI (entry point for local runs and the Space)
detector/
  config.py             paths, environment variables, model_config.json
  checkpoint.py         state-dict unwrapping, prefix stripping, arch/head detection
  model_a.py            thesis DenseNet121 loader, inference, Grad-CAM wiring
  model_b.py            UnivFD (CLIP ViT-L/14 + linear probe), lazy loading, downloads
  clip_vit.py           OpenAI CLIP image encoder (vendored, MIT)
  gradcam.py            Grad-CAM, deletion/insertion metric, overlay rendering
  xai.py                occlusion sensitivity, map agreement (Spearman), faithfulness vs random maps
  face.py               crop to the largest face (OpenCV Haar cascade)
  imaging.py            EXIF/RGB normalisation, safe URL loading
  verdict.py            verdict rule and the HTML result card
  pipeline.py           analyse(): everything above, without UI
  i18n.py               all user-facing text in English and Arabic
  ui_style.py           Gradio theme (light/dark) and the page stylesheet
weights/                model files (see weights/README.md)
examples/               example images shown under the upload box (any .jpg/.png you add appears)
tests/test_smoke.py     smoke tests with a random model
requirements.txt        runtime dependencies (CPU)
packages.txt            system packages for the Space
THIRD_PARTY_NOTICES.md  licences of UnivFD, OpenAI CLIP and the example image
```

`examples/nasa_astronaut.jpg` is a real, public-domain NASA photograph (via scikit-image). It is useful to check the
face crop and how the models behave on a genuine portrait.
