"""Model B: UnivFD, a published general-purpose detector used as a second opinion.

Ojha, Li & Lee, "Towards Universal Fake Image Detectors that Generalize Across
Generative Models", CVPR 2023. Code + weights: github.com/WisconsinAIVision/UniversalFakeDetect
(MIT License).

How it works: a frozen CLIP ViT-L/14 image encoder turns the image into a
768-d embedding; a single linear layer (``fc_weights.pth``, trained on ProGAN
real/fake images only) maps it to one logit. In the official code
(validate.py) ``sigmoid(logit)`` is the fake score, labels are 0 = real /
1 = fake (folders ``0_real`` / ``1_fake``) and accuracy is reported at
threshold 0.5. Same convention as Model A.

Weights
-------
* the linear probe (4 KB) ships in ``weights/univfd_fc_weights.pth`` (copied
  from the repo; re-downloaded from GitHub if missing, SHA-256 checked);
* the CLIP ViT-L/14 backbone (OpenAI weights) is fetched on first use from, in
  order: UNIVFD_CLIP_PATH (local file) > the CLIP cache dir > Hugging Face
  ``timm/vit_large_patch14_clip_224.openai`` > OpenAI's own CDN (SHA-256 checked).

Preprocessing
-------------
Official evaluation: CenterCrop(224) -> ToTensor -> Normalize(CLIP mean/std),
with no resize, on ~256 px benchmark images. User uploads are often much
larger, and a 224 px centre crop of a 4000 px photo would be a tiny patch, so by
default we first resize the short side to 256 (bicubic), which reproduces the
benchmark geometry exactly for 256 px images. Set UNIVFD_PREPROCESS=crop for the
paper-exact pipeline.
"""

from __future__ import annotations

import hashlib
import logging
import shutil
import tempfile
import threading
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn as nn
import torchvision.transforms as T
from PIL import Image

from .clip_vit import visual_state_dict, vit_l14
from .config import ModelBSettings, model_b_settings

log = logging.getLogger(__name__)

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)

FC_URL = "https://raw.githubusercontent.com/WisconsinAIVision/UniversalFakeDetect/main/pretrained_weights/fc_weights.pth"
FC_SHA256 = "477100745713bcc957beb2b40859536859b6483fd6301b3b9293151b194c7847"

# OpenAI's official URL; the path segment before the file name is its SHA-256.
OPENAI_VITL14_URL = ("https://openaipublic.azureedge.net/clip/models/"
                     "b8cca3fd41ae0c99ba7e8951adf17d267cdb84cd88be6f7c2e0eca1737a03836/ViT-L-14.pt")
OPENAI_VITL14_SHA256 = "b8cca3fd41ae0c99ba7e8951adf17d267cdb84cd88be6f7c2e0eca1737a03836"
HF_REPO = "timm/vit_large_patch14_clip_224.openai"
HF_FILES = ("open_clip_model.safetensors", "open_clip_pytorch_model.bin")

NAME = "Model B: UnivFD (Ojha et al., CVPR 2023)"
TRAINED_ON = "ProGAN real/fake images (20 LSUN object categories); evaluated on unseen GANs and diffusion models."


# --------------------------------------------------------------------------- #
# Download / file helpers
# --------------------------------------------------------------------------- #
def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _download(url: str, target: Path, sha256: str | None, timeout: float = 60.0) -> Path:
    """Download to a temp file, verify the hash, then move into place atomically."""
    target.parent.mkdir(parents=True, exist_ok=True)
    log.info("Downloading %s -> %s", url, target)
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False, suffix=".part") as tmp:
        tmp_path = Path(tmp.name)
        try:
            with urllib.request.urlopen(url, timeout=timeout) as resp:  # noqa: S310 - fixed https URL
                shutil.copyfileobj(resp, tmp, length=1 << 20)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise
    if sha256 and _sha256(tmp_path) != sha256:
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(f"SHA-256 mismatch for {url}")
    tmp_path.replace(target)
    return target


def _load_any_clip_checkpoint(path: Path) -> dict:
    """Read an OpenAI TorchScript archive, a torch state dict or a safetensors file."""
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        return load_file(str(path))
    try:  # OpenAI's ViT-L-14.pt is a TorchScript archive (this is what clip.load does)
        return torch.jit.load(str(path), map_location="cpu").state_dict()
    except RuntimeError:
        obj = torch.load(path, map_location="cpu", weights_only=True)
        return obj.get("state_dict", obj) if isinstance(obj, dict) else obj


def _clip_checkpoint_candidates(settings: ModelBSettings):
    """Yield (description, callable returning a local path) in priority order."""
    if settings.clip_path:
        yield f"UNIVFD_CLIP_PATH={settings.clip_path}", lambda: settings.clip_path

    cached = settings.cache_dir / "ViT-L-14.pt"
    if cached.is_file():
        yield f"cache {cached}", lambda: cached

    def from_hf(filename: str):
        def fetch() -> Path:
            from huggingface_hub import hf_hub_download

            return Path(hf_hub_download(HF_REPO, filename))
        return fetch

    for filename in HF_FILES:
        yield f"huggingface.co/{HF_REPO}/{filename}", from_hf(filename)

    yield OPENAI_VITL14_URL, lambda: _download(OPENAI_VITL14_URL, cached, OPENAI_VITL14_SHA256, timeout=120)


def load_clip_vitl14(settings: ModelBSettings) -> tuple[nn.Module, str]:
    """Build the CLIP ViT-L/14 image encoder and load OpenAI's weights."""
    errors = []
    for description, get_path in _clip_checkpoint_candidates(settings):
        try:
            path = Path(get_path())
            if not path.is_file():
                raise FileNotFoundError(path)
            encoder = vit_l14()
            encoder.load_state_dict(visual_state_dict(_load_any_clip_checkpoint(path)), strict=True)
            return encoder.float().eval(), description
        except Exception as exc:  # noqa: BLE001 - try the next source
            log.warning("CLIP ViT-L/14 from %s failed: %s", description, exc)
            errors.append(f"{description}: {exc.__class__.__name__}: {exc}")
    raise RuntimeError("Could not obtain CLIP ViT-L/14 weights. Tried:\n  " + "\n  ".join(errors))


def load_fc(settings: ModelBSettings) -> nn.Linear:
    path = settings.fc_path
    if not path.is_file():
        _download(FC_URL, path, FC_SHA256)
    state = torch.load(path, map_location="cpu", weights_only=True)  # {'weight': [1, 768], 'bias': [1]}
    fc = nn.Linear(768, 1)
    fc.load_state_dict(state)
    return fc.eval()


def build_transform(mode: str) -> T.Compose:
    steps = [] if mode == "crop" else [T.Resize(256, interpolation=T.InterpolationMode.BICUBIC)]
    return T.Compose(steps + [T.CenterCrop(224), T.ToTensor(), T.Normalize(CLIP_MEAN, CLIP_STD)])


# --------------------------------------------------------------------------- #
# The model
# --------------------------------------------------------------------------- #
class UnivFD(nn.Module):
    """features = CLIP.encode_image(x); logit = fc(features). Output: one logit."""

    def __init__(self, encoder: nn.Module, fc: nn.Linear):
        super().__init__()
        self.encoder = encoder
        self.fc = fc

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.encoder(x))


@dataclass
class ModelB:
    model: UnivFD
    transform: T.Compose
    preprocess_mode: str
    clip_source: str
    threshold: float = 0.5
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def predict_proba(self, image: Image.Image) -> float:
        x = self.transform(image.convert("RGB")).unsqueeze(0)
        with self.lock, torch.no_grad():
            return float(torch.sigmoid(self.model(x)).item())

    def input_box(self, image: Image.Image) -> tuple[int, int, int, int]:
        """The square of the original image that the model actually sees (after resize + centre crop)."""
        w, h = image.size
        side = 224.0 if self.preprocess_mode == "crop" else 224.0 * min(w, h) / 256.0
        side = min(side, w, h)
        left, top = round((w - side) / 2), round((h - side) / 2)
        return left, top, min(w, round(left + side)), min(h, round(top + side))

    def occlusion(self, image: Image.Image) -> tuple[dict, Image.Image]:
        """Occlusion map for UnivFD and the image region it refers to (the 224 px centre crop)."""
        from .xai import occlusion_sensitivity

        image = image.convert("RGB")
        x = self.transform(image).unsqueeze(0)
        with self.lock:
            occ = occlusion_sensitivity(self.model, x, batch_size=8)
        return occ, image.crop(self.input_box(image))

    def describe(self) -> dict:
        return {"name": NAME, "backbone": "CLIP ViT-L/14 (OpenAI), frozen", "clip_weights": self.clip_source,
                "preprocess": self.preprocess_mode, "threshold": self.threshold, "trained_on": TRAINED_ON}


def load_model_b(settings: ModelBSettings | None = None, encoder: nn.Module | None = None) -> ModelB:
    """``encoder`` can be injected (tests use a tiny random one instead of the 1.2 GB ViT)."""
    settings = settings or model_b_settings()
    fc = load_fc(settings)
    source = "injected"
    if encoder is None:
        encoder, source = load_clip_vitl14(settings)
    return ModelB(model=UnivFD(encoder, fc).eval(), transform=build_transform(settings.preprocess),
                  preprocess_mode=settings.preprocess, clip_source=source)


# --------------------------------------------------------------------------- #
# Lazy, thread-safe singleton with a status the UI can show
# --------------------------------------------------------------------------- #
class _LazyModelB:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.model: ModelB | None = None
        self.error: str | None = None
        self.loading = False

    def status(self) -> str:
        if not model_b_settings().enabled:
            return "disabled (ENABLE_MODEL_B=0)"
        if self.model is not None:
            return f"ready (CLIP weights from {self.model.clip_source})"
        if self.error:
            return f"unavailable: {self.error.splitlines()[0]}"
        return "loading…" if self.loading else "not loaded yet (loads on first use; one-time download of about 1-2 GB)"

    def get(self) -> tuple[ModelB | None, str | None]:
        if not model_b_settings().enabled:
            return None, "Model B is disabled (ENABLE_MODEL_B=0)."
        with self._lock:  # a second caller waits for the first load instead of starting another
            if self.model is None and self.error is None:
                self.loading = True
                try:
                    self.model = load_model_b()
                except Exception as exc:  # noqa: BLE001 - reported in the UI
                    log.exception("Model B failed to load")
                    self.error = str(exc)
                finally:
                    self.loading = False
            return self.model, self.error

    def preload_in_background(self) -> None:
        if model_b_settings().enabled:
            threading.Thread(target=self.get, name="preload-model-b", daemon=True).start()

    def reset(self) -> None:
        with self._lock:
            self.model, self.error = None, None


MODEL_B = _LazyModelB()
