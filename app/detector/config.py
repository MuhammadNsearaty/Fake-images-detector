"""Central configuration: file locations, environment variables, model settings.

Everything that a deployer might want to change lives here, so the rest of the
package never reads ``os.environ`` directly.

Environment variables
---------------------
MODEL_A_PATH        Path to Model A weights (default: weights/joint_densenet121.pth)
MODEL_A_REPO        Hugging Face model repo to download Model A from when the local
                    weights file is missing, e.g. "your-name/fake-face-densenet121".
                    The .json next to the weights is downloaded too, if present.
MODEL_A_FILE        File name inside MODEL_A_REPO (default: joint_densenet121.pth)
MODEL_A_REVISION    Branch, tag or commit of MODEL_A_REPO (default: main)
HF_TOKEN            Only needed if MODEL_A_REPO is private.
MODEL_A_CONFIG      Path to a JSON config for Model A (default: <weights>.json or
                    model_config.json next to the weights, if present)
MODEL_A_ALLOW_PICKLE=1
                    Allow loading a checkpoint that is a full pickled nn.Module
                    (torch.save(model)). Only for files you trust.
ENABLE_MODEL_B=0    Disable Model B (UnivFD) completely.
PRELOAD_MODEL_B=1   Load Model B in a background thread at start-up (default on
                    Hugging Face Spaces, off locally).
UNIVFD_FC_PATH      UnivFD linear-probe weights (default: weights/univfd_fc_weights.pth)
UNIVFD_CLIP_PATH    Local CLIP ViT-L/14 checkpoint (OpenAI ViT-L-14.pt or an
                    open_clip state dict). If unset, it is downloaded on first use.
UNIVFD_PREPROCESS   "resize256" (default) or "crop" (paper-exact centre crop).
CLIP_CACHE_DIR      Where the downloaded CLIP checkpoint is cached (default ~/.cache/clip)
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field, fields
from pathlib import Path

log = logging.getLogger(__name__)

APP_DIR = Path(__file__).resolve().parent.parent
WEIGHTS_DIR = APP_DIR / "weights"
EXAMPLES_DIR = APP_DIR / "examples"

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# A probability within +/- this margin of the threshold is reported as UNCERTAIN.
UNCERTAIN_MARGIN = 0.15


def _env_flag(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None or value.strip() == "":
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def running_on_hf_space() -> bool:
    """Hugging Face Spaces set SPACE_ID in the container environment."""
    return bool(os.environ.get("SPACE_ID"))


# --------------------------------------------------------------------------- #
# Model A (thesis model)
# --------------------------------------------------------------------------- #
@dataclass
class ModelAConfig:
    """Settings for Model A. Every field can be overridden by model_config.json.

    ``arch`` / ``head`` = None means "detect from the checkpoint keys".
    ``arch`` accepts any torchvision model name (``densenet121``, ``resnet50``,
    ``efficientnet_b0``, ``convnext_tiny``...) or ``timm:<name>`` for timm.
    """

    arch: str | None = None
    head: str | None = None  # "dropout_linear" | "linear" | None (auto)
    img_size: int = 224
    mean: list[float] = field(default_factory=lambda: list(IMAGENET_MEAN))
    std: list[float] = field(default_factory=lambda: list(IMAGENET_STD))
    threshold: float = 0.5
    dropout_p: float = 0.5
    target_layer: str | None = None  # dotted path, e.g. "features.norm5" or "layer4.-1"
    name: str = "Model A: thesis DenseNet121 (jointly trained)"
    trained_on: str = (
        "Face images: GAN-Faces (StyleGAN) + DeepFakeFace (Stable Diffusion 1.5), "
        "142k images. Test accuracy 99.09% (GAN-Faces) / 98.49% (DFF)."
    )


def model_a_path() -> Path:
    return Path(os.environ.get("MODEL_A_PATH", WEIGHTS_DIR / "joint_densenet121.pth")).expanduser()


@dataclass(frozen=True)
class ModelARemote:
    repo_id: str
    filename: str
    revision: str | None


def model_a_remote() -> ModelARemote | None:
    """Where to download Model A from when the local file is missing (MODEL_A_REPO), or None."""
    repo = os.environ.get("MODEL_A_REPO", "").strip()
    if not repo:
        return None
    return ModelARemote(repo_id=repo, filename=os.environ.get("MODEL_A_FILE", "joint_densenet121.pth").strip(),
                        revision=os.environ.get("MODEL_A_REVISION", "").strip() or None)


def model_a_allow_pickle() -> bool:
    return _env_flag("MODEL_A_ALLOW_PICKLE", False)


def find_model_a_config_file(weights_path: Path) -> Path | None:
    """Explicit env var first, then ``<weights stem>.json``, then ``model_config.json``."""
    explicit = os.environ.get("MODEL_A_CONFIG")
    if explicit:
        return Path(explicit).expanduser()
    for candidate in (weights_path.with_suffix(".json"), weights_path.parent / "model_config.json"):
        if candidate.is_file():
            return candidate
    return None


def load_model_a_config(weights_path: Path) -> tuple[ModelAConfig, Path | None]:
    """Return the config (defaults overlaid with the JSON file, if any) and the file used."""
    cfg = ModelAConfig()
    cfg_file = find_model_a_config_file(weights_path)
    if cfg_file is None:
        return cfg, None
    with open(cfg_file, encoding="utf-8") as fh:
        data = json.load(fh)
    known = {f.name for f in fields(ModelAConfig)}
    for key, value in data.items():
        if key in known:
            setattr(cfg, key, value)
        else:
            log.info("model_config.json: ignoring unknown field %r", key)
    # Normalise a few common spellings so a hand-written JSON "just works".
    if cfg.arch:
        cfg.arch = str(cfg.arch).strip()
        if not cfg.arch.startswith("timm:"):
            cfg.arch = cfg.arch.lower()
    if cfg.head:
        cfg.head = str(cfg.head).strip().lower()
    return cfg, cfg_file


# --------------------------------------------------------------------------- #
# Model B (UnivFD, Ojha et al., CVPR 2023)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ModelBSettings:
    enabled: bool
    preload: bool
    fc_path: Path
    clip_path: Path | None
    preprocess: str
    cache_dir: Path


def model_b_settings() -> ModelBSettings:
    clip_path = os.environ.get("UNIVFD_CLIP_PATH")
    preprocess = os.environ.get("UNIVFD_PREPROCESS", "resize256").strip().lower()
    if preprocess not in {"resize256", "crop"}:
        log.warning("UNIVFD_PREPROCESS=%r is not valid; using 'resize256'", preprocess)
        preprocess = "resize256"
    return ModelBSettings(
        enabled=_env_flag("ENABLE_MODEL_B", True),
        preload=_env_flag("PRELOAD_MODEL_B", running_on_hf_space()),
        fc_path=Path(os.environ.get("UNIVFD_FC_PATH", WEIGHTS_DIR / "univfd_fc_weights.pth")).expanduser(),
        clip_path=Path(clip_path).expanduser() if clip_path else None,
        preprocess=preprocess,
        cache_dir=Path(os.environ.get("CLIP_CACHE_DIR", Path.home() / ".cache" / "clip")).expanduser(),
    )
