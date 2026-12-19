"""Model A: the thesis detector (DenseNet121, single logit, sigmoid = P(fake)).

Loading flow
------------
1. read the checkpoint safely (``weights_only=True``) and normalise its keys;
2. decide the architecture: model_config.json ``arch`` > detection from keys;
3. build it with ``weights=None`` (no ImageNet download: the checkpoint has all
   weights), install a single-logit head matching the checkpoint, and load with
   ``strict=True`` so that any mismatch is reported instead of silently ignored;
4. pick the Grad-CAM target layer (``features.norm5`` for DenseNet,
   ``layer4[-1]`` for ResNet, or ``target_layer`` from the config).

The preprocessing is the thesis ``eval_transform`` (Appendix A.1):
Resize((224, 224)) -> ToTensor -> Normalize(ImageNet mean/std).
"""

from __future__ import annotations

import logging
import threading
import types
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image

from . import checkpoint as ckpt
from .config import ModelAConfig, load_model_a_config, model_a_allow_pickle, model_a_path, model_a_remote

log = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Architecture construction
# --------------------------------------------------------------------------- #
def build_backbone(arch: str) -> nn.Module:
    """Create the bare architecture with random weights (no download)."""
    if arch.startswith("timm:"):
        import timm  # optional dependency, only for timm backbones

        return timm.create_model(arch[len("timm:"):], pretrained=False, num_classes=1)
    import torchvision.models as tvm

    try:
        return tvm.get_model(arch, weights=None)
    except (ValueError, KeyError) as exc:
        raise ckpt.CheckpointError(f"Unknown torchvision architecture {arch!r}") from exc


def _set_submodule(root: nn.Module, path: str, module: nn.Module) -> None:
    parent_path, _, name = path.rpartition(".")
    parent = root.get_submodule(parent_path) if parent_path else root
    if isinstance(parent, nn.Sequential) and name.isdigit():
        parent[int(name)] = module
    else:
        setattr(parent, name, module)


def install_single_logit_head(model: nn.Module, head: ckpt.HeadInfo, state_dict: dict,
                              dropout_p: float = 0.5) -> None:
    """Replace the model's classifier so its parameters match the checkpoint head.

    * ``classifier.weight``   -> classifier = Linear(in, 1)
    * ``classifier.1.weight`` -> classifier = Sequential(Dropout(p), Linear(in, 1))
      (the thesis "regularized" recipe; the same rule covers ``fc.1`` on ResNet).
    If the model already has a Sequential at that place (EfficientNet, ConvNeXt...)
    only the final Linear is swapped. Missing parameter-free slots before the
    Linear become Dropout, which is the identity at inference time.
    """
    linear = nn.Linear(head.in_features, 1, bias=head.has_bias)
    parent_path, _, last = head.path.rpartition(".")

    try:
        existing = model.get_submodule(head.path)
    except AttributeError:
        existing = None

    if existing is not None:
        _set_submodule(model, head.path, linear)
        return

    if not last.isdigit() or not parent_path:
        raise ckpt.CheckpointError(f"Cannot place the output layer {head.path!r} in {type(model).__name__}")

    index = int(last)
    # Any parametrised module before the Linear would have keys like "classifier.0.weight".
    prefix = f"{parent_path}."
    taken = {k[len(prefix):].split(".", 1)[0] for k in state_dict if k.startswith(prefix)}
    if any(t.isdigit() and int(t) != index for t in taken):
        raise ckpt.CheckpointError(
            f"The checkpoint head under {parent_path!r} has several parametrised layers {sorted(taken)}; "
            "describe it in model_config.json or extend install_single_logit_head()."
        )
    layers = [nn.Dropout(p=dropout_p) for _ in range(index)] + [linear]
    _set_submodule(model, parent_path, nn.Sequential(*layers))


def _densenet_forward_no_inplace(self: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """torchvision DenseNet.forward, with ``F.relu(..., inplace=False)``.

    Numerically identical. torchvision applies an *in-place* ReLU right after
    ``features.norm5``; on CPU, pytorch-grad-cam keeps a reference to that very
    tensor as the "activation", so the in-place op would silently overwrite it.
    """
    features = self.features(x)
    out = F.relu(features, inplace=False)
    out = F.adaptive_avg_pool2d(out, (1, 1))
    out = torch.flatten(out, 1)
    return self.classifier(out)


def resolve_layer(model: nn.Module, dotted: str) -> nn.Module:
    """``"layer4.-1"`` -> ``model.layer4[-1]``; ``"features.norm5"`` -> ``model.features.norm5``."""
    module: nn.Module = model
    for part in dotted.split("."):
        if part.lstrip("-").isdigit():
            module = list(module.children())[int(part)]
        else:
            module = getattr(module, part)
    return module


def default_target_layer(model: nn.Module, arch: str) -> nn.Module | None:
    """Grad-CAM layer: thesis choice for DenseNet, ``layer4[-1]`` for ResNet,
    ``features[-1]`` for other torchvision CNNs (EfficientNet, MobileNet,
    ConvNeXt, VGG...), otherwise the last Conv2d / BatchNorm2d."""
    a = arch.lower()
    if "densenet" in a and hasattr(model, "features"):
        return model.features.norm5
    if hasattr(model, "layer4"):  # ResNet / ResNeXt / Wide-ResNet
        return model.layer4[-1]
    if isinstance(getattr(model, "features", None), nn.Sequential):
        return model.features[-1]
    last = None
    for module in model.modules():
        if isinstance(module, (nn.Conv2d, nn.BatchNorm2d)):
            last = module
    return last


# --------------------------------------------------------------------------- #
# The loaded model
# --------------------------------------------------------------------------- #
@dataclass
class ModelA:
    model: nn.Module
    cfg: ModelAConfig
    arch: str
    head_kind: str
    weights_path: Path
    config_path: Path | None
    target_layer: nn.Module | None
    transform: T.Compose = field(init=False)
    lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    def __post_init__(self) -> None:
        size = int(self.cfg.img_size)
        self.transform = T.Compose([
            T.Resize((size, size)),
            T.ToTensor(),
            T.Normalize(self.cfg.mean, self.cfg.std),
        ])

    @property
    def threshold(self) -> float:
        return float(self.cfg.threshold)

    def to_tensor(self, image: Image.Image) -> torch.Tensor:
        return self.transform(image.convert("RGB")).unsqueeze(0)

    def predict_proba(self, image: Image.Image) -> float:
        """P(fake) = sigmoid(logit)."""
        x = self.to_tensor(image)
        with self.lock, torch.no_grad():
            return float(torch.sigmoid(self.model(x)).item())

    def gradcam(self, image: Image.Image) -> np.ndarray:
        """Grad-CAM for the single 'fake' logit, at model input resolution (H, W) in [0, 1].

        Exactly the thesis setup (Appendix A.4): GradCAM(target_layers=[norm5]),
        targets=[ClassifierOutputTarget(0)]. Grad-CAM needs gradients, so this
        must NOT run under torch.no_grad().
        """
        from .gradcam import compute_gradcam

        if self.target_layer is None:
            raise RuntimeError("No Grad-CAM target layer is available for this architecture.")
        x = self.to_tensor(image)
        with self.lock:
            return compute_gradcam(self.model, [self.target_layer], x)

    def deletion_insertion(self, image: Image.Image, cam: np.ndarray, steps: int = 10) -> dict:
        from .gradcam import deletion_insertion_curves

        x = self.to_tensor(image)
        with self.lock:
            return deletion_insertion_curves(self.model, x, cam, steps=steps)

    def occlusion(self, image: Image.Image) -> dict:
        """Occlusion sensitivity map at model input resolution (see detector/xai.py)."""
        from .xai import occlusion_sensitivity

        x = self.to_tensor(image)
        with self.lock:
            return occlusion_sensitivity(self.model, x)

    def compare_faithfulness(self, image: Image.Image, maps: dict, steps: int = 10) -> dict:
        """Deletion/insertion for several maps plus random-map controls (see detector/xai.py)."""
        from .xai import compare_faithfulness

        x = self.to_tensor(image)
        with self.lock:
            return compare_faithfulness(self.model, x, maps, steps=steps)

    def describe(self) -> dict:
        return {
            "name": self.cfg.name,
            "arch": self.arch,
            "head": self.head_kind,
            "weights": str(self.weights_path),
            "config_file": str(self.config_path) if self.config_path else None,
            "img_size": self.cfg.img_size,
            "threshold": self.threshold,
            "trained_on": self.cfg.trained_on,
        }


def download_model_a() -> Path | None:
    """Download Model A (and its .json, if any) from MODEL_A_REPO; None if no repo is configured.

    Files land in the Hugging Face cache, side by side, so the .json is found next to the
    weights exactly as for a local file. Large files are no problem here, unlike a git push.
    """
    remote = model_a_remote()
    if remote is None:
        return None
    from huggingface_hub import hf_hub_download

    log.info("Downloading Model A from %s/%s", remote.repo_id, remote.filename)
    weights = Path(hf_hub_download(remote.repo_id, remote.filename, revision=remote.revision))
    json_name = str(Path(remote.filename).with_suffix(".json"))
    for name in (json_name, "model_config.json"):
        try:
            hf_hub_download(remote.repo_id, name, revision=remote.revision)
            break
        except Exception:  # noqa: BLE001 - the config file is optional
            continue
    return weights


def load_model_a(weights_path: Path | None = None) -> ModelA:
    """Build Model A from a checkpoint (see module docstring)."""
    weights_path = Path(weights_path or model_a_path())
    if not weights_path.is_file():
        downloaded = download_model_a() if model_a_remote() is not None else None
        if downloaded is None:
            raise FileNotFoundError(
                f"Model A weights not found at {weights_path}. Put the thesis checkpoint there "
                "(see weights/README.md), set MODEL_A_PATH, or set MODEL_A_REPO to a Hugging Face model repo."
            )
        weights_path = downloaded
    cfg, cfg_path = load_model_a_config(weights_path)

    state_dict = ckpt.normalise_checkpoint(ckpt.read_checkpoint(weights_path, model_a_allow_pickle()))
    arch = cfg.arch or ckpt.detect_arch(state_dict)
    if not arch:
        raise ckpt.CheckpointError(
            "Could not detect the architecture from the checkpoint keys. Add a model_config.json "
            'next to the weights, e.g. {"arch": "efficientnet_b0"}.'
        )
    head = ckpt.find_single_logit_head(state_dict)
    if cfg.head and cfg.head != head.kind:
        log.warning("model_config.json says head=%r but the checkpoint looks like %r; using the checkpoint.",
                    cfg.head, head.kind)

    model = build_backbone(arch)
    install_single_logit_head(model, head, state_dict, dropout_p=float(cfg.dropout_p))
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing or unexpected:
        raise ckpt.CheckpointError(
            f"Checkpoint does not match {arch}: missing={missing[:6]}{'...' if len(missing) > 6 else ''}, "
            f"unexpected={unexpected[:6]}{'...' if len(unexpected) > 6 else ''}"
        )
    model.eval()

    if type(model).__name__ == "DenseNet":
        model.forward = types.MethodType(_densenet_forward_no_inplace, model)

    target = resolve_layer(model, cfg.target_layer) if cfg.target_layer else default_target_layer(model, arch)
    log.info("Model A loaded: arch=%s head=%s from %s", arch, head.kind, weights_path)
    return ModelA(model=model, cfg=cfg, arch=arch, head_kind=head.kind, weights_path=weights_path,
                  config_path=cfg_path, target_layer=target)


# --------------------------------------------------------------------------- #
# Process-wide cache (Gradio calls the handler from worker threads)
# --------------------------------------------------------------------------- #
_cache_lock = threading.Lock()
_cached: ModelA | None = None
_cached_error: str | None = None


def get_model_a() -> tuple[ModelA | None, str | None]:
    """Return (model, None) or (None, error message). Loads once, then cached."""
    global _cached, _cached_error
    with _cache_lock:
        if _cached is None and _cached_error is None:
            try:
                _cached = load_model_a()
            except Exception as exc:  # noqa: BLE001 - shown in the UI
                log.exception("Model A failed to load")
                _cached_error = str(exc)
        return _cached, _cached_error


def reset_model_a_cache() -> None:
    """Forget the cached model (used by tests and after replacing the weights file)."""
    global _cached, _cached_error
    with _cache_lock:
        _cached, _cached_error = None, None
