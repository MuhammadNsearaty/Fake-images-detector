"""Checkpoint inspection helpers (framework-light).

These functions only look at state-dict *keys* and tensor *shapes*, so they work
on torch tensors and also on numpy arrays (which is how the unit tests exercise
them without a model). ``torch`` is imported lazily, only by ``read_checkpoint``.

What is handled
---------------
* a plain ``model.state_dict()`` (the thesis format)
* a dict wrapping it: {"model_state_dict": ...}, {"state_dict": ...}, {"model": ...}, ...
* key prefixes added by DataParallel (``module.``), torch.compile (``_orig_mod.``)
  or Lightning-style wrappers (``model.``)
* architecture detection: DenseNet-121/161/169/201 and ResNet-18/34/50/101/152
* head detection: the single-logit output layer, e.g. ``classifier.1.weight``
  (Dropout + Linear, the thesis "regularized" recipe) or ``classifier.weight``
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

WRAPPER_KEYS = ("model_state_dict", "state_dict", "model", "net", "network", "weights", "params")
STRIP_PREFIXES = ("module.", "_orig_mod.", "model.")


class CheckpointError(RuntimeError):
    """Raised with a human-readable message when a checkpoint cannot be used."""


def _is_tensor_like(value: Any) -> bool:
    return hasattr(value, "shape") and hasattr(value, "ndim")


def _looks_like_state_dict(obj: Any) -> bool:
    return (
        isinstance(obj, Mapping)
        and len(obj) > 0
        and all(isinstance(k, str) for k in obj)
        and sum(_is_tensor_like(v) for v in obj.values()) >= max(1, len(obj) // 2)
    )


def read_checkpoint(path: Path, allow_pickle: bool = False) -> Any:
    """Load a file saved with ``torch.save`` on CPU.

    ``weights_only=True`` is used first: it can only rebuild tensors and plain
    containers, so a malicious file cannot run code. A full pickled ``nn.Module``
    needs ``allow_pickle=True`` (env MODEL_A_ALLOW_PICKLE=1), for trusted files only.
    """
    import torch

    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:  # noqa: BLE001 - re-raised with context below
        if not allow_pickle:
            raise CheckpointError(
                f"Could not load {path.name} as a plain state_dict ({exc.__class__.__name__}: {exc}). "
                "If this file is a full pickled model (torch.save(model)), either re-save it with "
                "torch.save(model.state_dict(), path) or set MODEL_A_ALLOW_PICKLE=1 (trusted files only)."
            ) from exc
        return torch.load(path, map_location="cpu", weights_only=False)


def extract_state_dict(obj: Any) -> dict[str, Any]:
    """Return the ``{name: tensor}`` mapping inside whatever ``torch.load`` returned."""
    if hasattr(obj, "state_dict") and callable(obj.state_dict) and not isinstance(obj, Mapping):
        obj = obj.state_dict()  # a full nn.Module was saved
    if _looks_like_state_dict(obj):
        return dict(obj)
    if isinstance(obj, Mapping):
        for key in WRAPPER_KEYS:
            if key in obj:
                inner = obj[key]
                if hasattr(inner, "state_dict") and not isinstance(inner, Mapping):
                    inner = inner.state_dict()
                if _looks_like_state_dict(inner):
                    return dict(inner)
        # Last resort: the first value that looks like a state dict.
        for value in obj.values():
            if _looks_like_state_dict(value):
                return dict(value)
    raise CheckpointError(
        "The checkpoint does not contain a recognisable state_dict "
        f"(top-level type: {type(obj).__name__}; keys: {list(obj)[:8] if isinstance(obj, Mapping) else 'n/a'})."
    )


def strip_prefixes(state_dict: Mapping[str, Any]) -> dict[str, Any]:
    """Remove wrapper prefixes shared by *all* keys (repeatedly, e.g. ``module.model.``)."""
    sd = dict(state_dict)
    changed = True
    while changed and sd:
        changed = False
        for prefix in STRIP_PREFIXES:
            if all(k.startswith(prefix) for k in sd):
                sd = {k[len(prefix):]: v for k, v in sd.items()}
                changed = True
    return sd


def normalise_checkpoint(obj: Any) -> dict[str, Any]:
    """``extract_state_dict`` + ``strip_prefixes`` in one call."""
    return strip_prefixes(extract_state_dict(obj))


# --------------------------------------------------------------------------- #
# Architecture and head detection
# --------------------------------------------------------------------------- #
_DENSENET_BY_BLOCK3 = {24: "densenet121", 32: "densenet169", 48: "densenet201", 36: "densenet161"}
_RESNET_BY_LAYER3 = {(2, False): "resnet18", (6, False): "resnet34", (6, True): "resnet50",
                     (23, True): "resnet101", (36, True): "resnet152"}


def detect_arch(state_dict: Mapping[str, Any]) -> str | None:
    """Guess a torchvision architecture name from the keys, or None if unknown."""
    keys = list(state_dict)
    if any(k.startswith("features.denseblock") for k in keys):
        layers = {m.group(1) for k in keys if (m := re.match(r"features\.denseblock3\.denselayer(\d+)\.", k))}
        name = _DENSENET_BY_BLOCK3.get(len(layers))
        if name == "densenet161" or (name is None and "features.conv0.weight" in state_dict
                                     and state_dict["features.conv0.weight"].shape[0] == 96):
            return "densenet161"
        return name
    if any(k.startswith("layer4.") for k in keys) and "conv1.weight" in state_dict:
        blocks = {m.group(1) for k in keys if (m := re.match(r"layer3\.(\d+)\.", k))}
        bottleneck = any(k.startswith("layer1.0.conv3.") for k in keys)
        return _RESNET_BY_LAYER3.get((len(blocks), bottleneck))
    return None


@dataclass(frozen=True)
class HeadInfo:
    path: str          # module path of the output Linear, e.g. "classifier.1"
    in_features: int
    has_bias: bool

    @property
    def kind(self) -> str:
        """'dropout_linear' when the Linear sits at index >0 of a Sequential."""
        last = self.path.rsplit(".", 1)[-1]
        return "dropout_linear" if last.isdigit() and int(last) > 0 else "linear"


def find_single_logit_head(state_dict: Mapping[str, Any]) -> HeadInfo:
    """Find the output layer: a 2-D ``*.weight`` with exactly one output row.

    For the thesis model this is ``classifier.1.weight`` with shape [1, 1024].
    If several match (unusual), the last one in state-dict order wins, because
    PyTorch stores modules in definition order and the head is defined last.
    """
    candidates = [k for k, v in state_dict.items()
                  if k.endswith(".weight") and _is_tensor_like(v) and v.ndim == 2 and v.shape[0] == 1]
    if not candidates:
        multi = [f"{k} {tuple(v.shape)}" for k, v in state_dict.items()
                 if k.endswith(".weight") and _is_tensor_like(v) and v.ndim == 2][-3:]
        raise CheckpointError(
            "No single-logit output layer found (expected a Linear(…, 1), e.g. 'classifier.1.weight' "
            f"with shape [1, 1024]). Last linear layers in the file: {multi or 'none'}."
        )
    key = candidates[-1]
    path = key[: -len(".weight")]
    return HeadInfo(path=path, in_features=int(state_dict[key].shape[1]), has_bias=f"{path}.bias" in state_dict)
