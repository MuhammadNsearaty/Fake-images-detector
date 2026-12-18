"""Second explanation method (occlusion sensitivity) and the checks that compare explanations.

Why occlusion next to Grad-CAM
------------------------------
Grad-CAM reads *gradients* inside one layer; it can only explain Model A and it
can look convincing while not reflecting what the model really uses. Occlusion
sensitivity is a *perturbation* method: it hides one region at a time and
measures how much the model's fake score actually falls. It is

* model-agnostic: it runs on Model A (DenseNet121) and Model B (UnivFD / CLIP ViT),
* deterministic (no random sampling, unlike LIME/KernelSHAP), and
* cheap enough for a CPU: 7 x 7 = 49 window positions -> 50 forward passes.

Hidden regions are replaced by a Gaussian-blurred copy of the image (kernel 31,
sigma 10), the same baseline as the thesis deletion/insertion metric. Blur
removes the high-frequency traces detectors rely on without pasting an
artificial grey square (which would itself look "unnatural" to a detector).

The score drop is measured on the **logit**, not on P(fake): when P(fake) is
saturated at 0.999 a region can matter a lot while the probability barely
moves, which is why SHAP maps on probabilities were often flat in the thesis.

How explanations are compared
-----------------------------
* ``map_agreement``: Spearman rank correlation between two maps on a 14 x 14
  grid (the thesis compared Grad-CAM and SHAP the same way).
* ``compare_faithfulness``: deletion / insertion AUC (thesis section 3.6.2) for
  every map **and for random maps**. A map that does not beat random maps on
  this image should not be trusted for this image.
"""

from __future__ import annotations

import cv2
import numpy as np

from .gradcam import is_flat

OCC_WINDOW_FRAC = 0.25      # window side = 1/4 of the input side (56 px at 224)
OCC_STRIDE_FRAC = 0.125     # stride = half a window -> 7 x 7 positions at 224
OCC_BATCH_SIZE = 16
BLUR_KERNEL = 31
BLUR_SIGMA = 10.0
COMPARE_GRID = 14           # maps are compared on a 14 x 14 grid
RANDOM_SEEDS = (0, 1, 2)    # random-map baseline = mean over these seeds
RANDOM_CELLS = 7            # random maps are smooth 7 x 7 noise, like a coarse heatmap
FAITH_MARGIN = 0.02         # a map must beat the best random map by at least this (AUC units)


# --------------------------------------------------------------------------- #
# Occlusion sensitivity (torch)
# --------------------------------------------------------------------------- #
def window_positions(size: int, window: int, stride: int) -> list[int]:
    """Start offsets that tile [0, size) with windows of ``window`` px, last one flush with the edge."""
    if window >= size:
        return [0]
    positions = list(range(0, size - window + 1, stride))
    if positions[-1] != size - window:
        positions.append(size - window)
    return positions


def occlusion_sensitivity(model, input_tensor, window_frac: float = OCC_WINDOW_FRAC,
                          stride_frac: float = OCC_STRIDE_FRAC, batch_size: int = OCC_BATCH_SIZE) -> dict:
    """Occlusion map for the single 'fake' logit of ``model`` on a (1, 3, H, W) input.

    Returns a dict with
      map       (H, W) float32 in [0, 1]: positive score drop, rescaled per image
                (1 = hiding this region lowered the fake score the most),
      signed    (H, W) mean logit drop per pixel (negative = hiding it *raised* the score),
      base_logit, base_p_fake, max_logit_drop, max_p_drop, passes, window, stride.
    """
    import torch
    import torchvision.transforms.functional as TF

    _, _, H, W = input_tensor.shape
    win_h, win_w = max(1, round(H * window_frac)), max(1, round(W * window_frac))
    st_h, st_w = max(1, round(H * stride_frac)), max(1, round(W * stride_frac))
    boxes = [(y, x) for y in window_positions(H, win_h, st_h) for x in window_positions(W, win_w, st_w)]
    baseline = TF.gaussian_blur(input_tensor, kernel_size=[BLUR_KERNEL, BLUR_KERNEL],
                                sigma=[BLUR_SIGMA, BLUR_SIGMA])

    drops: list[float] = []
    with torch.no_grad():
        base_logit = float(model(input_tensor).reshape(-1)[0])
        for start in range(0, len(boxes), batch_size):
            chunk = boxes[start:start + batch_size]
            batch = input_tensor.repeat(len(chunk), 1, 1, 1)
            for j, (y, x) in enumerate(chunk):
                batch[j, :, y:y + win_h, x:x + win_w] = baseline[0, :, y:y + win_h, x:x + win_w]
            logits = model(batch).reshape(len(chunk), -1)[:, 0]
            drops.extend((base_logit - logits).tolist())

    total = np.zeros((H, W), dtype=np.float64)
    count = np.zeros((H, W), dtype=np.float64)
    for (y, x), drop in zip(boxes, drops):
        total[y:y + win_h, x:x + win_w] += drop
        count[y:y + win_h, x:x + win_w] += 1
    signed = (total / np.maximum(count, 1)).astype(np.float32)
    positive = np.clip(signed, 0.0, None)
    peak = float(positive.max())
    heat = positive / peak if peak > 1e-6 else np.zeros_like(positive)

    max_drop = float(max(drops)) if drops else 0.0
    sig = lambda v: 1.0 / (1.0 + np.exp(-v))  # noqa: E731
    return {
        "map": heat.astype(np.float32),
        "signed": signed,
        "base_logit": base_logit,
        "base_p_fake": float(sig(base_logit)),
        "max_logit_drop": max_drop,
        "max_p_drop": float(sig(base_logit) - sig(base_logit - max_drop)),
        "passes": len(boxes) + 1,
        "window": [win_h, win_w],
        "stride": [st_h, st_w],
    }


# --------------------------------------------------------------------------- #
# Comparing explanations (numpy + OpenCV, plus torch for faithfulness)
# --------------------------------------------------------------------------- #
def _ranks(values: np.ndarray) -> np.ndarray:
    """Average ranks (ties share their mean rank), as in scipy.stats.rankdata."""
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=np.float64)
    ranks[order] = np.arange(len(values), dtype=np.float64)
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    sums = np.bincount(inverse, weights=ranks)
    return (sums / counts)[inverse]


def map_agreement(a: np.ndarray, b: np.ndarray, grid: int = COMPARE_GRID) -> float | None:
    """Spearman rank correlation of two maps on a ``grid`` x ``grid`` grid; None if either is flat."""
    if is_flat(a) or is_flat(b):
        return None
    small_a = cv2.resize(a.astype(np.float32), (grid, grid), interpolation=cv2.INTER_AREA).ravel()
    small_b = cv2.resize(b.astype(np.float32), (grid, grid), interpolation=cv2.INTER_AREA).ravel()
    if np.ptp(small_a) < 1e-8 or np.ptp(small_b) < 1e-8:
        return None
    rho = np.corrcoef(_ranks(small_a), _ranks(small_b))[0, 1]
    return None if not np.isfinite(rho) else float(rho)


def random_map(shape: tuple[int, int], seed: int, cells: int = RANDOM_CELLS) -> np.ndarray:
    """Smooth random map in [0, 1] (coarse noise upsampled), a control for faithfulness."""
    rng = np.random.default_rng(seed)
    small = rng.random((cells, cells)).astype(np.float32)
    big = cv2.resize(small, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)
    big -= big.min()
    return big / max(float(big.max()), 1e-8)


def compare_faithfulness(model, input_tensor, maps: dict[str, np.ndarray], steps: int = 10,
                         seeds: tuple[int, ...] = RANDOM_SEEDS) -> dict:
    """Deletion/insertion AUC for each map and for random maps.

    score = insertion AUC - deletion AUC (higher = more faithful). A method
    "beats random" only when its score is higher than the score of *every*
    random map by at least ``FAITH_MARGIN`` (with 10-step curves, smaller
    differences are noise: an untrained model "beats" random by ~0.005).
    """
    from .gradcam import deletion_insertion_curves

    _, _, H, W = input_tensor.shape
    rows: dict[str, dict] = {}
    for name, m in maps.items():
        if m is None or is_flat(m):
            continue
        res = deletion_insertion_curves(model, input_tensor, m, steps=steps)
        rows[name] = {"deletion_auc": res["deletion_auc"], "insertion_auc": res["insertion_auc"],
                      "score": res["insertion_auc"] - res["deletion_auc"],
                      "deletion": res["deletion"], "insertion": res["insertion"]}

    random_rows = [deletion_insertion_curves(model, input_tensor, random_map((H, W), s), steps=steps) for s in seeds]
    rand_del = float(np.mean([r["deletion_auc"] for r in random_rows]))
    rand_ins = float(np.mean([r["insertion_auc"] for r in random_rows]))
    best_random = float(max(r["insertion_auc"] - r["deletion_auc"] for r in random_rows))
    random_row = {"deletion_auc": rand_del, "insertion_auc": rand_ins, "score": rand_ins - rand_del,
                  "best_score": best_random, "seeds": list(seeds)}
    for row in rows.values():
        row["beats_random"] = row["score"] > best_random + FAITH_MARGIN
    best = max(rows, key=lambda k: rows[k]["score"]) if rows else None
    if best is not None and not rows[best]["beats_random"]:
        best = None
    return {"methods": rows, "random": random_row, "most_faithful": best, "steps": steps,
            "margin": FAITH_MARGIN}


# --------------------------------------------------------------------------- #
# Text helpers (English by default; detector/i18n.py holds both languages)
# --------------------------------------------------------------------------- #
def agreement_label(rho: float | None, lang: str = "en") -> str:
    from .i18n import agreement_label as _label

    return _label(rho, lang)


def summary_markdown(rho: float | None, faith: dict | None, lang: str = "en") -> str:
    from .i18n import summary_markdown as _summary

    return _summary(rho, faith, lang)
