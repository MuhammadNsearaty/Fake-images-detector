"""Grad-CAM and its faithfulness check (thesis Appendix A.4 and A.5).

``compute_gradcam`` and ``deletion_insertion_curves`` need torch; the rendering
helpers (``render_overlay``) only need numpy + OpenCV.

Reading a single-logit Grad-CAM
-------------------------------
The target is the one output logit, whose sigmoid is P(fake). Grad-CAM keeps
only *positive* evidence (ReLU), so the map shows regions that push the score
towards FAKE. For a confident REAL prediction there may be little or no such
evidence: the map is then weak/flat and should not be over-interpreted.
pytorch-grad-cam rescales every map to [0, 1], so colours are relative within
one image and cannot be compared across images.
"""

from __future__ import annotations

import cv2
import numpy as np

FLAT_CAM_THRESHOLD = 1e-6


# --------------------------------------------------------------------------- #
# torch-dependent parts
# --------------------------------------------------------------------------- #
def compute_gradcam(model, target_layers, input_tensor) -> np.ndarray:
    """Return the Grad-CAM map (H, W) in [0, 1] for logit 0 at input resolution."""
    import torch
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

    with torch.enable_grad(), GradCAM(model=model, target_layers=target_layers) as cam:
        grayscale = cam(input_tensor=input_tensor, targets=[ClassifierOutputTarget(0)])[0]
    model.zero_grad(set_to_none=True)  # free the parameter gradients Grad-CAM produced
    return np.asarray(grayscale, dtype=np.float32)


def deletion_insertion_curves(model, img_tensor, cam: np.ndarray, steps: int = 10) -> dict:
    """Deletion / insertion curves and AUCs, as in thesis Appendix A.5.

    Pixels are ranked by Grad-CAM importance. *Deletion* replaces the top
    fraction with a blurred copy (a faithful map makes P(fake) drop fast, low
    AUC). *Insertion* starts from the blurred image and restores the top pixels
    (P(fake) should rise fast, high AUC).
    """
    import torch
    import torchvision.transforms.functional as TF

    H, W = cam.shape
    order = torch.from_numpy(np.argsort(-cam.flatten()).copy())
    baseline = TF.gaussian_blur(img_tensor, kernel_size=[31, 31], sigma=[10, 10])

    def make_masked(base_img, fill_img, frac):
        k = int(frac * H * W)
        mask = torch.zeros(H * W, device=img_tensor.device)
        mask[order[:k]] = 1
        mask = mask.view(1, 1, H, W)
        return base_img * (1 - mask) + fill_img * mask

    deletion, insertion = [], []
    with torch.no_grad():
        for i in range(steps + 1):
            frac = i / steps
            deletion.append(torch.sigmoid(model(make_masked(img_tensor, baseline, frac))).item())
            insertion.append(torch.sigmoid(model(make_masked(baseline, img_tensor, frac))).item())
    return {
        "fractions": [i / steps for i in range(steps + 1)],
        "deletion": deletion,
        "insertion": insertion,
        "deletion_auc": auc(deletion),
        "insertion_auc": auc(insertion),
    }


def auc(curve) -> float:
    trapezoid = getattr(np, "trapezoid", None) or np.trapz  # np.trapz was renamed in NumPy 2.0
    return float(trapezoid(curve, dx=1.0 / (len(curve) - 1)))


# --------------------------------------------------------------------------- #
# Rendering (numpy + OpenCV only)
# --------------------------------------------------------------------------- #
def is_flat(cam: np.ndarray) -> bool:
    """True when Grad-CAM found no positive evidence for FAKE anywhere."""
    return float(np.max(cam)) < FLAT_CAM_THRESHOLD or float(np.ptp(cam)) < FLAT_CAM_THRESHOLD


def render_overlay(rgb: np.ndarray, cam: np.ndarray, image_weight: float = 0.5,
                   max_side: int = 1024) -> tuple[np.ndarray, np.ndarray]:
    """Resize the map back to the image's own size/aspect and blend it.

    Same formula as ``pytorch_grad_cam.utils.image.show_cam_on_image`` (JET
    colormap, 50/50 blend), done here so large images can be downscaled first.
    Returns (overlay_rgb_uint8, heatmap_rgb_uint8).
    """
    h, w = rgb.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    if scale < 1.0:
        rgb = cv2.resize(rgb, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
        h, w = rgb.shape[:2]
    cam_resized = cv2.resize(cam.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    cam_resized = np.clip(cam_resized, 0.0, 1.0)
    heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    blended = image_weight * (rgb.astype(np.float32) / 255.0) + (1 - image_weight) * (heatmap.astype(np.float32) / 255.0)
    blended = blended / max(float(blended.max()), 1e-8)
    return np.uint8(255 * blended), heatmap
