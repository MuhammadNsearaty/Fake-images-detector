"""Optional "crop to the largest face" step, using OpenCV's bundled Haar cascade.

Model A was trained on face images (GAN-Faces / DeepFakeFace), where the face
fills most of the frame. Feeding it a wide scene shrinks the face to a few
pixels after the 224x224 resize, so cropping first keeps the input close to
the training distribution. If no face is found, the whole image is used.

Needs OpenCV 4.x: OpenCV 5 moved CascadeClassifier to the contrib build and no
longer ships the Haar XML files (requirements.txt pins opencv < 5). A cascade
file can also be given explicitly with HAAR_CASCADE_PATH. If no detector is
available the app keeps working and analyses the whole image.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image

# Haar boxes are tight (brows to chin). Expanding each side by 40% of the box
# size gives a framing similar to aligned face datasets (hair, chin, some background).
DEFAULT_MARGIN = 0.4
DETECT_MAX_SIDE = 800  # detection runs on a downscaled copy for speed


@dataclass
class FaceCrop:
    image: Image.Image                     # the region that is analysed
    found: bool                            # was a face detected?
    box: tuple[int, int, int, int] | None  # (x0, y0, x1, y1) of the crop in the original image
    preview: Image.Image                   # original image with the crop drawn on it
    n_faces: int = 0
    disabled: bool = False                 # True when the user switched cropping off
    unavailable: str | None = None         # why face detection could not run, if it could not

    @property
    def description(self) -> str:
        if self.disabled:
            return "Face crop switched off: the whole image was analysed."
        if self.unavailable:
            return f"Face detector unavailable ({self.unavailable}): the whole image was analysed."
        if not self.found:
            return "No face detected: the whole image was analysed."
        x0, y0, x1, y1 = self.box
        extra = f" ({self.n_faces} faces found, largest used)" if self.n_faces > 1 else ""
        return f"Face crop {x1 - x0}x{y1 - y0}px at ({x0}, {y0}){extra}."


class FaceDetectorUnavailable(RuntimeError):
    pass


@lru_cache(maxsize=1)
def _cascade():
    if not hasattr(cv2, "CascadeClassifier"):
        raise FaceDetectorUnavailable(f"OpenCV {cv2.__version__} has no CascadeClassifier; "
                                      "install opencv-python-headless<5")
    path = os.environ.get("HAAR_CASCADE_PATH") or os.path.join(
        getattr(getattr(cv2, "data", None), "haarcascades", ""), "haarcascade_frontalface_default.xml")
    if not os.path.isfile(path):
        raise FaceDetectorUnavailable(f"Haar cascade file not found ({path}); install opencv-python-headless<5")
    cascade = cv2.CascadeClassifier(path)
    if cascade.empty():
        raise FaceDetectorUnavailable(f"Could not load the Haar cascade from {path}")
    return cascade


def detect_faces(image: Image.Image) -> list[tuple[int, int, int, int]]:
    """Return face boxes as (x, y, w, h) in original-image pixels, largest first."""
    rgb = np.asarray(image.convert("RGB"))
    h, w = rgb.shape[:2]
    scale = min(1.0, DETECT_MAX_SIDE / max(h, w))
    small = cv2.resize(rgb, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA) if scale < 1 else rgb
    gray = cv2.equalizeHist(cv2.cvtColor(small, cv2.COLOR_RGB2GRAY))
    min_side = max(24, int(0.08 * min(small.shape[:2])))
    boxes = _cascade().detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(min_side, min_side))
    faces = [tuple(int(round(v / scale)) for v in box) for box in (boxes if len(boxes) else [])]
    return sorted(faces, key=lambda b: b[2] * b[3], reverse=True)


def expand_box(box: tuple[int, int, int, int], img_w: int, img_h: int,
               margin: float = DEFAULT_MARGIN) -> tuple[int, int, int, int]:
    """Grow an (x, y, w, h) box by ``margin`` per side into a square, clamped to the image."""
    x, y, w, h = box
    side = max(w, h) * (1 + 2 * margin)
    cx, cy = x + w / 2, y + h / 2
    x0, y0 = max(0, int(round(cx - side / 2))), max(0, int(round(cy - side / 2)))
    x1, y1 = min(img_w, int(round(cx + side / 2))), min(img_h, int(round(cy + side / 2)))
    return x0, y0, x1, y1


def draw_box(image: Image.Image, box: tuple[int, int, int, int]) -> Image.Image:
    rgb = np.array(image.convert("RGB"), dtype=np.uint8, copy=True)  # PIL arrays are read-only
    thickness = max(2, round(max(rgb.shape[:2]) / 250))
    cv2.rectangle(rgb, box[:2], (box[2] - 1, box[3] - 1), (255, 200, 0), thickness)
    return Image.fromarray(rgb)


def crop_largest_face(image: Image.Image, margin: float = DEFAULT_MARGIN) -> FaceCrop:
    """Crop to the largest detected face, or return the whole image if there is none."""
    image = image.convert("RGB")
    try:
        faces = detect_faces(image)
    except FaceDetectorUnavailable as exc:
        return FaceCrop(image=image, found=False, box=None, preview=image, unavailable=str(exc))
    if not faces:
        return FaceCrop(image=image, found=False, box=None, preview=image, n_faces=0)
    box = expand_box(faces[0], image.width, image.height, margin)
    return FaceCrop(image=image.crop(box), found=True, box=box, preview=draw_box(image, box), n_faces=len(faces))


def whole_image(image: Image.Image) -> FaceCrop:
    """The 'crop disabled' path, with the same return type."""
    image = image.convert("RGB")
    return FaceCrop(image=image, found=False, box=None, preview=image, n_faces=0, disabled=True)
