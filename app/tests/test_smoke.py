"""Smoke tests with a RANDOM model (no real checkpoint needed).

    pip install -r requirements-dev.txt
    python -m pytest -q tests          # or simply: python tests/test_smoke.py

Tests that need torch / gradio are skipped automatically when those packages
are missing. Random checkpoints are written to a temporary directory, never
into weights/.
"""

from __future__ import annotations

import contextlib
import importlib.util
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

APP_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(APP_DIR))

from detector import checkpoint as ckpt  # noqa: E402
from detector import face  # noqa: E402
from detector.gradcam import auc, is_flat, render_overlay  # noqa: E402
from detector.imaging import load_image_from_url, prepare_image  # noqa: E402
from detector.verdict import FAKE, REAL, UNCERTAIN, ModelResult, combine, render_card  # noqa: E402

EXAMPLE_FACE = APP_DIR / "examples" / "nasa_astronaut.jpg"


def _require(module: str) -> None:
    if importlib.util.find_spec(module) is None:
        raise unittest.SkipTest(f"{module} is not installed")


@contextlib.contextmanager
def _env(**values):
    old = {k: os.environ.get(k) for k in values}
    os.environ.update({k: str(v) for k, v in values.items()})
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _synthetic_image(w=320, h=240) -> Image.Image:
    """A smooth colour gradient with a few shapes: no face in it."""
    yy, xx = np.mgrid[0:h, 0:w]
    rgb = np.stack([xx * 255 / w, yy * 255 / h, np.full_like(xx, 128)], axis=-1).astype(np.uint8)
    rgb[60:120, 40:200] = (30, 30, 200)
    return Image.fromarray(rgb)


# =========================================================================== #
# Pure-Python tests (numpy / OpenCV / PIL only)
# =========================================================================== #
def _fake_densenet121_keys(head: str = "classifier.1") -> dict:
    """Key layout of torchvision densenet121 with numpy arrays standing in for tensors."""
    sd = {"features.conv0.weight": np.zeros((64, 3, 7, 7))}
    for block, n in zip((1, 2, 3, 4), (6, 12, 24, 16)):
        for i in range(1, n + 1):
            sd[f"features.denseblock{block}.denselayer{i}.conv1.weight"] = np.zeros((128, 64, 1, 1))
    sd["features.norm5.weight"] = np.zeros(1024)
    sd[f"{head}.weight"] = np.zeros((1, 1024))
    sd[f"{head}.bias"] = np.zeros(1)
    return sd


def _fake_resnet50_keys(head: str = "fc.1") -> dict:
    sd = {"conv1.weight": np.zeros((64, 3, 7, 7))}
    for layer, n in zip((1, 2, 3, 4), (3, 4, 6, 3)):
        for i in range(n):
            for conv in ("conv1", "conv2", "conv3"):
                sd[f"layer{layer}.{i}.{conv}.weight"] = np.zeros((64, 64, 1, 1))
    sd[f"{head}.weight"] = np.zeros((1, 2048))
    sd[f"{head}.bias"] = np.zeros(1)
    return sd


def test_checkpoint_key_variants_pure():
    base = _fake_densenet121_keys()
    variants = {
        "plain": base,
        "module_prefix": {f"module.{k}": v for k, v in base.items()},
        "wrapped_model_state_dict": {"model_state_dict": base, "epoch": 7, "optimizer_state_dict": {"state": {}}},
        "wrapped_state_dict_with_prefix": {"state_dict": {f"module.{k}": v for k, v in base.items()}},
    }
    for name, obj in variants.items():
        sd = ckpt.normalise_checkpoint(obj)
        assert set(sd) == set(base), name
        assert ckpt.detect_arch(sd) == "densenet121", name
        head = ckpt.find_single_logit_head(sd)
        assert (head.path, head.in_features, head.kind) == ("classifier.1", 1024, "dropout_linear"), name

    linear = ckpt.find_single_logit_head(_fake_densenet121_keys("classifier"))
    assert (linear.path, linear.kind) == ("classifier", "linear")

    for head_path, kind in (("fc.1", "dropout_linear"), ("fc", "linear")):
        sd = _fake_resnet50_keys(head_path)
        assert ckpt.detect_arch(sd) == "resnet50"
        info = ckpt.find_single_logit_head(sd)
        assert (info.path, info.in_features, info.kind) == (head_path, 2048, kind)


def test_checkpoint_errors_are_readable():
    with contextlib.suppress(ckpt.CheckpointError):
        ckpt.extract_state_dict({"epoch": 3})
        raise AssertionError("expected CheckpointError")
    with contextlib.suppress(ckpt.CheckpointError):
        ckpt.find_single_logit_head({"fc.weight": np.zeros((2, 10))})
        raise AssertionError("expected CheckpointError")


def test_verdict_rule():
    a = lambda p: ModelResult("Model A: x", p)  # noqa: E731
    b = lambda p: ModelResult("Model B: y", p)  # noqa: E731
    assert combine([a(0.95), b(0.90)]).label == FAKE
    assert combine([a(0.05), b(0.10)]).label == REAL
    assert combine([a(0.95), b(0.05)]).label == UNCERTAIN          # disagreement
    assert combine([a(0.55), ModelResult("Model B: y", None, error="off")]).label == UNCERTAIN
    assert combine([a(0.99), ModelResult("Model B: y", None)]).label == FAKE
    assert combine([ModelResult("A", None), ModelResult("B", None)]).label == "N/A"
    html_card = render_card(combine([a(0.9), b(0.2)]), [a(0.9), b(0.2)])
    assert "Uncertain" in html_card and "90.0%" in html_card and "fid-unsure" in html_card


def test_bilingual_card_and_notes_pure():
    from detector import i18n

    a = ModelResult("Model A: thesis DenseNet121", 0.9, kind="a", note_key="no_face")
    b = ModelResult("Model B: UnivFD", 0.8, kind="b", note_key="general")
    verdict = combine([a, b])
    assert verdict.reason_key == "agree" and verdict.label == FAKE
    en, ar = render_card(verdict, [a, b], "en"), render_card(verdict, [a, b], "ar")
    assert "Likely AI-generated" in en and "No face found" in en and "85.0%" in en
    assert "مولَّدة على الأرجح" in ar and "النموذجان متفقان" in ar and "لم يُعثر على وجه" in ar
    assert "<script" not in render_card(verdict, [ModelResult("<script>x</script>", 0.5)], "en")  # names are escaped
    only = combine([a, ModelResult("B", None, kind="b")])
    assert i18n.reason(only, "ar") == "لم يتوفر إلا النموذج A." and i18n.reason(only, "en") == "Only Model A was available."
    faith = {"methods": {"Grad-CAM": {"deletion_auc": .3, "insertion_auc": .6, "score": .3, "beats_random": True}},
             "random": {"deletion_auc": .5, "insertion_auc": .5, "score": 0.0, "best_score": .01, "seeds": [0, 1, 2]},
             "most_faithful": "Grad-CAM", "margin": 0.02}
    assert "Most faithful on this image: **Grad-CAM**" in i18n.summary_markdown(0.7, faith, "en")
    assert "الأكثر وفاءً" in i18n.summary_markdown(0.7, faith, "ar") and "اتفاق قوي" in i18n.summary_markdown(0.7, faith, "ar")
    for key, entry in i18n.UI.items():                               # every string exists in both languages
        assert entry["en"] and entry["ar"], key
    assert i18n.norm("fr") == "en"


def test_face_crop_fallback_on_synthetic_image():
    img = _synthetic_image()
    crop = face.crop_largest_face(img)
    assert not crop.found and crop.image.size == img.size
    assert ("No face" in crop.description) or crop.unavailable  # unavailable: OpenCV without Haar cascades
    off = face.whole_image(img)
    assert off.disabled and "switched off" in off.description
    # Box geometry: expanded, square where possible, clamped to the image.
    assert face.expand_box((100, 100, 50, 50), 400, 400, margin=0.4) == (80, 80, 170, 170)
    assert face.expand_box((0, 0, 50, 50), 60, 60, margin=0.4) == (0, 0, 60, 60)


def test_face_crop_on_real_photo():
    if not EXAMPLE_FACE.is_file():
        raise unittest.SkipTest("example image missing")
    img = Image.open(EXAMPLE_FACE)
    crop = face.crop_largest_face(img)
    if crop.unavailable:
        raise unittest.SkipTest(crop.unavailable)
    assert crop.found, "Haar cascade should find the astronaut's face"
    x0, y0, x1, y1 = crop.box
    assert 0 <= x0 < x1 <= img.width and 0 <= y0 < y1 <= img.height
    assert crop.image.size == (x1 - x0, y1 - y0)
    assert crop.preview.size == img.size


def test_overlay_rendering_keeps_aspect():
    rgb = np.asarray(_synthetic_image(300, 180))
    cam = np.random.default_rng(0).random((224, 224)).astype(np.float32)
    overlay, heat = render_overlay(rgb, cam)
    assert overlay.shape == rgb.shape and heat.shape == rgb.shape and overlay.dtype == np.uint8
    big = np.zeros((2000, 1000, 3), np.uint8)
    overlay, _ = render_overlay(big, cam, max_side=1024)
    assert overlay.shape[:2] == (1024, 512)
    assert is_flat(np.zeros((7, 7))) and not is_flat(cam)
    assert abs(auc([1.0, 1.0, 1.0]) - 1.0) < 1e-9


def test_image_helpers():
    rgba = Image.new("RGBA", (10, 10), (255, 0, 0, 128))
    assert prepare_image(rgba).mode == "RGB"
    for bad in ("ftp://example.com/x.png", "not a url", "http://127.0.0.1/x.png", "http://localhost/x.png"):
        try:
            load_image_from_url(bad)
        except ValueError:
            continue
        raise AssertionError(f"{bad} should be refused")


# =========================================================================== #
# torch tests: random DenseNet121 / ResNet50 checkpoints
# =========================================================================== #
def _save_random_checkpoints(tmp: Path) -> dict[str, Path]:
    import torch
    import torch.nn as nn
    import torchvision.models as tvm

    torch.manual_seed(0)
    dn = tvm.densenet121(weights=None)
    dn.classifier = nn.Sequential(nn.Dropout(p=0.5), nn.Linear(1024, 1))  # thesis "regularized" head
    dn_sd = dn.state_dict()
    dn_lin = tvm.densenet121(weights=None)
    dn_lin.classifier = nn.Linear(1024, 1)
    rn = tvm.resnet50(weights=None)
    rn.fc = nn.Sequential(nn.Dropout(p=0.5), nn.Linear(2048, 1))
    rn_lin = tvm.resnet50(weights=None)
    rn_lin.fc = nn.Linear(2048, 1)

    files = {
        "dense_regularized": dn_sd,
        "dense_linear": dn_lin.state_dict(),
        "dense_module_prefix": {f"module.{k}": v for k, v in dn_sd.items()},
        "dense_wrapped": {"model_state_dict": dn_sd, "epoch": 3},
        "dense_wrapped_state_dict": {"state_dict": {f"module.{k}": v for k, v in dn_sd.items()}},
        "resnet_regularized": rn.state_dict(),
        "resnet_linear": rn_lin.state_dict(),
    }
    paths = {}
    for name, obj in files.items():
        paths[name] = tmp / f"{name}.pth"
        torch.save(obj, paths[name])
    return paths


def test_model_a_loader_inference_gradcam():
    _require("torch")
    _require("torchvision")
    _require("pytorch_grad_cam")
    from detector.model_a import load_model_a

    with tempfile.TemporaryDirectory() as d:
        paths = _save_random_checkpoints(Path(d))
        img = _synthetic_image()
        expected = {"dense_regularized": ("densenet121", "dropout_linear"),
                    "dense_linear": ("densenet121", "linear"),
                    "dense_module_prefix": ("densenet121", "dropout_linear"),
                    "dense_wrapped": ("densenet121", "dropout_linear"),
                    "dense_wrapped_state_dict": ("densenet121", "dropout_linear"),
                    "resnet_regularized": ("resnet50", "dropout_linear"),
                    "resnet_linear": ("resnet50", "linear")}
        for name, path in paths.items():
            model = load_model_a(path)
            assert (model.arch, model.head_kind) == expected[name], name
            p = model.predict_proba(img)
            assert 0.0 <= p <= 1.0, name
            if name in {"dense_regularized", "resnet_regularized"}:
                cam = model.gradcam(img)
                assert cam.shape == (224, 224) and np.isfinite(cam).all(), name
                overlay, heat = render_overlay(np.asarray(img), cam)
                assert overlay.shape == (img.height, img.width, 3)
                # Same probability before and after Grad-CAM: CAM must not change the model.
                assert abs(model.predict_proba(img) - p) < 1e-6
        # Thesis deletion/insertion metric runs and returns 11-point curves.
        model = load_model_a(paths["dense_regularized"])
        res = model.deletion_insertion(img, model.gradcam(img), steps=10)
        assert len(res["deletion"]) == 11 and 0.0 <= res["insertion_auc"] <= 1.0


def test_model_a_safe_forward_matches_torchvision():
    """The no-inplace DenseNet forward must equal torchvision's original forward."""
    _require("torch")
    _require("torchvision")
    import torch
    import torchvision.models as tvm

    from detector.model_a import load_model_a

    with tempfile.TemporaryDirectory() as d:
        path = _save_random_checkpoints(Path(d))["dense_regularized"]
        model = load_model_a(path)
        ref = tvm.densenet121(weights=None)
        ref.classifier = torch.nn.Sequential(torch.nn.Dropout(0.5), torch.nn.Linear(1024, 1))
        ref.load_state_dict(torch.load(path, weights_only=True))
        ref.eval()
        x = torch.randn(2, 3, 224, 224)
        with torch.no_grad():
            assert torch.allclose(model.model(x), ref(x), atol=1e-5)


def test_model_config_json_override():
    _require("torch")
    _require("torchvision")
    import torch
    import torch.nn as nn
    import torchvision.models as tvm

    from detector.model_a import load_model_a

    with tempfile.TemporaryDirectory() as d:
        m = tvm.efficientnet_b0(weights=None)       # an architecture the key sniffer does not know
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, 1)
        path = Path(d) / "future_model.pth"
        torch.save(m.state_dict(), path)
        (Path(d) / "model_config.json").write_text(json.dumps(
            {"arch": "efficientnet_b0", "img_size": 160, "threshold": 0.4, "name": "Model A: retrained"}))
        model = load_model_a(path)
        assert model.arch == "efficientnet_b0" and model.threshold == 0.4 and model.cfg.img_size == 160
        assert model.to_tensor(_synthetic_image()).shape == (1, 3, 160, 160)
        assert 0 <= model.predict_proba(_synthetic_image()) <= 1
        assert model.gradcam(_synthetic_image()).shape == (160, 160)


def _tiny_model_b():
    """UnivFD with the real 4 KB linear probe and a tiny random encoder (no 1.2 GB download)."""
    import torch.nn as nn

    from detector.config import model_b_settings
    from detector.model_b import load_model_b

    encoder = nn.Sequential(nn.Conv2d(3, 8, 16, stride=16), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(8, 768))
    return load_model_b(model_b_settings(), encoder=encoder.eval())


def test_model_b_head_and_preprocessing():
    _require("torch")
    _require("torchvision")
    import torch

    from detector.model_b import build_transform

    state = torch.load(APP_DIR / "weights" / "univfd_fc_weights.pth", map_location="cpu", weights_only=True)
    assert tuple(state["weight"].shape) == (1, 768) and tuple(state["bias"].shape) == (1,)
    assert build_transform("resize256")(_synthetic_image(1000, 600)).shape == (3, 224, 224)
    assert build_transform("crop")(_synthetic_image(256, 256)).shape == (3, 224, 224)
    model_b = _tiny_model_b()
    assert 0.0 <= model_b.predict_proba(_synthetic_image()) <= 1.0


def test_pipeline_end_to_end():
    _require("torch")
    _require("torchvision")
    _require("pytorch_grad_cam")
    from detector import model_a as ma
    from detector.model_b import MODEL_B
    from detector.pipeline import analyse

    with tempfile.TemporaryDirectory() as d:
        path = _save_random_checkpoints(Path(d))["dense_regularized"]
        with _env(MODEL_A_PATH=path):
            ma.reset_model_a_cache()
            MODEL_B.reset()
            MODEL_B.model = _tiny_model_b()
            try:
                images = [_synthetic_image()]
                if EXAMPLE_FACE.is_file():
                    images.append(Image.open(EXAMPLE_FACE))
                for img in images:
                    result = analyse(img, crop_face=True, use_model_b=True, with_faithfulness=True)
                    assert len(result.results) == 2 and all(r.available for r in result.results)
                    assert result.verdict.label in {FAKE, REAL, UNCERTAIN}
                    assert result.overlay is not None and result.heatmap is not None
                    assert result.overlay.shape[:2] == (result.crop.image.height, result.crop.image.width)
                    assert "p_fake" in result.details
                    assert result.occ_overlay is not None and result.occ_note
                    assert result.occ_overlay.shape[:2] == result.overlay.shape[:2]
                    assert "Spearman" in result.xai_summary or "not computed" in result.xai_summary
                    assert set(result.faithfulness["methods"]) <= {"Grad-CAM", "Occlusion"}
                    assert "random" in result.faithfulness
                explained_b = analyse(_synthetic_image(), crop_face=False, use_model_b=True, occlusion_model_b=True)
                assert explained_b.occ_b_overlay is not None and "Model B" in explained_b.occ_b_note
                no_occ = analyse(_synthetic_image(), crop_face=False, use_model_b=False, with_occlusion=False)
                assert no_occ.occ_overlay is None and no_occ.agreement is None
                only_a = analyse(_synthetic_image(), crop_face=False, use_model_b=False)
                assert only_a.results[1].p_fake is None and only_a.verdict.p_fake is not None
            finally:
                ma.reset_model_a_cache()
                MODEL_B.reset()


def test_missing_weights_is_reported_not_raised():
    _require("torch")
    from detector import model_a as ma
    from detector.pipeline import analyse

    with _env(MODEL_A_PATH="/nonexistent/model.pth", ENABLE_MODEL_B="0"):
        ma.reset_model_a_cache()
        try:
            result = analyse(_synthetic_image())
            assert result.verdict.label == "N/A" and "not found" in result.results[0].error
        finally:
            ma.reset_model_a_cache()


# =========================================================================== #
# Second XAI method: occlusion sensitivity and the comparison checks
# =========================================================================== #
def test_window_positions_and_rank_agreement_pure():
    from detector.xai import agreement_label, map_agreement, random_map, window_positions

    assert window_positions(224, 56, 28) == [0, 28, 56, 84, 112, 140, 168]
    assert window_positions(100, 30, 30) == [0, 30, 60, 70]       # last window flush with the edge
    assert window_positions(20, 56, 28) == [0]
    yy, xx = np.mgrid[0:224, 0:224].astype(np.float32)
    a = (xx + 0.5 * yy) / (224 * 1.5)
    assert abs(map_agreement(a, a) - 1.0) < 1e-9
    assert abs(map_agreement(a, 1.0 - a) + 1.0) < 1e-9
    assert map_agreement(a, np.zeros_like(a)) is None              # flat map -> not computed
    r = random_map((224, 224), seed=0)
    assert r.shape == (224, 224) and abs(r.min()) < 1e-6 and abs(r.max() - 1) < 1e-6
    assert np.array_equal(r, random_map((224, 224), seed=0))       # reproducible
    assert agreement_label(0.7) == "strong agreement" and agreement_label(None).startswith("not computed")
    try:  # cross-check the rank correlation against scipy when it is installed
        from scipy.stats import spearmanr

        b = random_map((224, 224), seed=3)
        import cv2
        sa = cv2.resize(a, (14, 14), interpolation=cv2.INTER_AREA).ravel()
        sb = cv2.resize(b, (14, 14), interpolation=cv2.INTER_AREA).ravel()
        assert abs(map_agreement(a, b) - spearmanr(sa, sb).statistic) < 1e-9
    except ImportError:
        pass


class _TopLeftTextureModel:  # built lazily so the module imports without torch
    @staticmethod
    def build():
        import torch
        import torch.nn as nn

        class M(nn.Module):
            """logit = high-frequency energy in the top-left quadrant only (a known answer)."""

            def forward(self, x):
                q = x[:, :, : x.shape[2] // 2, : x.shape[3] // 2]
                lap = 4 * q[:, :, 1:-1, 1:-1] - q[:, :, :-2, 1:-1] - q[:, :, 2:, 1:-1] - q[:, :, 1:-1, :-2] - q[:, :, 1:-1, 2:]
                return lap.abs().mean(dim=(1, 2, 3)).unsqueeze(1) - 1.0

        torch.manual_seed(0)
        return M().eval(), torch.rand(1, 3, 224, 224)


def test_occlusion_finds_the_known_region_and_beats_random():
    _require("torch")
    _require("torchvision")
    from detector.xai import compare_faithfulness, occlusion_sensitivity

    model, x = _TopLeftTextureModel.build()
    occ = occlusion_sensitivity(model, x)
    m = occ["map"]
    assert m.shape == (224, 224) and occ["passes"] == 50 and 0.0 <= m.min() and abs(m.max() - 1.0) < 1e-6
    top_left, bottom_right = m[:112, :112].mean(), m[140:, 140:].mean()
    assert top_left > 0.3 and bottom_right < 1e-6, (top_left, bottom_right)
    assert occ["max_logit_drop"] > 0
    faith = compare_faithfulness(model, x, {"Occlusion": m, "Flat": np.zeros((224, 224), np.float32)}, steps=10)
    assert "Flat" not in faith["methods"]                          # flat maps are skipped
    assert faith["methods"]["Occlusion"]["beats_random"] and faith["most_faithful"] == "Occlusion"
    # The opposite of the right map must not beat random maps.
    faith_bad = compare_faithfulness(model, x, {"Inverted": 1.0 - m}, steps=10)
    assert not faith_bad["methods"]["Inverted"]["beats_random"] and faith_bad["most_faithful"] is None


def test_occlusion_on_model_a_and_model_b():
    _require("torch")
    _require("torchvision")
    _require("pytorch_grad_cam")
    from detector.model_a import load_model_a

    with tempfile.TemporaryDirectory() as d:
        model = load_model_a(_save_random_checkpoints(Path(d))["dense_regularized"])
        img = _synthetic_image()
        p = model.predict_proba(img)
        occ = model.occlusion(img)
        assert occ["map"].shape == (224, 224) and np.isfinite(occ["signed"]).all()
        assert abs(occ["base_p_fake"] - p) < 1e-5                   # same input, same score
        assert abs(model.predict_proba(img) - p) < 1e-6             # occlusion does not change the model
    model_b = _tiny_model_b()
    big = _synthetic_image(1000, 600)
    assert model_b.input_box(big) == (238, 38, 763, 563)           # side 224/256 x 600 = 525, centred
    occ_b, region = model_b.occlusion(big)
    assert occ_b["map"].shape == (224, 224) and region.size == (525, 525)


def test_model_a_downloads_from_hub_when_missing(monkeypatch):
    _require("torch")
    _require("torchvision")
    _require("huggingface_hub")
    import huggingface_hub
    from detector import model_a as model_a_module

    with tempfile.TemporaryDirectory() as d:
        repo_dir = Path(d) / "hub_snapshot"
        repo_dir.mkdir()
        src = _save_random_checkpoints(Path(d))["dense_regularized"]
        (repo_dir / "joint_densenet121.pth").write_bytes(Path(src).read_bytes())
        (repo_dir / "joint_densenet121.json").write_text('{"name": "Model A: from the hub", "head": "dropout_linear"}')
        calls = []

        def fake_download(repo_id, filename, revision=None, **kw):
            calls.append((repo_id, filename, revision))
            path = repo_dir / filename
            if not path.exists():
                raise FileNotFoundError(filename)
            return str(path)

        monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
        monkeypatch.setenv("MODEL_A_PATH", str(Path(d) / "missing.pth"))
        monkeypatch.setenv("MODEL_A_REPO", "someone/fake-face-densenet121")
        model = model_a_module.load_model_a()
        assert model.cfg.name == "Model A: from the hub"            # the .json was fetched and used
        assert calls[0] == ("someone/fake-face-densenet121", "joint_densenet121.pth", None)
        assert ("someone/fake-face-densenet121", "joint_densenet121.json", None) in calls
        monkeypatch.delenv("MODEL_A_REPO")
        try:
            model_a_module.load_model_a()
            raise AssertionError("expected FileNotFoundError without MODEL_A_REPO")
        except FileNotFoundError as exc:
            assert "MODEL_A_REPO" in str(exc)


# =========================================================================== #
# Gradio app
# =========================================================================== #
def test_gradio_app_handler_and_server():
    _require("torch")
    _require("gradio")
    from detector import model_a as ma
    from detector.model_b import MODEL_B

    with tempfile.TemporaryDirectory() as d:
        path = _save_random_checkpoints(Path(d))["dense_regularized"]
        with _env(MODEL_A_PATH=path):
            ma.reset_model_a_cache()
            MODEL_B.reset()
            MODEL_B.model = _tiny_model_b()
            try:
                import app

                outputs = app.run(_synthetic_image(), "", True, True, True, True)
                assert len(outputs) == 11 and "fid-card" in outputs[0]
                ar_outputs = app.run(_synthetic_image(), "", True, True, False, False, "ar")
                assert "النموذج A" in ar_outputs[0] and "المنطقة المحلَّلة" in ar_outputs[7]
                card_en, notes_en = app.render_results(ar_outputs[-1], "en")   # re-render without re-running
                assert "Model A" in card_en and "Analysed region" in notes_en
                assert outputs[3] is not None and outputs[4] is not None  # occlusion A and B
                assert ("Spearman" in outputs[7] or "not computed" in outputs[7]) and "Random maps" in outputs[7]
                demo = app.build_demo()
                if importlib.util.find_spec("gradio_client") is None:
                    return
                from gradio_client import Client, handle_file

                demo.queue(default_concurrency_limit=1)
                demo.launch(prevent_thread_lock=True, server_name="127.0.0.1", server_port=7861, quiet=True)
                try:
                    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
                        _synthetic_image().save(f.name)
                    client = Client("http://127.0.0.1:7861/", verbose=False)
                    res = client.predict(handle_file(f.name), "", True, True, False, False, "en", api_name="/analyse")
                    assert "fid-card" in res[0]
                finally:
                    demo.close()
            finally:
                ma.reset_model_a_cache()
                MODEL_B.reset()


# --------------------------------------------------------------------------- #
if __name__ == "__main__":  # minimal runner when pytest is not installed
    passed = skipped = failed = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                passed += 1
                print(f"PASS  {name}")
            except unittest.SkipTest as exc:
                skipped += 1
                print(f"SKIP  {name}: {exc}")
            except Exception as exc:  # noqa: BLE001
                failed += 1
                print(f"FAIL  {name}: {exc.__class__.__name__}: {exc}")
    print(f"\n{passed} passed, {skipped} skipped, {failed} failed")
    sys.exit(1 if failed else 0)
