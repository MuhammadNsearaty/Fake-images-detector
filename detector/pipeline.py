"""End-to-end analysis (prediction + Grad-CAM + occlusion), independent of the UI."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

import numpy as np
from PIL import Image

from . import face
from .gradcam import is_flat, render_overlay
from .imaging import prepare_image
from .model_a import ModelA, get_model_a
from .model_b import MODEL_B, NAME as MODEL_B_NAME, ModelB
from .verdict import ModelResult, Verdict, combine
from . import i18n
from .xai import agreement_label, map_agreement, summary_markdown

log = logging.getLogger(__name__)

MODEL_A_FALLBACK_NAME = "Model A: thesis DenseNet121"


@dataclass
class Analysis:
    verdict: Verdict
    results: list[ModelResult]
    crop: face.FaceCrop
    overlay: np.ndarray | None = None      # Grad-CAM over the analysed region (RGB uint8)
    heatmap: np.ndarray | None = None      # raw Grad-CAM heatmap (RGB uint8)
    cam_note: str = ""
    occ_overlay: np.ndarray | None = None  # occlusion map of Model A over the analysed region
    occ_heatmap: np.ndarray | None = None
    occ_note: str = ""
    occ_b_overlay: np.ndarray | None = None  # occlusion map of Model B over its centre crop
    occ_b_note: str = ""
    agreement: float | None = None         # Spearman rho, Grad-CAM vs occlusion (Model A)
    faithfulness: dict | None = None       # deletion/insertion for each map + random maps
    xai_summary: str = ""
    details: dict = field(default_factory=dict)
    # Data behind the notes, so the UI can re-render them in another language:
    cam_state: str | None = None           # i18n.CAM_NOTE key
    cam_error: str = ""
    occ_a: dict | None = None              # occlusion summary for Model A (no arrays)
    occ_a_error: str = ""
    occ_b: dict | None = None
    occ_b_error: str = ""


def _occ_summary(occ: dict) -> dict:
    out = {k: v for k, v in occ.items() if k not in {"map", "signed"}}
    out["flat"] = bool(is_flat(occ["map"]))
    return out


def notes_markdown(analysis: "Analysis", lang: str = "en") -> str:
    """Analysed region + explanation notes + agreement/faithfulness summary, in ``lang``."""
    parts = [f"**{'المنطقة المحلَّلة' if i18n.norm(lang) == 'ar' else 'Analysed region'}:** "
             f"{i18n.crop_description(analysis.crop, lang)}",
             i18n.cam_note(analysis.cam_state, lang, analysis.cam_error),
             i18n.occlusion_note(analysis.occ_a, "a", lang, analysis.occ_a_error),
             i18n.occlusion_note(analysis.occ_b, "b", lang, analysis.occ_b_error)]
    text = "  \n".join(p for p in parts if p)
    if analysis.xai_summary:
        text += "\n\n" + i18n.summary_markdown(analysis.agreement, analysis.faithfulness, lang)
    return text


def _timed(analysis: Analysis, key: str, t0: float) -> None:
    analysis.details.setdefault("seconds", {})[key] = round(time.perf_counter() - t0, 3)


def run_model_a(model: ModelA, crop: face.FaceCrop, with_cam: bool, with_occlusion: bool,
                with_faithfulness: bool, analysis: Analysis) -> ModelResult:
    t0 = time.perf_counter()
    p = model.predict_proba(crop.image)
    note_key = ("crop_off" if crop.disabled else "detector_unavailable" if crop.unavailable
                else "no_face" if not crop.found else None)
    note = i18n.pick(i18n.MODEL_NOTE[note_key], "en") if note_key else ""
    result = ModelResult(name=model.cfg.name, p_fake=p, threshold=model.threshold, note=note,
                         kind="a", note_key=note_key)
    _timed(analysis, "model_a", t0)
    rgb = np.asarray(crop.image)

    cam = None
    if with_cam and model.target_layer is not None:
        t0 = time.perf_counter()
        try:
            cam = model.gradcam(crop.image)
            analysis.overlay, analysis.heatmap = render_overlay(rgb, cam)
            analysis.cam_state = "flat" if is_flat(cam) else "lean_real" if p < 0.5 else "fake"
        except Exception as exc:  # noqa: BLE001 - the verdict is still useful without the map
            log.exception("Grad-CAM failed")
            analysis.cam_state, analysis.cam_error = "failed", str(exc)
            cam = None
        _timed(analysis, "gradcam", t0)
    elif with_cam:
        analysis.cam_state = "unsupported"
    analysis.cam_note = i18n.cam_note(analysis.cam_state, "en", analysis.cam_error)

    occ_map = None
    if with_occlusion:
        t0 = time.perf_counter()
        try:
            occ = model.occlusion(crop.image)
            occ_map = occ["map"]
            analysis.occ_overlay, analysis.occ_heatmap = render_overlay(rgb, occ_map)
            analysis.occ_a = _occ_summary(occ)
            analysis.details["occlusion_model_a"] = {
                k: (round(v, 4) if isinstance(v, float) else v) for k, v in analysis.occ_a.items()}
        except Exception as exc:  # noqa: BLE001
            log.exception("Occlusion (Model A) failed")
            analysis.occ_a_error = str(exc)
        analysis.occ_note = i18n.occlusion_note(analysis.occ_a, "a", "en", analysis.occ_a_error)
        _timed(analysis, "occlusion_model_a", t0)

    if cam is not None and occ_map is not None:
        analysis.agreement = map_agreement(cam, occ_map)

    if with_faithfulness and (cam is not None or occ_map is not None):
        t0 = time.perf_counter()
        try:
            analysis.faithfulness = model.compare_faithfulness(crop.image, {"Grad-CAM": cam, "Occlusion": occ_map})
        except Exception as exc:  # noqa: BLE001
            log.exception("Faithfulness check failed")
            analysis.details["faithfulness_error"] = str(exc)
        _timed(analysis, "faithfulness", t0)
    return result


def run_model_b(model: ModelB, image: Image.Image, with_occlusion: bool, analysis: Analysis) -> ModelResult:
    t0 = time.perf_counter()
    p = model.predict_proba(image)
    _timed(analysis, "model_b", t0)
    if with_occlusion:
        t0 = time.perf_counter()
        try:
            occ, region = model.occlusion(image)
            analysis.occ_b_overlay, _ = render_overlay(np.asarray(region), occ["map"])
            analysis.occ_b = _occ_summary(occ)
            analysis.details["occlusion_model_b"] = {
                k: (round(v, 4) if isinstance(v, float) else v) for k, v in analysis.occ_b.items()}
        except Exception as exc:  # noqa: BLE001
            log.exception("Occlusion (Model B) failed")
            analysis.occ_b_error = str(exc)
        analysis.occ_b_note = i18n.occlusion_note(analysis.occ_b, "b", "en", analysis.occ_b_error)
        _timed(analysis, "occlusion_model_b", t0)
    return ModelResult(name=MODEL_B_NAME, p_fake=p, threshold=model.threshold,
                       note=i18n.pick(i18n.MODEL_NOTE["general"], "en"), kind="b", note_key="general")


def analyse(image: Image.Image, crop_face: bool = True, use_model_b: bool = True,
            with_cam: bool = True, with_faithfulness: bool = False, with_occlusion: bool = True,
            occlusion_model_b: bool = False) -> Analysis:
    """Run Model A on the (face-cropped) image and Model B on the whole image, then explain."""
    image = prepare_image(image)
    crop = face.crop_largest_face(image) if crop_face else face.whole_image(image)
    analysis = Analysis(verdict=Verdict("N/A", None, ""), results=[], crop=crop)
    analysis.details["input_size"] = list(image.size)
    analysis.details["analysed_region"] = crop.description

    model_a, error_a = get_model_a()
    if model_a is not None:
        analysis.results.append(run_model_a(model_a, crop, with_cam, with_occlusion, with_faithfulness, analysis))
        analysis.details["model_a"] = model_a.describe()
    else:
        analysis.results.append(ModelResult(name=MODEL_A_FALLBACK_NAME, p_fake=None, error=error_a, kind="a"))
        analysis.cam_state = "no_model"
        analysis.cam_note = i18n.cam_note("no_model", "en")

    if use_model_b:
        model_b, error_b = MODEL_B.get()
        if model_b is not None:
            analysis.results.append(run_model_b(model_b, image, occlusion_model_b, analysis))
            analysis.details["model_b"] = model_b.describe()
        else:
            analysis.results.append(ModelResult(name=MODEL_B_NAME, p_fake=None, error=error_b, kind="b"))
    else:
        analysis.results.append(ModelResult(name=MODEL_B_NAME, p_fake=None, error="switched off by the user",
                                            kind="b"))

    analysis.verdict = combine(analysis.results)
    analysis.details["p_fake"] = {r.name: (None if r.p_fake is None else round(r.p_fake, 4)) for r in analysis.results}
    analysis.details["verdict"] = {"label": analysis.verdict.label, "reason": analysis.verdict.reason,
                                   "combined_p_fake": None if analysis.verdict.p_fake is None
                                   else round(analysis.verdict.p_fake, 4)}

    if model_a is not None and (with_cam or with_occlusion):
        analysis.xai_summary = summary_markdown(analysis.agreement, analysis.faithfulness)
    analysis.details["xai_agreement"] = {
        "spearman_rho_gradcam_vs_occlusion": None if analysis.agreement is None else round(analysis.agreement, 4),
        "label": agreement_label(analysis.agreement)}
    if analysis.faithfulness:
        analysis.details["faithfulness"] = {
            "methods": {name: {k: (round(v, 4) if isinstance(v, float) else
                                   [round(x, 4) for x in v] if isinstance(v, list) else v)
                               for k, v in row.items()}
                        for name, row in analysis.faithfulness["methods"].items()},
            "random_maps": {k: (round(v, 4) if isinstance(v, float) else v)
                            for k, v in analysis.faithfulness["random"].items()},
            "most_faithful": analysis.faithfulness["most_faithful"],
            "note": "score = insertion AUC - deletion AUC; higher = more faithful",
        }
    return analysis
