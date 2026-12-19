"""Gradio entry point: real vs AI-generated image detection with Grad-CAM and occlusion.

Run locally:   python app.py            -> http://127.0.0.1:7860
Hugging Face:  the Space runs this file (app_file: app.py in README.md).

Practical deliverable of the master's thesis "Fake Image Detection Using Deep
Learning and Explainable AI Techniques" (Syrian Virtual University).
"""

from __future__ import annotations

import os

# Privacy: no usage statistics to Gradio's servers. Must be set before gradio is imported.
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import argparse  # noqa: E402
import logging  # noqa: E402

import gradio as gr  # noqa: E402

from detector import i18n  # noqa: E402
from detector.config import EXAMPLES_DIR, model_b_settings, running_on_hf_space  # noqa: E402
from detector.imaging import load_image_from_url  # noqa: E402
from detector.model_a import get_model_a  # noqa: E402
from detector.model_b import MODEL_B  # noqa: E402
from detector.pipeline import Analysis, analyse, notes_markdown  # noqa: E402
from detector.ui_style import APP_CSS, build_theme  # noqa: E402
from detector.verdict import render_card, render_message  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("app")

# Uploaded and generated files live in Gradio's cache only as long as needed: every 10 minutes,
# files older than 10 minutes are deleted, so nothing stays on the server for more than ~20 minutes.
CACHE_CLEANUP = (600, 600)

SET_DIRECTION_JS = """
(lang) => {
  const dir = lang === "ar" ? "rtl" : "ltr";
  document.documentElement.setAttribute("dir", dir);
  document.documentElement.setAttribute("lang", lang === "ar" ? "ar" : "en");
  document.querySelectorAll(".gradio-container").forEach((el) => el.setAttribute("dir", dir));
}
"""
TOGGLE_THEME_JS = "() => { document.body.classList.toggle('dark'); }"

# Hugging Face ZeroGPU (the free option for Gradio Spaces) refuses to start unless the app has a
# function decorated with @spaces.GPU. Outside ZeroGPU the decorator does nothing, and without
# the `spaces` package (e.g. on your laptop) a plain pass-through is used instead.
try:
    import spaces  # type: ignore

    _gpu = spaces.GPU(duration=90)
except ImportError:  # pragma: no cover - depends on the environment
    def _gpu(fn):
        return fn


@_gpu
def analyse_on_worker(image, crop_face: bool, use_model_b: bool, explain_b: bool, faithfulness: bool) -> Analysis:
    """The model work. On ZeroGPU this runs in a short-lived worker that holds a GPU slot; the
    models stay on the CPU (they are small enough), so results are identical everywhere."""
    return analyse(image, crop_face=crop_face, use_model_b=use_model_b, with_cam=True, with_occlusion=True,
                   occlusion_model_b=use_model_b and explain_b, with_faithfulness=faithfulness)


def T(key: str, lang: str) -> str:
    return i18n.pick(i18n.UI[key], lang)


def status_markdown(lang: str = "en") -> str:
    model_a, error_a = get_model_a()
    a = f"{T('ready', lang)} ({model_a.arch})" if model_a else f"{T('not_loaded', lang)}: {error_a}"
    b = T("ready", lang) if MODEL_B.model is not None else MODEL_B.status()
    return f"{T('status_a', lang)}: {a}  \n{T('status_b', lang)}: {b}"


def render_results(result: Analysis | None, lang: str) -> tuple[str, str]:
    """(verdict card HTML, explanation notes markdown) for the last result, in ``lang``."""
    if result is None:
        return render_message(T("waiting_title", lang), T("waiting_body", lang)), ""
    if not any(r.available for r in result.results):
        card = render_message(T("no_model_title", lang), " | ".join(r.error or "" for r in result.results))
    else:
        card = render_card(result.verdict, result.results, lang)
    return card, notes_markdown(result, lang)


def run(image, url: str, crop_face: bool, use_model_b: bool, explain_b: bool, faithfulness: bool,
        lang: str = "en"):
    """Gradio handler: returns the 11 outputs wired below (the last one is the session state)."""
    lang = i18n.norm(lang)
    if image is None and url and url.strip():
        try:
            image = load_image_from_url(url)
        except Exception as exc:  # noqa: BLE001 - shown to the user
            raise gr.Error(T("err_url", lang).format(e=exc)) from exc
    if image is None:
        raise gr.Error(T("err_no_image", lang))

    if use_model_b and MODEL_B.model is None and MODEL_B.error is None and model_b_settings().enabled:
        gr.Info(T("loading_b", lang))

    result = analyse_on_worker(image, crop_face, use_model_b, explain_b, faithfulness)
    card, notes = render_results(result, lang)
    return (card, result.crop.preview, result.overlay, result.occ_overlay, result.occ_b_overlay,
            result.heatmap, result.occ_heatmap, notes, result.details, status_markdown(lang), result)


def example_files() -> list[list[str]]:
    exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    return [[str(p)] for p in sorted(EXAMPLES_DIR.glob("*")) if p.suffix.lower() in exts]


def build_demo() -> gr.Blocks:
    en = "en"
    with gr.Blocks(title="Fake Image Detector (XAI)", delete_cache=CACHE_CLEANUP) as demo:
        last = gr.State(None)

        with gr.Row(elem_id="fid-head", equal_height=False):
            with gr.Column(scale=4):
                title = gr.Markdown(f"# {T('title', en)}", elem_id="fid-title")
                lede = gr.Markdown(T("lede", en), elem_id="fid-lede")
            with gr.Column(scale=1, min_width=250, elem_id="fid-controls"):
                lang = gr.Radio(choices=[("English", "en"), ("العربية", "ar")], value="en", show_label=False,
                                container=False, elem_id="fid-lang")
                theme_btn = gr.Button(T("theme", en), size="sm", variant="secondary", elem_id="fid-theme")
        status = gr.Markdown(status_markdown(en), elem_id="fid-status")

        with gr.Row(equal_height=False):
            with gr.Column(scale=5):
                image_in = gr.Image(type="pil", label=T("image", en), sources=["upload", "clipboard", "webcam"],
                                    height=340)
                url_in = gr.Textbox(label=T("url", en), placeholder=T("url_ph", en), max_lines=1, elem_id="fid-url")
                crop_face = gr.Checkbox(value=True, label=T("crop", en), info=T("crop_info", en))
                use_b = gr.Checkbox(value=model_b_settings().enabled, interactive=model_b_settings().enabled,
                                    label=T("use_b", en), info=T("use_b_info", en))
                explain_b = gr.Checkbox(value=False, label=T("explain_b", en), info=T("explain_b_info", en))
                faithful = gr.Checkbox(value=False, label=T("faith", en), info=T("faith_info", en))
                button = gr.Button(T("analyse", en), variant="primary", size="lg")
                privacy = gr.Markdown(T("privacy", en), elem_id="fid-privacy")
                examples = example_files()
                if examples:
                    gr.Examples(examples=examples, inputs=[image_in], label="Example / مثال")
            with gr.Column(scale=7):
                card = gr.HTML(render_results(None, en)[0])
                explain_h = gr.Markdown(f"### {T('explain_heading', en)}", elem_id="fid-explain-h")
                with gr.Row():
                    region = gr.Image(label=T("region", en), interactive=False, height=230)
                    overlay = gr.Image(label=T("gradcam", en), interactive=False, height=230)
                    occ_overlay = gr.Image(label=T("occ", en), interactive=False, height=230)
                notes = gr.Markdown(elem_classes="fid-xai")
                with gr.Accordion(T("acc_more", en), open=False) as acc_more:
                    with gr.Row():
                        occ_b_overlay = gr.Image(label=T("occ_b", en), interactive=False, height=230)
                        heatmap = gr.Image(label=T("raw_gc", en), interactive=False, height=230)
                        occ_heatmap = gr.Image(label=T("raw_occ", en), interactive=False, height=230)
                with gr.Accordion(T("acc_read", en), open=False) as acc_read:
                    how = gr.Markdown(i18n.HOW_TO_READ[en])
                with gr.Accordion(T("acc_tech", en), open=False) as acc_tech:
                    details = gr.JSON(label=T("raw_numbers", en), elem_id="fid-details")

        footer = gr.Markdown(T("footer", en), elem_id="fid-footer")

        outputs = [card, region, overlay, occ_overlay, occ_b_overlay, heatmap, occ_heatmap, notes, details, status,
                   last]
        inputs = [image_in, url_in, crop_face, use_b, explain_b, faithful, lang]
        button.click(run, inputs=inputs, outputs=outputs, api_name="analyse")
        url_in.submit(run, inputs=inputs, outputs=outputs, api_name=False)

        def switch_language(lang_value: str, result: Analysis | None):
            L = i18n.norm(lang_value)
            card_html, notes_md = render_results(result, L)
            return (
                gr.update(value=f"# {T('title', L)}"), gr.update(value=T("lede", L)),
                gr.update(label=T("image", L)), gr.update(label=T("url", L), placeholder=T("url_ph", L)),
                gr.update(label=T("crop", L), info=T("crop_info", L)),
                gr.update(label=T("use_b", L), info=T("use_b_info", L)),
                gr.update(label=T("explain_b", L), info=T("explain_b_info", L)),
                gr.update(label=T("faith", L), info=T("faith_info", L)),
                gr.update(value=T("analyse", L)), gr.update(value=T("privacy", L)),
                gr.update(value=f"### {T('explain_heading', L)}"),
                gr.update(label=T("region", L)), gr.update(label=T("gradcam", L)), gr.update(label=T("occ", L)),
                gr.update(label=T("acc_more", L)), gr.update(label=T("occ_b", L)), gr.update(label=T("raw_gc", L)),
                gr.update(label=T("raw_occ", L)), gr.update(label=T("acc_read", L)),
                gr.update(value=i18n.HOW_TO_READ[L]), gr.update(label=T("acc_tech", L)),
                gr.update(label=T("raw_numbers", L)), gr.update(value=T("theme", L)),
                gr.update(value=status_markdown(L)), gr.update(value=T("footer", L)),
                gr.update(value=card_html), gr.update(value=notes_md),
            )

        lang.change(switch_language, inputs=[lang, last], api_name=False, outputs=[
            title, lede, image_in, url_in, crop_face, use_b, explain_b, faithful, button, privacy, explain_h,
            region, overlay, occ_overlay, acc_more, occ_b_overlay, heatmap, occ_heatmap, acc_read, how, acc_tech,
            details, theme_btn, status, footer, card, notes])
        lang.change(None, inputs=[lang], js=SET_DIRECTION_JS, api_name=False)
        theme_btn.click(None, js=TOGGLE_THEME_JS, api_name=False)
    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="Fake Image Detection with Deep Learning and Explainable AI")
    parser.add_argument("--host", default=None, help="default 127.0.0.1 (or GRADIO_SERVER_NAME)")
    parser.add_argument("--port", type=int, default=None, help="default 7860 (or GRADIO_SERVER_PORT)")
    parser.add_argument("--share", action="store_true", help="create a temporary public gradio.live link")
    parser.add_argument("--open", action="store_true", help="open the page in the default browser when ready")
    args = parser.parse_args()

    get_model_a()  # load eagerly so problems show up in the console at start-up
    if running_on_hf_space() and model_b_settings().enabled:
        # Load before serving: on ZeroGPU each analysis runs in a forked worker, and a model that
        # the worker loads itself would be thrown away after every request.
        MODEL_B.get()
    elif model_b_settings().preload:
        MODEL_B.preload_in_background()

    demo = build_demo()
    # Model inference is CPU-bound and Grad-CAM hooks are not re-entrant: one job at a time.
    demo.queue(default_concurrency_limit=1, max_size=16)
    demo.launch(server_name=args.host, server_port=args.port, share=args.share, inbrowser=args.open,
                theme=build_theme(), css=APP_CSS, allowed_paths=[str(EXAMPLES_DIR)])


if __name__ == "__main__":
    main()
