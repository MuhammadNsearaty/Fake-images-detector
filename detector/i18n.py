"""All user-facing text in English and Arabic.

Results are stored as data (verdict keys, note keys, numbers) and turned into
text here, so switching the language re-renders the last result without
running the models again. ``lang`` is "en" or "ar"; anything else means "en".
"""

from __future__ import annotations

from .config import UNCERTAIN_MARGIN

LANGS = ("en", "ar")


def norm(lang: str | None) -> str:
    return lang if lang in LANGS else "en"


def pick(entry: dict, lang: str) -> str:
    return entry[norm(lang)]


LO = round(50 - 100 * UNCERTAIN_MARGIN)
HI = round(50 + 100 * UNCERTAIN_MARGIN)

# --------------------------------------------------------------------------- #
# Interface text
# --------------------------------------------------------------------------- #
UI = {
    "title": {"en": "Real or AI-generated?", "ar": "صورة حقيقية أم مولَّدة بالذكاء الاصطناعي؟"},
    "lede": {
        "en": "Upload an image. Two detection models score it, and two explanation methods show which regions "
              "drove the score.",
        "ar": "ارفع صورة، فيقيّمها نموذجا كشف، وتبيّن طريقتا تفسير المناطقَ التي أثّرت في النتيجة.",
    },
    "image": {"en": "Image", "ar": "الصورة"},
    "url": {"en": "Or paste an image link", "ar": "أو الصق رابط صورة"},
    "url_ph": {"en": "https://example.com/photo.jpg", "ar": "https://example.com/photo.jpg"},
    "crop": {"en": "Crop to the largest face first", "ar": "اقتصاص أكبر وجه في الصورة أولًا"},
    "crop_info": {"en": "Model A was trained on faces. If no face is found, the whole image is used.",
                  "ar": "دُرِّب النموذج A على صور وجوه. إن لم يُعثر على وجه تُستخدم الصورة كاملة."},
    "use_b": {"en": "Also run Model B, the general detector", "ar": "تشغيل النموذج B أيضًا (الكاشف العام)"},
    "use_b_info": {"en": "Slower on CPU. The first run downloads its CLIP backbone (about 1-2 GB).",
                   "ar": "أبطأ على المعالج. يُنزَّل نموذج CLIP الأساسي في أول تشغيل (نحو 1-2 غيغابايت)."},
    "explain_b": {"en": "Explain Model B with occlusion too", "ar": "تفسير النموذج B بطريقة الحجب أيضًا"},
    "explain_b_info": {"en": "50 passes through CLIP ViT-L/14: about 30 seconds on a free CPU.",
                       "ar": "50 تمريرة عبر CLIP ViT-L/14: نحو 30 ثانية على معالج مجاني."},
    "faith": {"en": "Check both maps against random maps", "ar": "التحقق من وفاء الخريطتين مقابل خرائط عشوائية"},
    "faith_info": {"en": "Deletion / insertion test from the thesis, for Grad-CAM, occlusion and 3 random maps "
                         "(about 6 seconds).",
                   "ar": "اختبار الحذف والإدراج المعتمد في الرسالة، لـ Grad-CAM والحجب وثلاث خرائط عشوائية "
                         "(نحو 6 ثوانٍ)."},
    "analyse": {"en": "Analyse image", "ar": "حلّل الصورة"},
    "privacy": {
        "en": "Privacy: your image is used only for this analysis and is deleted from the server within 20 minutes. "
              "Nothing is kept, logged or shared.",
        "ar": "الخصوصية: تُستخدم صورتك لهذا التحليل فقط، وتُحذف من الخادم خلال 20 دقيقة، "
              "ولا يُحتفَظ بشيء منها ولا يُسجَّل ولا يُشارَك.",
    },
    "explain_heading": {"en": "What the models looked at", "ar": "ما الذي نظرت إليه النماذج"},
    "region": {"en": "Analysed region", "ar": "المنطقة المحلَّلة"},
    "gradcam": {"en": "Grad-CAM (Model A)", "ar": "Grad-CAM (النموذج A)"},
    "occ": {"en": "Occlusion (Model A)", "ar": "الحجب (النموذج A)"},
    "occ_b": {"en": "Occlusion (Model B, centre crop)", "ar": "الحجب (النموذج B، الجزء المركزي)"},
    "raw_gc": {"en": "Grad-CAM heatmap", "ar": "خريطة Grad-CAM الحرارية"},
    "raw_occ": {"en": "Occlusion heatmap", "ar": "خريطة الحجب الحرارية"},
    "acc_more": {"en": "Model B explanation and raw heatmaps", "ar": "تفسير النموذج B والخرائط الحرارية الخام"},
    "acc_read": {"en": "How to read the results", "ar": "كيف تقرأ النتائج"},
    "acc_tech": {"en": "Technical details", "ar": "تفاصيل تقنية"},
    "raw_numbers": {"en": "Raw numbers", "ar": "الأرقام الخام"},
    "theme": {"en": "Light / dark", "ar": "فاتح / داكن"},
    "waiting_title": {"en": "No image yet", "ar": "لا توجد صورة بعد"},
    "waiting_body": {"en": "Upload an image or paste a link, then press “Analyse image”.",
                     "ar": "ارفع صورة أو الصق رابطًا، ثم اضغط «حلّل الصورة»."},
    "no_model_title": {"en": "No model available", "ar": "لا يوجد نموذج متاح"},
    "err_no_image": {"en": "Upload, paste or link an image first.", "ar": "ارفع صورة أو الصقها أو ضع رابطها أولًا."},
    "err_url": {"en": "Could not load the link: {e}", "ar": "تعذّر تحميل الرابط: {e}"},
    "loading_b": {"en": "Loading Model B. The first time, the CLIP ViT-L/14 weights are downloaded (about 1-2 GB).",
                  "ar": "يجري تحميل النموذج B. في المرة الأولى تُنزَّل أوزان CLIP ViT-L/14 (نحو 1-2 غيغابايت)."},
    "status_a": {"en": "Model A", "ar": "النموذج A"},
    "status_b": {"en": "Model B", "ar": "النموذج B"},
    "ready": {"en": "ready", "ar": "جاهز"},
    "not_loaded": {"en": "not loaded", "ar": "غير محمَّل"},
    "footer": {
        "en": "Master's thesis “Fake Image Detection Using Deep Learning and Explainable Artificial Intelligence "
              "Techniques”, by Mohammed Suleiman Al-Nassirat, supervised by Dr. Basel Al-Khatib. "
              "Syrian Virtual University, MSc Web Science.",
        "ar": "رسالة ماجستير بعنوان «كشف الصور المزيفة باستخدام التعلم العميق وتقنيات الذكاء الاصطناعي القابل "
              "للتفسير»، إعداد الطالب محمد سليمان النصيرات، بإشراف الدكتور باسل الخطيب. "
              "الجامعة الافتراضية السورية، ماجستير علوم الويب.",
    },
}

HOW_TO_READ = {
    "en": f"""
**The verdict.** Each model outputs a fake score, P(fake), from 0% to 100%. Above {HI}% the image is
**likely AI-generated**, below {LO}% **likely real**, and in between **uncertain**. The scale shows both models and
their average. If one model says fake and the other real, the result is **uncertain** whatever the average.

**Model A** is the thesis model: a DenseNet121 fine-tuned on **face images** from GAN-Faces (StyleGAN) and
DeepFakeFace (Stable Diffusion 1.5), 142k images, with 99.05% / 98.72% test accuracy on those datasets. It is a
specialist: on generators it never saw (Midjourney, DALL·E 3, Flux, newer Stable Diffusion, face-swap apps) the
thesis measured accuracy close to 50%, and it is only meaningful on face photos.

**Model B** (UnivFD, Ojha et al., CVPR 2023) is a published general detector: a frozen CLIP ViT-L/14 with a linear
layer trained on ProGAN images. It is a second opinion, and its accuracy also drops on newer generators.

**Two explanations.** *Grad-CAM* follows the gradients of the fake score inside Model A and highlights the regions
that pushed it up. *Occlusion* blurs one region at a time and measures how much the fake score actually falls, so it
needs no access to the network's insides and can also explain Model B. Colours are relative within one image. A flat
map means nothing pushes the score towards fake, which is normal for a confident “real” result.

**Can the explanations be trusted?** The page compares the two maps (Spearman ρ: high means they point at the same
regions). The faithfulness check runs the thesis deletion / insertion test on each map **and on random maps**. A map
that does not clearly beat random maps on an image should not be trusted for that image.

**Limits.** A score is evidence, not proof. JPEG re-compression, resizing, screenshots, filters and editing all change
the scores. Judge an image together with its source and context.
""",
    "ar": f"""
**الحكم.** يُخرج كل نموذج درجة تزييف P(fake) بين 0% و100%. فوق {HI}% تكون الصورة **مولَّدة على الأرجح**، ودون
{LO}% **حقيقية على الأرجح**، وبينهما **غير مؤكَّدة**. يعرض المقياس النموذجين ومتوسطهما، وإذا رأى أحدهما الصورة
مزيفة والآخر حقيقية كانت النتيجة **غير مؤكَّدة** أيًّا كان المتوسط.

**النموذج A** هو نموذج الرسالة: شبكة DenseNet121 مضبوطة على **صور وجوه** من مجموعتي GAN-Faces (StyleGAN)
وDeepFakeFace (Stable Diffusion 1.5)، بمجموع 142 ألف صورة، وبدقة اختبار 99.05% و98.72% على هاتين المجموعتين.
وهو نموذج متخصص: قاست الرسالة دقته على مولِّدات لم يرها (Midjourney وDALL·E 3 وFlux والإصدارات الأحدث من
Stable Diffusion وتطبيقات تبديل الوجوه) فكانت قريبة من 50%، ولا معنى لنتيجته إلا على صور الوجوه.

**النموذج B** (UnivFD، Ojha وزملاؤه، CVPR 2023) كاشف عام منشور: نموذج CLIP ViT-L/14 مجمَّد تعلوه طبقة خطية
دُرِّبت على صور ProGAN. وهو رأي ثانٍ، وتنخفض دقته أيضًا على المولِّدات الأحدث.

**تفسيران.** تتتبّع طريقة *Grad-CAM* تدرّجات درجة التزييف داخل النموذج A وتُبرز المناطق التي رفعتها. أما
*الحجب* فيموّه منطقةً بعد أخرى ويقيس مقدار انخفاض درجة التزييف فعلًا، فلا يحتاج إلى الاطلاع على داخل الشبكة،
ولذلك يمكنه تفسير النموذج B أيضًا. الألوان نسبية داخل الصورة الواحدة، والخريطة المسطّحة تعني أن لا شيء يدفع
النتيجة نحو التزييف، وهذا طبيعي عندما تكون النتيجة «حقيقية» بثقة عالية.

**هل يُوثَق بالتفسيرين؟** تقارن الصفحة الخريطتين (معامل سبيرمان ρ: القيمة المرتفعة تعني أنهما تشيران إلى المناطق
نفسها). ويُجري فحص الوفاء اختبار الحذف والإدراج المعتمد في الرسالة على كل خريطة **وعلى خرائط عشوائية**، والخريطة
التي لا تتفوق بوضوح على الخرائط العشوائية في صورة ما لا يُعتمد عليها في تلك الصورة.

**الحدود.** الدرجة دليل لا برهان. فإعادة ضغط JPEG وتغيير الحجم ولقطات الشاشة والمرشِّحات والتعديل كلها تغيّر
الدرجات، فاحكم على الصورة مع مصدرها وسياقها.
""",
}

# --------------------------------------------------------------------------- #
# Verdicts and model rows
# --------------------------------------------------------------------------- #
VERDICT_WORD = {
    "FAKE": {"en": "Likely AI-generated", "ar": "مولَّدة على الأرجح"},
    "REAL": {"en": "Likely real", "ar": "حقيقية على الأرجح"},
    "UNCERTAIN": {"en": "Uncertain", "ar": "غير مؤكَّدة"},
    "N/A": {"en": "No result", "ar": "لا نتيجة"},
}
CHIP = {
    "FAKE": {"en": "fake", "ar": "مزيفة"},
    "REAL": {"en": "real", "ar": "حقيقية"},
    "UNCERTAIN": {"en": "uncertain", "ar": "غير مؤكَّدة"},
    "N/A": {"en": "not run", "ar": "لم يعمل"},
}
REASON = {
    "none": {"en": "No model could be run.", "ar": "تعذّر تشغيل أي نموذج."},
    "only": {"en": "Only {name} was available.", "ar": "لم يتوفر إلا {name}."},
    "disagree": {"en": "The models disagree: one says fake, the other real.",
                 "ar": "النموذجان مختلفان: أحدهما يرى الصورة مزيفة والآخر يراها حقيقية."},
    "agree": {"en": "Both models agree.", "ar": "النموذجان متفقان."},
    "average": {"en": "Based on the average fake score of both models.",
                "ar": "بحسب متوسط درجة التزييف في النموذجين."},
}
SCALE = {
    "real": {"en": "Real", "ar": "حقيقية"},
    "unsure": {"en": "Uncertain", "ar": "غير مؤكَّدة"},
    "fake": {"en": "AI-generated", "ar": "مولَّدة"},
    "score": {"en": "fake score", "ar": "درجة التزييف"},
    "average": {"en": "average", "ar": "المتوسط"},
}
MODEL_NAME = {
    "a": {"en": "Model A: thesis DenseNet121", "ar": "النموذج A: DenseNet121 (نموذج الرسالة)"},
    "b": {"en": "Model B: UnivFD (Ojha et al., CVPR 2023)", "ar": "النموذج B: UnivFD (Ojha وزملاؤه، CVPR 2023)"},
}
MODEL_SHORT = {"a": {"en": "Model A", "ar": "النموذج A"}, "b": {"en": "Model B", "ar": "النموذج B"}}
MODEL_NOTE = {
    "crop_off": {"en": "Face crop off: Model A was trained on face crops, so whole scenes are out of domain.",
                 "ar": "اقتصاص الوجه متوقف: دُرِّب النموذج A على صور وجوه، فالمشاهد الكاملة خارج مجاله."},
    "detector_unavailable": {"en": "Face detector unavailable: the whole image was analysed (outside Model A's "
                                   "training domain).",
                             "ar": "كاشف الوجوه غير متاح: حُلِّلت الصورة كاملة (خارج مجال تدريب النموذج A)."},
    "no_face": {"en": "No face found: the input is outside Model A's training domain.",
                "ar": "لم يُعثر على وجه: الصورة خارج مجال تدريب النموذج A."},
    "general": {"en": "General-purpose detector; analyses the whole image (centre crop).",
                "ar": "كاشف عام يحلّل الصورة كاملة (جزأها المركزي)."},
}


def model_name(result, lang: str) -> str:
    kind = getattr(result, "kind", "")
    if kind == "a" and norm(lang) == "en":
        return result.name  # keeps a custom name from model_config.json
    return pick(MODEL_NAME[kind], lang) if kind in MODEL_NAME else result.name


def model_note(result, lang: str) -> str:
    key = getattr(result, "note_key", None)
    return pick(MODEL_NOTE[key], lang) if key in MODEL_NOTE else result.note


def reason(verdict, lang: str) -> str:
    key = getattr(verdict, "reason_key", None)
    if key not in REASON:
        return verdict.reason
    name = pick(MODEL_SHORT[verdict.only_kind], lang) if getattr(verdict, "only_kind", None) in MODEL_SHORT else ""
    return pick(REASON[key], lang).format(name=name)


# --------------------------------------------------------------------------- #
# Analysed region and explanation notes
# --------------------------------------------------------------------------- #
def crop_description(crop, lang: str) -> str:
    ar = norm(lang) == "ar"
    if crop.disabled:
        return "اقتصاص الوجه متوقف: حُلِّلت الصورة كاملة." if ar else crop.description
    if crop.unavailable:
        return f"كاشف الوجوه غير متاح ({crop.unavailable}): حُلِّلت الصورة كاملة." if ar else crop.description
    if not crop.found:
        return "لم يُكتشف وجه: حُلِّلت الصورة كاملة." if ar else crop.description
    if not ar:
        return crop.description
    x0, y0, x1, y1 = crop.box
    extra = f" (عُثر على {crop.n_faces} وجوه واستُخدم أكبرها)" if crop.n_faces > 1 else ""
    return f"اقتصاص الوجه بحجم {x1 - x0}×{y1 - y0} بكسل عند ({x0}، {y0}){extra}."


CAM_NOTE = {
    "flat": {"en": "**Grad-CAM (Model A):** no region pushes the score towards fake (flat map). This is expected for "
                   "a confident “real” result: there is nothing to highlight.",
             "ar": "**Grad-CAM (النموذج A):** لا توجد منطقة تدفع النتيجة نحو التزييف (خريطة مسطّحة). وهذا متوقَّع "
                   "عندما تكون النتيجة «حقيقية» بثقة عالية، فلا شيء يُبرَز."},
    "lean_real": {"en": "**Grad-CAM (Model A):** the model leans real. The map shows the weak evidence for fake that "
                        "still exists; colours are relative within this image, so do not over-read it.",
                  "ar": "**Grad-CAM (النموذج A):** يميل النموذج إلى «حقيقية». تُظهر الخريطة ما بقي من دليل ضعيف على "
                        "التزييف، والألوان نسبية داخل هذه الصورة، فلا تُفرط في تفسيرها."},
    "fake": {"en": "**Grad-CAM (Model A):** warm colours mark the regions that pushed the model towards fake "
                   "(DenseNet121 features.norm5, target = the single fake output).",
             "ar": "**Grad-CAM (النموذج A):** الألوان الدافئة تشير إلى المناطق التي دفعت النموذج نحو «مزيفة» "
                   "(الطبقة features.norm5 في DenseNet121، والهدف هو مخرج التزييف الوحيد)."},
    "failed": {"en": "Grad-CAM could not be computed: {err}", "ar": "تعذّر حساب Grad-CAM: {err}"},
    "unsupported": {"en": "Grad-CAM is not available for this architecture (no 4-D feature layer).",
                    "ar": "طريقة Grad-CAM غير متاحة لهذه البنية (لا توجد طبقة سمات رباعية الأبعاد)."},
    "no_model": {"en": "Grad-CAM and occlusion for Model A need Model A, which is not loaded.",
                 "ar": "يحتاج Grad-CAM والحجب إلى النموذج A، وهو غير محمَّل."},
}


def cam_note(state: str | None, lang: str, err: str = "") -> str:
    return pick(CAM_NOTE[state], lang).format(err=err) if state in CAM_NOTE else ""


OCC_LABEL = {"a": {"en": "Occlusion (Model A)", "ar": "الحجب (النموذج A)"},
             "b": {"en": "Occlusion (Model B, on the centre crop it analyses)",
                   "ar": "الحجب (النموذج B، على الجزء المركزي الذي يحلّله)"}}


def occlusion_note(occ: dict | None, which: str, lang: str, err: str = "") -> str:
    ar = norm(lang) == "ar"
    label = pick(OCC_LABEL[which], lang)
    if err:
        return f"تعذّر حساب الحجب: {err}" if ar else f"Occlusion could not be computed: {err}"
    if not occ:
        return ""
    if occ.get("flat"):
        if ar:
            return (f"**{label}:** لم يؤدِّ حجب أي منطقة إلى خفض درجة التزييف، فلا شيء في الصورة يدفع النموذج "
                    "موضعيًا نحو «مزيفة» (وهذا شائع عندما تكون النتيجة «حقيقية» بثقة عالية).")
        return (f"**{label}:** hiding no region lowered the fake score, so nothing in the image pushes the model "
                "towards fake locally (common for a confident “real” result).")
    if ar:
        return (f"**{label}:** الألوان الدافئة تشير إلى المناطق التي خفّض تمويهُها درجةَ التزييف أكثر من غيرها "
                f"({occ['passes']} تمريرة، ونافذة بعرض {occ['window'][0]} بكسل). أقوى منطقة منفردة خفّضت "
                f"اللوجيت بمقدار {occ['max_logit_drop']:.2f} واحتمال التزييف بمقدار {100 * occ['max_p_drop']:.1f} نقطة.")
    return (f"**{label}:** warm colours mark the regions whose blurring lowered the fake score the most "
            f"({occ['passes']} forward passes, window {occ['window'][0]} px). Strongest single region: "
            f"logit −{occ['max_logit_drop']:.2f}, P(fake) −{100 * occ['max_p_drop']:.1f} points.")


# --------------------------------------------------------------------------- #
# Comparing the two explanations
# --------------------------------------------------------------------------- #
AGREEMENT = {
    "none_computed": {"en": "not computed (one map is flat)", "ar": "لم يُحسب (إحدى الخريطتين مسطّحة)"},
    "strong": {"en": "strong agreement", "ar": "اتفاق قوي"},
    "moderate": {"en": "moderate agreement", "ar": "اتفاق متوسط"},
    "weak": {"en": "weak agreement", "ar": "اتفاق ضعيف"},
    "none": {"en": "no agreement", "ar": "لا اتفاق"},
    "contradict": {"en": "the maps contradict each other", "ar": "الخريطتان متعارضتان"},
}


def agreement_key(rho: float | None) -> str:
    if rho is None:
        return "none_computed"
    if rho >= 0.6:
        return "strong"
    if rho >= 0.3:
        return "moderate"
    if rho >= 0.1:
        return "weak"
    return "none" if rho > -0.1 else "contradict"


def agreement_label(rho: float | None, lang: str = "en") -> str:
    return pick(AGREEMENT[agreement_key(rho)], lang)


METHOD = {"Grad-CAM": {"en": "Grad-CAM", "ar": "Grad-CAM"}, "Occlusion": {"en": "Occlusion", "ar": "الحجب"}}


def ltr(text: str, lang: str) -> str:
    """Keep signed numbers like -0.003 left-to-right inside Arabic text.

    A left-to-right mark before the number makes the bidi algorithm treat the
    sign and digits as one LTR run (rule W7); one after stops it leaking out.
    """
    return f"\u200e{text}\u200e" if norm(lang) == "ar" else text


def summary_markdown(rho: float | None, faith: dict | None, lang: str = "en") -> str:
    ar = norm(lang) == "ar"
    n = lambda x, fmt: ltr(format(x, fmt), lang)  # noqa: E731
    meth = lambda k: pick(METHOD[k], lang) if k in METHOD else k  # noqa: E731
    lines = ["### هل يتفق التفسيران؟" if ar else "### Do the two explanations agree?"]
    if rho is None:
        lines.append("الاتفاق بين Grad-CAM والحجب: **لم يُحسب** (إحدى الخريطتين مسطّحة)." if ar else
                     "Agreement between Grad-CAM and occlusion: **not computed** (one of the maps is flat).")
    else:
        lines.append(f"معامل سبيرمان ρ بين خريطتَي Grad-CAM والحجب (النموذج A) يساوي **{ltr(f'{rho:.2f}', lang)}**، أي {agreement_label(rho, lang)}."
                     if ar else
                     f"Grad-CAM vs occlusion (Model A): Spearman ρ = **{rho:.2f}**, {agreement_label(rho, lang)}.")
        if rho < 0.3:
            lines.append("الاتفاق المنخفض يعني أن المناطق المبرَزة تُقرأ بحذر." if ar else
                         "Low agreement means the highlighted regions should be read with caution.")
    if not faith:
        lines.append("\n*فعّل «التحقق من وفاء الخريطتين» لاختبارهما مقابل خرائط عشوائية.*" if ar else
                     "\n*Tick “Check both maps against random maps” to test them with the deletion / insertion test.*")
        return "\n".join(lines)

    m = faith.get("margin", 0.02)
    lines += ["", "### أيّ الخريطتين وفيّة للنموذج؟" if ar else "### Which map is faithful to the model?"]
    if ar:
        lines += [f"| الخريطة | مساحة الحذف ↓ | مساحة الإدراج ↑ | الدرجة (إدراج − حذف) ↑ | تتفوق على كل خريطة عشوائية بفارق ≥ {m}؟ |",
                  "|---|---|---|---|---|"]
    else:
        lines += [f"| Map | Deletion AUC ↓ | Insertion AUC ↑ | Score (ins − del) ↑ | Beats every random map by ≥ {m}? |",
                  "|---|---|---|---|---|"]
    yes, no = ("نعم", "**لا**") if ar else ("yes", "**no**")
    for name, row in faith["methods"].items():
        lines.append(f"| {meth(name)} | {n(row['deletion_auc'], '.3f')} | {n(row['insertion_auc'], '.3f')} | "
                     f"{n(row['score'], '+.3f')} | {yes if row['beats_random'] else no} |")
    r = faith["random"]
    rand_name = (f"خرائط عشوائية (متوسط {len(r['seeds'])}، وأفضل درجة {n(r['best_score'], '+.3f')})" if ar else
                 f"Random maps (mean of {len(r['seeds'])}; best score {r['best_score']:+.3f})")
    lines.append(f"| {rand_name} | {n(r['deletion_auc'], '.3f')} | {n(r['insertion_auc'], '.3f')} | "
                 f"{n(r['score'], '+.3f')} | – |")
    if faith["most_faithful"]:
        best = meth(faith["most_faithful"])
        lines.append(f"\nالأكثر وفاءً في هذه الصورة: **{best}**." if ar else f"\nMost faithful on this image: **{best}**.")
    elif faith["methods"]:
        lines.append("\n**لا تتفوق أي خريطة على الخرائط العشوائية في هذه الصورة**، فلا يُعتمد على أيٍّ من التفسيرين هنا."
                     if ar else
                     "\n**No map beats random maps on this image**, so neither explanation is reliable here.")
    else:
        lines.append("\nالخريطتان مسطّحتان، فلا شيء يُختبر." if ar else "\nBoth maps are flat, so there is nothing to test.")
    return "\n".join(lines)
