"""Per-model and combined verdicts, plus the HTML verdict card.

Rule (also shown in the UI)
---------------------------
* Each model gives P(fake). With threshold t = 0.5 and margin m = 0.15:
  P >= t + m -> FAKE, P <= t - m -> REAL, otherwise UNCERTAIN.
* Combined, when both models ran:
  - if one says FAKE and the other REAL -> UNCERTAIN ("models disagree");
  - otherwise the verdict of the average P(fake), with the same bands.
* With only one model, the combined verdict is that model's verdict.
"""

from __future__ import annotations

import html
from dataclasses import dataclass

from .config import UNCERTAIN_MARGIN

FAKE, REAL, UNCERTAIN, UNAVAILABLE = "FAKE", "REAL", "UNCERTAIN", "N/A"

COLORS = {FAKE: "#d64545", REAL: "#2f9e60", UNCERTAIN: "#d99a00", UNAVAILABLE: "#8a8a8a"}


@dataclass
class ModelResult:
    name: str
    p_fake: float | None          # None when the model did not run
    threshold: float = 0.5
    note: str = ""                # e.g. "no face found: out of training domain"
    error: str | None = None
    kind: str = ""                # "a" or "b": which model (used for translated names and pins)
    note_key: str | None = None   # key into i18n.MODEL_NOTE for a translated note

    @property
    def available(self) -> bool:
        return self.p_fake is not None

    @property
    def label(self) -> str:
        return label_for(self.p_fake, self.threshold) if self.available else UNAVAILABLE


@dataclass
class Verdict:
    label: str
    p_fake: float | None
    reason: str
    reason_key: str | None = None   # key into i18n.REASON
    only_kind: str | None = None    # which model, when only one ran


def label_for(p: float, threshold: float = 0.5, margin: float = UNCERTAIN_MARGIN) -> str:
    if p >= threshold + margin:
        return FAKE
    if p <= threshold - margin:
        return REAL
    return UNCERTAIN


def combine(results: list[ModelResult], margin: float = UNCERTAIN_MARGIN) -> Verdict:
    ran = [r for r in results if r.available]
    if not ran:
        return Verdict(UNAVAILABLE, None, "No model could be run.", "none")
    if len(ran) == 1:
        r = ran[0]
        return Verdict(label_for(r.p_fake, r.threshold, margin), r.p_fake,
                       f"Only {r.name.split(':')[0]} was available.", "only", r.kind or None)
    labels = {r.label for r in ran}
    mean_p = sum(r.p_fake for r in ran) / len(ran)
    threshold = sum(r.threshold for r in ran) / len(ran)
    if {FAKE, REAL} <= labels:
        return Verdict(UNCERTAIN, mean_p, "The models disagree (one says FAKE, the other REAL).", "disagree")
    label = label_for(mean_p, threshold, margin)
    if len(labels) == 1 and label != UNCERTAIN:
        return Verdict(label, mean_p, "Both models agree.", "agree")
    return Verdict(label, mean_p, "Based on the average P(fake).", "average")


# --------------------------------------------------------------------------- #
# HTML (styles in detector/ui_style.py)
# --------------------------------------------------------------------------- #
CLASS = {FAKE: "fid-fake", REAL: "fid-real", UNCERTAIN: "fid-unsure", UNAVAILABLE: "fid-na"}


def _key(result: ModelResult, index: int) -> str:
    return (result.kind or "ab"[min(index, 1)]).upper()


def _scale(results: list[ModelResult], verdict: Verdict, lang: str) -> str:
    from . import i18n

    pins = []
    for i, r in enumerate(results):
        if not r.available:
            continue
        side = "up" if i == 0 else "down"
        pins.append(f'<span class="fid-pin fid-pin-{side} {CLASS[r.label]}" style="--x:{100 * r.p_fake:.1f}%">'
                    f"<b>{_key(r, i)}</b></span>")
    avg = (f'<span class="fid-avg" style="--x:{100 * verdict.p_fake:.1f}%" '
           f'title="{i18n.pick(i18n.SCALE["average"], lang)}"></span>') if verdict.p_fake is not None else ""
    summary = ", ".join(f"{i18n.pick(i18n.MODEL_SHORT.get(r.kind, {'en': r.name, 'ar': r.name}), lang)} "
                        f"{100 * r.p_fake:.1f}%" for r in results if r.available)
    lo, hi = i18n.LO, i18n.HI
    return (
        f'<div class="fid-scale" role="img" aria-label="{html.escape(summary)}">'
        f'<div class="fid-track"><span class="z z-real" style="flex-basis:{lo}%"></span>'
        f'<span class="z z-unsure" style="flex-basis:{hi - lo}%"></span><span class="z z-fake"></span></div>'
        f'{"".join(pins)}{avg}</div>'
        f'<div class="fid-axis"><span style="flex-basis:{lo}%">{i18n.pick(i18n.SCALE["real"], lang)}</span>'
        f'<span style="flex-basis:{hi - lo}%">{i18n.pick(i18n.SCALE["unsure"], lang)}</span>'
        f'<span>{i18n.pick(i18n.SCALE["fake"], lang)}</span></div>'
    )


def _row(result: ModelResult, index: int, lang: str) -> str:
    from . import i18n

    name = html.escape(i18n.model_name(result, lang))
    if result.available:
        note = i18n.model_note(result, lang)
        value = f"{100 * result.p_fake:.1f}%"
        chip = i18n.pick(i18n.CHIP[result.label], lang)
        cls = CLASS[result.label]
    else:
        note = result.error or ""
        value, chip, cls = "–", i18n.pick(i18n.CHIP[UNAVAILABLE], lang), CLASS[UNAVAILABLE]
    note_html = f'<div class="fid-m-note">{html.escape(note)}</div>' if note else ""
    return (f'<li class="fid-m {cls}"><span class="fid-key">{_key(result, index)}</span>'
            f'<div><div class="fid-m-name">{name}</div>{note_html}</div>'
            f'<div class="fid-m-val">{value}<small>{html.escape(chip)}</small></div></li>')


def render_card(verdict: Verdict, results: list[ModelResult], lang: str = "en") -> str:
    from . import i18n

    word = i18n.pick(i18n.VERDICT_WORD.get(verdict.label, i18n.VERDICT_WORD[UNAVAILABLE]), lang)
    score = ""
    if verdict.p_fake is not None:
        n_ran = sum(r.available for r in results)
        cap = i18n.pick(i18n.SCALE["score"], lang)
        if n_ran > 1:
            cap += f" ({i18n.pick(i18n.SCALE['average'], lang)})"
        score = (f'<div class="fid-score"><span class="fid-score-num">{100 * verdict.p_fake:.1f}%</span>'
                 f'<span class="fid-score-cap">{cap}</span></div>')
    scale = _scale(results, verdict, lang) if any(r.available for r in results) else ""
    rows = "".join(_row(r, i, lang) for i, r in enumerate(results))
    return (
        f'<div class="fid-card {CLASS.get(verdict.label, "fid-na")}">'
        f'<div class="fid-head"><div class="fid-verdict">{html.escape(word)}</div>{score}</div>'
        f'<p class="fid-reason">{html.escape(i18n.reason(verdict, lang))}</p>'
        f'{scale}<ul class="fid-models">{rows}</ul></div>'
    )


def render_message(title: str, body: str, label: str = UNAVAILABLE) -> str:
    return (f'<div class="fid-card {CLASS.get(label, "fid-na")} fid-message">'
            f'<div class="fid-verdict">{html.escape(title)}</div>'
            f'<p class="fid-reason">{html.escape(body)}</p></div>')


from .ui_style import APP_CSS as CARD_CSS  # noqa: E402, F401  (kept under its old name)
