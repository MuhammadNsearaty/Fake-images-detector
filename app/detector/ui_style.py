"""Theme and stylesheet for the Gradio page.

Design: a photo-forensics examination sheet. Light mode is a cool grey light
table, dark mode a slate screening room (not black). One typeface, Readex Pro,
drawn for Arabic and Latin together, so both languages share one voice. The one
loud element is the verdict scale, whose shaded middle band is the uncertainty
the thesis insists on; everything else stays quiet.
"""

from __future__ import annotations

PALETTE = {
    #            light       dark
    "page":    ("#EDF0F2", "#0F171E"),
    "surface": ("#FFFFFF", "#16212A"),
    "sunken":  ("#F5F7F8", "#121B23"),
    "ink":     ("#18232C", "#E3E9ED"),
    "muted":   ("#56666F", "#93A3AE"),
    "rule":    ("#D3DAE0", "#283642"),
    "accent":  ("#1E6A8D", "#72B8D4"),
    "accent_hover": ("#175672", "#94CBE0"),
    "on_accent": ("#FFFFFF", "#0F171E"),
}


def build_theme():
    import gradio as gr

    P = PALETTE
    theme = gr.themes.Base(
        font=[gr.themes.GoogleFont("Readex Pro"), "Segoe UI", "Tahoma", "sans-serif"],
        font_mono=["ui-monospace", "Consolas", "monospace"],
        radius_size=gr.themes.sizes.radius_md,
        text_size=gr.themes.sizes.text_md,
    )
    pairs = {
        "body_background_fill": "page", "background_fill_primary": "surface", "background_fill_secondary": "sunken",
        "block_background_fill": "surface", "panel_background_fill": "surface",
        "body_text_color": "ink", "block_title_text_color": "ink", "block_label_text_color": "muted",
        "body_text_color_subdued": "muted", "block_info_text_color": "muted",
        "border_color_primary": "rule", "block_border_color": "rule", "input_border_color": "rule",
        "input_background_fill": "sunken", "input_background_fill_focus": "surface",
        "input_border_color_focus": "accent", "color_accent": "accent", "loader_color": "accent",
        "link_text_color": "accent", "link_text_color_hover": "accent_hover",
        "button_primary_background_fill": "accent", "button_primary_background_fill_hover": "accent_hover",
        "button_primary_text_color": "on_accent", "button_primary_text_color_hover": "on_accent",
        "button_secondary_background_fill": "surface", "button_secondary_background_fill_hover": "sunken",
        "button_secondary_border_color": "rule", "button_secondary_text_color": "ink",
        "checkbox_background_color_selected": "accent", "checkbox_border_color_selected": "accent",
        "checkbox_border_color": "rule", "checkbox_label_background_fill": "surface",
        "checkbox_label_background_fill_selected": "sunken", "checkbox_label_border_color": "rule",
        "checkbox_label_text_color_selected": "ink",
        "table_border_color": "rule", "table_even_background_fill": "surface", "table_odd_background_fill": "sunken",
        "block_label_background_fill": "surface", "block_label_border_color": "rule",
        "accordion_text_color": "ink",
    }
    import inspect

    allowed = set(inspect.signature(theme.set).parameters)
    values = {}
    for var, key in pairs.items():
        light, dark = P[key]
        values[var] = light
        if f"{var}_dark" in allowed:      # a few variables have no dark twin in Gradio
            values[f"{var}_dark"] = dark
    values = {k: v for k, v in values.items() if k in allowed}
    values.update(block_shadow="none", block_shadow_dark="none", button_primary_shadow="none",
                  button_primary_shadow_hover="none", button_large_text_weight="500",
                  block_label_text_weight="500", block_title_text_weight="500", prose_header_text_weight="600",
                  block_border_width="1px", layout_gap="18px")
    return theme.set(**values)


APP_CSS = """
:root{--fid-fake:#B8324A;--fid-real:#1D7F5F;--fid-unsure:#9C6A08;--fid-rule:#D3DAE0;--fid-muted:#56666F;
--fid-track:#E3E8EC;--fid-surface:#FFFFFF}
.dark{--fid-fake:#F0697E;--fid-real:#4CC593;--fid-unsure:#E3B04B;--fid-rule:#283642;--fid-muted:#93A3AE;
--fid-track:#1F2C37;--fid-surface:#16212A}
.gradio-container{max-width:1240px !important;margin-inline:auto !important}

#fid-head{align-items:flex-end;gap:16px;margin-top:8px}
#fid-title h1{font-size:clamp(1.9rem,3.2vw,2.6rem);font-weight:600;letter-spacing:-.02em;line-height:1.1;margin:0}
#fid-lede p{color:var(--fid-muted);max-width:62ch;margin:.4rem 0 0;font-size:1.02rem}
#fid-controls{display:flex;flex-direction:row;flex-wrap:wrap;justify-content:flex-end;align-items:center;gap:10px}
#fid-lang{flex:0 0 auto;min-width:0 !important}
#fid-lang .wrap{gap:4px}
#fid-lang label{gap:8px}
#fid-lang label input{margin:0 !important}
#fid-theme{flex:0 0 auto;min-width:0 !important}
#fid-status{font-size:.8rem;color:var(--fid-muted)}
#fid-status p{margin:0}
#fid-privacy{font-size:.82rem;color:var(--fid-muted);border-inline-start:2px solid var(--fid-rule);padding-inline-start:10px}
#fid-privacy p{margin:0}
#fid-explain-h h3{margin:6px 0 0;font-weight:600}
.fid-xai{font-size:.95rem}
.fid-xai table{font-size:.88rem;width:100%}
.fid-xai th,.fid-xai td{text-align:start !important}
.fid-xai h3{font-size:1.05rem;font-weight:600;margin-top:1.1rem}
#fid-footer{font-size:.82rem;color:var(--fid-muted);text-align:center;max-width:82ch;margin:28px auto 4px;line-height:1.6}
[dir=rtl] .gradio-container{font-size:1.03rem}
/* Gradio stamps dir="ltr" on every block; in Arabic mode the page direction wins, except for
   the link box and the raw JSON, which stay left-to-right. */
html[dir=rtl] .gradio-container [dir=ltr]{direction:rtl}
html[dir=rtl] .gradio-container .prose,html[dir=rtl] .gradio-container .info-text{text-align:start}
html[dir=rtl] #fid-url input,html[dir=rtl] #fid-details,html[dir=rtl] #fid-details *{direction:ltr;text-align:left}

.fid-card{--v:var(--fid-muted);border:1px solid var(--fid-rule);border-radius:12px;padding:22px 24px 10px;
background:var(--fid-surface)}
.fid-fake{--v:var(--fid-fake);--pc:var(--fid-fake)}
.fid-real{--v:var(--fid-real);--pc:var(--fid-real)}
.fid-unsure{--v:var(--fid-unsure);--pc:var(--fid-unsure)}
.fid-na{--v:var(--fid-muted);--pc:var(--fid-muted)}
.fid-head{display:flex;justify-content:space-between;align-items:flex-end;gap:16px;flex-wrap:wrap}
.fid-verdict{font-size:clamp(2rem,3.6vw,2.8rem);font-weight:600;line-height:1.05;letter-spacing:-.015em;color:var(--v)}
.fid-message .fid-verdict{font-size:1.5rem}
.fid-score{display:flex;flex-direction:column;align-items:flex-end;text-align:end}
.fid-score-num{font-size:1.7rem;font-weight:500;font-variant-numeric:tabular-nums;line-height:1.1}
.fid-score-cap{font-size:.8rem;color:var(--fid-muted)}
.fid-reason{margin:8px 0 18px;color:var(--fid-muted);max-width:62ch}
.fid-scale{position:relative;height:66px}
.fid-track{position:absolute;inset-inline:0;top:28px;height:10px;border-radius:5px;display:flex;overflow:hidden;
background:var(--fid-track)}
.fid-track .z{display:block;height:100%;flex-shrink:0}
.fid-track .z-real{background:color-mix(in srgb,var(--fid-real) 38%,transparent)}
.fid-track .z-unsure{background:repeating-linear-gradient(135deg,color-mix(in srgb,var(--fid-unsure) 55%,transparent) 0 3px,transparent 3px 7px)}
.fid-track .z-fake{flex:1 1 auto;background:color-mix(in srgb,var(--fid-fake) 38%,transparent)}
.fid-pin{position:absolute;inset-inline-start:var(--x);translate:-50% 0;display:flex;flex-direction:column;align-items:center}
[dir=rtl] .fid-pin{translate:50% 0}
.fid-pin b{display:grid;place-items:center;width:20px;height:20px;border-radius:50%;background:var(--pc);
color:var(--fid-surface);font-size:.7rem;font-weight:600}
.fid-pin::after{content:"";width:2px;height:8px;background:var(--pc)}
.fid-pin-up{top:0}
.fid-pin-down{top:38px;flex-direction:column-reverse}
.fid-avg{position:absolute;top:25px;inset-inline-start:var(--x);width:16px;height:16px;translate:-50% 0;rotate:45deg;
background:var(--v);border:3px solid var(--fid-surface);border-radius:3px}
[dir=rtl] .fid-avg{translate:50% 0}
.fid-axis{display:flex;font-size:.78rem;color:var(--fid-muted);margin-top:2px}
.fid-axis span{flex-shrink:0}
.fid-axis span:nth-child(2){text-align:center}
.fid-axis span:last-child{flex:1 1 auto;text-align:end}
.fid-models{list-style:none !important;margin:16px 0 0 !important;padding:0 !important;border-top:1px solid var(--fid-rule)}
.fid-m{display:grid;grid-template-columns:auto 1fr auto;gap:12px;align-items:start;padding:12px 0;margin:0 !important;
border-bottom:1px solid var(--fid-rule)}
.fid-m:last-child{border-bottom:0}
.fid-key{display:grid;place-items:center;width:24px;height:24px;border-radius:50%;background:var(--pc);
color:var(--fid-surface);font-size:.75rem;font-weight:600;margin-top:1px}
.fid-m-name{font-weight:500}
.fid-m-note{font-size:.84rem;color:var(--fid-muted);margin-top:2px;max-width:60ch}
.fid-m-val{text-align:end;font-variant-numeric:tabular-nums;font-size:1.05rem;font-weight:500;white-space:nowrap}
.fid-m-val small{display:block;font-size:.76rem;color:var(--pc);font-weight:500}
@media (max-width:640px){.fid-card{padding:18px 16px 8px}.fid-score{align-items:flex-start;text-align:start}
.fid-xai table{display:block;overflow-x:auto;width:auto}.fid-xai td,.fid-xai th{white-space:nowrap}}
@media (prefers-reduced-motion:reduce){*{transition:none !important;animation:none !important}}
"""
