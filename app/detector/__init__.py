"""Fake image detection with explainable AI: the thesis app's core package.

Modules
-------
config      file locations, environment variables, Model A config (model_config.json)
checkpoint  robust state-dict handling and architecture/head detection
model_a     the thesis DenseNet121 detector (+ Grad-CAM wiring)
model_b     UnivFD (Ojha et al., CVPR 2023) as a general second opinion
clip_vit    vendored OpenAI CLIP ViT image encoder used by UnivFD
gradcam     Grad-CAM, deletion/insertion metric, overlay rendering
face        optional crop to the largest face (OpenCV Haar cascade)
imaging     upload normalisation and safe URL loading
verdict     per-model / combined verdict rule and the HTML card
pipeline    end-to-end ``analyse()`` used by the UI and the tests

Heavy modules (torch) are imported by the modules that need them, so the
lightweight helpers can be imported and tested on their own.
"""

__version__ = "1.0.0"
