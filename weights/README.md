# weights/

| File | What | Where it comes from |
|---|---|---|
| `joint_densenet121.pth` | **Model A**: the thesis DenseNet121, jointly trained on GAN-Faces + DeepFakeFace | **You add it** (your Kaggle `best.pt` / `state_dict` file, renamed) |
| `model_config.json` *(optional)* | Describes a different Model A (architecture, input size, normalisation, threshold, names) | You, only when the model is not the thesis DenseNet121 |
| `univfd_fc_weights.pth` | **Model B** linear probe (4 KB, MIT) | Included. Copy of `pretrained_weights/fc_weights.pth` from [UniversalFakeDetect](https://github.com/WisconsinAIVision/UniversalFakeDetect) |

The CLIP ViT-L/14 backbone for Model B (about 0.9-1.7 GB) is **not** stored here. It is downloaded
on first use (Hugging Face `timm/vit_large_patch14_clip_224.openai`, or OpenAI's CDN) and cached.
To use a copy you downloaded yourself, set `UNIVFD_CLIP_PATH=/path/to/ViT-L-14.pt`.

## Model A checkpoint

Expected path: `weights/joint_densenet121.pth` (or set the env var `MODEL_A_PATH`).

The loader accepts:

* `torch.save(model.state_dict(), path)`, the thesis format: keys `features.*` and `classifier.1.weight/bias`
  (the `Sequential(Dropout(0.5), Linear(1024, 1))` head);
* a plain `Linear(1024, 1)` head (`classifier.weight/bias`);
* keys prefixed with `module.` (DataParallel), `_orig_mod.` (torch.compile) or `model.`;
* a dict wrapping the state dict: `{"model_state_dict": ...}`, `{"state_dict": ...}`, `{"model": ...}`;
* ResNet-18/34/50/101/152 (`fc` or `fc.1` head) and DenseNet-121/161/169/201, detected from the keys.

The architecture is always built with `weights=None`, so nothing is downloaded from ImageNet.

## Optional `model_config.json`

Put it next to the weights (or name it `<weights-file-stem>.json`, or point `MODEL_A_CONFIG` at it).
All fields are optional; anything missing falls back to the thesis defaults.

```json
{
  "arch": "densenet121",
  "head": "dropout_linear",
  "img_size": 224,
  "mean": [0.485, 0.456, 0.406],
  "std": [0.229, 0.224, 0.225],
  "threshold": 0.5,
  "target_layer": "features.norm5",
  "name": "Model A: thesis DenseNet121 (jointly trained)",
  "trained_on": "GAN-Faces (StyleGAN) + DeepFakeFace (SD 1.5), 142k face images"
}
```

* `arch`: any torchvision model name (`resnet50`, `efficientnet_b0`, `convnext_tiny`, ...) or `timm:<name>`
  (then also `pip install timm`). The single-logit head is rebuilt from the checkpoint keys.
* `target_layer`: dotted path for Grad-CAM; integers index children, e.g. `layer4.-1` = `model.layer4[-1]`.
  Defaults: `features.norm5` (DenseNet), `layer4.-1` (ResNet), otherwise the last Conv/BatchNorm layer.

Files saved as a whole pickled model (`torch.save(model)`) are refused by default, because loading a pickle
can run code. Re-save as a state dict, or set `MODEL_A_ALLOW_PICKLE=1` for a file you trust.
