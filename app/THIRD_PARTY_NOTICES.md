# Third-party notices

## UniversalFakeDetect (UnivFD): `weights/univfd_fc_weights.pth`

The file `weights/univfd_fc_weights.pth` is an unmodified copy of
`pretrained_weights/fc_weights.pth` from https://github.com/WisconsinAIVision/UniversalFakeDetect
(commit 030495a, SHA-256 `477100745713bcc957beb2b40859536859b6483fd6301b3b9293151b194c7847`).

Utkarsh Ojha, Yuheng Li, Yong Jae Lee. *Towards Universal Fake Image Detectors that
Generalize Across Generative Models.* CVPR 2023, pp. 24480-24489.

```
MIT License

Copyright (c) 2025 Wisconsin AI and Vision Lab (WAIV)

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## OpenAI CLIP: `detector/clip_vit.py` and the ViT-L/14 weights

`detector/clip_vit.py` is adapted from https://github.com/openai/CLIP (clip/model.py, vision
tower only). The ViT-L/14 weights are downloaded at run time from OpenAI or from the Hugging
Face mirror `timm/vit_large_patch14_clip_224.openai`; they are not redistributed here.

Alec Radford et al. *Learning Transferable Visual Models From Natural Language Supervision.* ICML 2021.

```
MIT License

Copyright (c) 2021 OpenAI

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Example image: `examples/nasa_astronaut.jpg`

Portrait of astronaut Eileen Collins (NASA), as distributed with scikit-image
(`skimage.data.astronaut()`), which lists it as public domain (NASA Great Images database,
no known copyright restrictions). It is a real photograph.
