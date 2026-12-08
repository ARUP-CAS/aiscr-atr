# Model containers

One model = one directory = one image. The interface is described in
[`docs/model-services.md`](../docs/model-services.md).

| Directory | Model | Licence | Status |
|---|---|---|---|
| `layout-ppdoclayoutv3/` | PP-DocLayoutV3 (`PaddlePaddle/PP-DocLayoutV3_safetensors`, pinned revision); `Dockerfile.onnx` = ONNX Runtime on CPU (default, 773 MB), `Dockerfile` = PyTorch for GPU (2.3 GB) | Apache-2.0 | done |
| `ocr-text` service in compose | PaddleOCR-VL-1.6 behind vLLM (pinned revision) or llama.cpp (profile `vulkan`) | Apache-2.0 | running; model choice awaits evaluation |
| `ocr-alt` service in compose | GLM-OCR behind vLLM (pinned revision) or llama.cpp (profile `vulkan-alt`) | MIT | running; model choice awaits evaluation |
| `pageclass-vit/` (planned) | `ufal/vit-historical-page` (ATRIUM, ÚFAL) | MIT | phase 7; directory, compose service and adapter do not exist yet |

New model: add a directory with a `Dockerfile` and a thin server implementing the interface,
a service in `docker-compose.yml`, and an adapter plus a row in `config/pipeline.yaml`.

## Layout image: dependencies and releases

The runtime stage of `layout-ppdoclayoutv3/Dockerfile.onnx` installs only hash-pinned
dependencies (`pip install --require-hashes -r requirements-onnx.txt`) on a base image pinned
by digest. `requirements-onnx.txt` is a generated lock file: edit `requirements-onnx.in` and
recompile it with `uv pip compile ... --generate-hashes` (the exact command is in the header
of the `.txt`); do not edit the `.txt` by hand.

Release images are built by [`.github/workflows/images.yml`](../.github/workflows/images.yml)
from tags `vX.Y.Z`; the layout image is published as
`ghcr.io/arup-cas/aiscr-atr-layout-ppdoclayoutv3:<version>-onnx`.

## ArchaeoDocLayout (layout with the `handwriting` class)

The fine-tuned PP-DocLayoutV3 is on Hugging Face as
[`aiscr/ArchaeoDocLayout`](https://huggingface.co/aiscr/ArchaeoDocLayout) (Apache-2.0, tag `v0.1`;
procedure and results in [`training/layout/README.md`](../training/layout/README.md)).
The repository is still private, so the default compose uses the original PP-DocLayoutV3,
which does not know the `handwriting` class. Building an image with ArchaeoDocLayout:

```bash
cd models/layout-ppdoclayoutv3
HF_TOKEN=… docker build --secret id=hf_token,env=HF_TOKEN -f Dockerfile.onnx \
  --build-arg MODEL_ID=aiscr/ArchaeoDocLayout --build-arg MODEL_REVISION=v0.1 \
  -t ghcr.io/arup-cas/aiscr-atr-layout-ppdoclayoutv3:archaeodoclayout-v0.1 .
```

Once the repository is public, the token is no longer needed and it is enough to change the
default `MODEL_ID` and `MODEL_REVISION`.
