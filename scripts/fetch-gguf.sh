#!/usr/bin/env bash
# Download GGUF models for llama.cpp (vulkan profile) at a pinned revision.
set -euo pipefail
DIR="${GGUF_DIR:-$HOME/.cache/aiscr-atr/gguf}"
get() {  # repo revision file target
  mkdir -p "$(dirname "$DIR/$4")"
  [ -s "$DIR/$4" ] && { echo "already present: $4"; return; }
  # Download to .part and rename only on success, so an interrupted download
  # does not look like a finished file next time.
  curl -fL --retry 3 -C - -o "$DIR/$4.part" "https://huggingface.co/$1/resolve/$2/$3"
  mv "$DIR/$4.part" "$DIR/$4"
}
# PaddleOCR-VL-1.6 (Apache-2.0)
get PaddlePaddle/PaddleOCR-VL-1.6-GGUF 511b09642bb324401f15f97cc23bc67e8f0a291d PaddleOCR-VL-1.6-GGUF.gguf paddleocr-vl-1.6/model.gguf
get PaddlePaddle/PaddleOCR-VL-1.6-GGUF 511b09642bb324401f15f97cc23bc67e8f0a291d PaddleOCR-VL-1.6-GGUF-mmproj.gguf paddleocr-vl-1.6/mmproj.gguf
# GLM-OCR (MIT), Q8_0 conversion
get ggml-org/GLM-OCR-GGUF 65a42de1148dbed2297e922b5dbc7d9b70c36578 GLM-OCR-Q8_0.gguf glm-ocr/model.gguf
get ggml-org/GLM-OCR-GGUF 65a42de1148dbed2297e922b5dbc7d9b70c36578 mmproj-GLM-OCR-Q8_0.gguf glm-ocr/mmproj.gguf
echo "done: $DIR"
