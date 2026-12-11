#!/usr/bin/env bash
# Pod setup for q4/build_q4.py (CPU work only; any pod with ~200 GB disk). Pins the same tools as
# the local build: converter = llama.cpp 505b1ed (b10034, the local ~/llama.cpp-source checkout),
# quantizer = llama.cpp release b8683 (the build Bionic ships as llama-server/llama-quantize).
#   bash q4/pod_setup.sh            # then, e.g.:
#   export LLAMA_CPP=/workspace/llama.cpp-convert LLAMA_QUANTIZE=/workspace/llama.cpp-quant/build/bin/llama-quantize
#   python q4/build_q4.py --size 9b --arm base --adapters-root /workspace/adapters --work /workspace/q4work --out /workspace/q4out
set -euo pipefail
W=${W:-/workspace}
pip install -q "transformers>=5.17" "peft>=0.21" safetensors huggingface_hub sentencepiece numpy
if [ ! -d "$W/llama.cpp-convert" ]; then
  git clone -q https://github.com/ggml-org/llama.cpp "$W/llama.cpp-convert"
fi
git -C "$W/llama.cpp-convert" fetch -q --tags && git -C "$W/llama.cpp-convert" checkout -q 505b1ed
pip install -q -r "$W/llama.cpp-convert/requirements/requirements-convert_hf_to_gguf.txt" || true
if [ ! -x "$W/llama.cpp-quant/build/bin/llama-quantize" ]; then
  [ -d "$W/llama.cpp-quant" ] || git clone -q https://github.com/ggml-org/llama.cpp "$W/llama.cpp-quant"
  git -C "$W/llama.cpp-quant" fetch -q --tags && git -C "$W/llama.cpp-quant" checkout -q b8683
  cmake -S "$W/llama.cpp-quant" -B "$W/llama.cpp-quant/build" -DGGML_CUDA=OFF -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release >/dev/null
  cmake --build "$W/llama.cpp-quant/build" --target llama-quantize -j"$(nproc)" >/dev/null
fi
"$W/llama.cpp-quant/build/bin/llama-quantize" --version 2>&1 | grep -m1 version || true
echo "pod ready: LLAMA_CPP=$W/llama.cpp-convert LLAMA_QUANTIZE=$W/llama.cpp-quant/build/bin/llama-quantize"
