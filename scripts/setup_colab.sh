#!/usr/bin/env bash
set -euo pipefail
python -m pip uninstall -y gradio gradio-client >/dev/null 2>&1 || true
python -m pip install -q -r requirements.txt
python - <<'PY'
import torch, gymnasium, minigrid, transformers, huggingface_hub
print('torch:', torch.__version__)
print('gymnasium:', gymnasium.__version__)
print('minigrid:', minigrid.__version__)
print('transformers:', transformers.__version__)
print('huggingface_hub:', huggingface_hub.__version__)
print('CUDA:', torch.cuda.is_available())
PY
