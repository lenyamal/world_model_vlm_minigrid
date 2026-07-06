#!/usr/bin/env bash
set -euo pipefail

CONFIG="${1:-configs/default.yaml}"

python -m scripts.collect_data --config "$CONFIG"
python -m scripts.train_world_model --config "$CONFIG"
python -m scripts.evaluate --config "$CONFIG"

EVAL_DIR=$(python -c 'import sys,yaml; print(yaml.safe_load(open(sys.argv[1], encoding="utf-8"))["eval"]["output_dir"])' "$CONFIG")
echo "Готово. Результаты сохранены в: $EVAL_DIR"
