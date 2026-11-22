#!/usr/bin/env bash
# Biotério Forte - API de análise (Linux/macOS)
set -e
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
  python3 -m venv .venv
  .venv/bin/pip install --upgrade pip
  if command -v nvidia-smi >/dev/null; then
    .venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
  else
    .venv/bin/pip install torch torchvision
  fi
  .venv/bin/pip install -r requirements.txt
fi
if [ ! -f model/seg_model/best.pt ] && ! ls model/*/seg_model/best.pt >/dev/null 2>&1; then
  echo "ATENÇÃO: extraia rodent_behavior_model.zip dentro de api/model"
fi
exec .venv/bin/python app.py
