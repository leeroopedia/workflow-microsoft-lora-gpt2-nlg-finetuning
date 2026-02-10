#!/bin/bash
# Download pretrained GPT-2 checkpoints from HuggingFace.
#
# Usage:
#   bash scripts/download_checkpoints.sh

set -e

echo "Downloading pretrained model checkpoints..."
mkdir -p pretrained_checkpoints
cd pretrained_checkpoints

echo "  GPT-2 Small (117M)..."
wget -q https://s3.amazonaws.com/models.huggingface.co/bert/gpt2-pytorch_model.bin

echo "  GPT-2 Medium (345M)..."
wget -q https://s3.amazonaws.com/models.huggingface.co/bert/gpt2-medium-pytorch_model.bin

echo "  GPT-2 Large (774M)..."
wget -q https://s3.amazonaws.com/models.huggingface.co/bert/gpt2-large-pytorch_model.bin

cd ..
echo "Download complete! Checkpoints saved to pretrained_checkpoints/"
