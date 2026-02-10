#!/bin/bash
# Prepare datasets: convert raw format to JSONL, then BPE-encode.
#
# Usage:
#   bash scripts/prepare_data.sh
#
# Prerequisites:
#   - Raw datasets in data/{e2e,webnlg_challenge_2017,dart}/
#   - GPT-2 vocab files in vocab/

set -e

echo "=== Dataset Preparation ==="

# E2E
echo "Creating E2E datasets..."
path=data/e2e
if [ -f "$path/train.txt" ]; then
    echo "  train..."
    python -c "from src.data.format_converters import convert_e2e; convert_e2e('$path/train.txt', '$path/train_formatted.jsonl')"
    python scripts/encode_data.py --vocab vocab --input $path/train_formatted.jsonl --output $path/train.jsonl --add_bos --add_eos

    echo "  test..."
    python -c "from src.data.format_converters import convert_e2e; convert_e2e('$path/test.txt', '$path/test_formatted.jsonl')"
    python scripts/encode_data.py --vocab vocab --input $path/test_formatted.jsonl --output $path/test.jsonl --add_bos --add_eos

    echo "  valid..."
    python -c "from src.data.format_converters import convert_e2e; convert_e2e('$path/valid.txt', '$path/valid_formatted.jsonl')"
    python scripts/encode_data.py --vocab vocab --input $path/valid_formatted.jsonl --output $path/valid.jsonl --add_bos --add_eos
else
    echo "  Skipping E2E (no data found at $path/train.txt)"
fi

# WebNLG
echo "Creating WebNLG datasets..."
path=data/webnlg_challenge_2017
if [ -f "$path/train.json" ]; then
    echo "  train..."
    python -c "from src.data.format_converters import convert_webnlg; convert_webnlg('$path/train.json', '$path/train_formatted.jsonl')"
    python scripts/encode_data.py --vocab vocab --input $path/train_formatted.jsonl --output $path/train.jsonl --add_bos --add_eos

    echo "  test..."
    python -c "from src.data.format_converters import convert_webnlg; convert_webnlg('$path/test.json', '$path/test_formatted.jsonl')"
    python scripts/encode_data.py --vocab vocab --input $path/test_formatted.jsonl --output $path/test.jsonl --add_bos --add_eos

    echo "  valid..."
    python -c "from src.data.format_converters import convert_webnlg; convert_webnlg('$path/dev.json', '$path/valid_formatted.jsonl')"
    python scripts/encode_data.py --vocab vocab --input $path/valid_formatted.jsonl --output $path/valid.jsonl --add_bos --add_eos
else
    echo "  Skipping WebNLG (no data found at $path/train.json)"
fi

# DART
echo "Creating DART datasets..."
path=data/dart
if [ -f "$path/dart-v1.1.1-full-train.json" ]; then
    echo "  train..."
    python -c "from src.data.format_converters import convert_dart; convert_dart('$path/dart-v1.1.1-full-train.json', '$path/train_formatted.jsonl')"
    python scripts/encode_data.py --vocab vocab --input $path/train_formatted.jsonl --output $path/train.jsonl --add_bos --add_eos

    echo "  test..."
    python -c "from src.data.format_converters import convert_dart; convert_dart('$path/dart-v1.1.1-full-test.json', '$path/test_formatted.jsonl')"
    python scripts/encode_data.py --vocab vocab --input $path/test_formatted.jsonl --output $path/test.jsonl --add_bos --add_eos

    echo "  valid..."
    python -c "from src.data.format_converters import convert_dart; convert_dart('$path/dart-v1.1.1-full-dev.json', '$path/valid_formatted.jsonl')"
    python scripts/encode_data.py --vocab vocab --input $path/valid_formatted.jsonl --output $path/valid.jsonl --add_bos --add_eos
else
    echo "  Skipping DART (no data found at $path/dart-v1.1.1-full-train.json)"
fi

echo "=== Dataset preparation complete! ==="
