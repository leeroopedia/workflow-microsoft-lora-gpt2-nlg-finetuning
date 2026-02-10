#!/usr/bin/env python3
"""
BPE-encode formatted JSONL data for GPT-2 training.

Reads JSONL files with 'context' and 'completion' text fields and encodes
them into BPE token ID sequences using the GPT-2 vocabulary.

Usage:
    python scripts/encode_data.py \
        --input data/e2e/train_formatted.jsonl \
        --vocab vocab \
        --output data/e2e/train.jsonl \
        --add_bos --add_eos

    python scripts/encode_data.py --help
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.data.encoder import get_encoder

parser = argparse.ArgumentParser(description="GPT-2 BPE Data Encoder")
parser.add_argument("--input", required=True, type=str, help="input JSONL file (text)")
parser.add_argument("--vocab", required=True, type=str, help="path to vocab directory")
parser.add_argument("--output", required=True, type=str, help="output JSONL file (token IDs)")
parser.add_argument("--add_bos", action="store_true", help="add BOS token (50256)")
parser.add_argument("--add_eos", action="store_true", help="add EOS token (50256)")


def main():
    args = parser.parse_args()

    enc = get_encoder(args.vocab)
    bos = 50256
    eos = 50256

    writer = open(args.output, "w")
    line_idx = 0

    with open(args.input, "r") as reader:
        for line in reader:
            items = json.loads(line.strip())
            context = items["context"]
            completion = items["completion"]

            context_bpes, _ = enc.encode(context)
            if args.add_bos:
                context_bpes += [bos]

            completion_bpes, _ = enc.encode(" " + completion)
            if args.add_eos:
                completion_bpes += [eos]

            ft_json = {"context": context_bpes, "completion": completion_bpes}
            writer.write(json.dumps(ft_json) + "\n")
            line_idx += 1

    writer.close()
    print(f"Encoded {line_idx} examples to {args.output}")


if __name__ == "__main__":
    main()
