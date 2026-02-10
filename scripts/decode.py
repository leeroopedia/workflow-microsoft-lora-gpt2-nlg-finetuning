#!/usr/bin/env python3
"""
Decode beam search outputs from token IDs to text.

Converts the JSONL output of beam search (containing token IDs) back to
human-readable text using the GPT-2 BPE vocabulary. Also formats reference
texts for evaluation.

Usage:
    # E2E dataset
    python scripts/decode.py \
        --vocab ./vocab \
        --sample_file ./trained_models/GPT2_M/e2e/predict.jsonl \
        --input_file ./data/e2e/test_formatted.jsonl \
        --output_ref_file e2e_ref.txt \
        --output_pred_file e2e_pred.txt

    # WebNLG/DART dataset
    python scripts/decode.py \
        --vocab ./vocab \
        --sample_file ./trained_models/GPT2_M/webnlg/predict.jsonl \
        --input_file ./data/webnlg_challenge_2017/test_formatted.jsonl \
        --ref_type webnlg --ref_num 6 \
        --output_ref_file eval/GenerationEval/data/references_webnlg \
        --output_pred_file eval/GenerationEval/data/hypothesis_webnlg \
        --tokenize --lower

    python scripts/decode.py --help
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.generation.decode import decode_predictions

parser = argparse.ArgumentParser(description="GPT-2 BPE Decoding and Reference Formatting")

parser.add_argument("--vocab", type=str, required=True, help="path to vocab directory")
parser.add_argument("--sample_file", type=str, required=True, help="beam search output JSONL")
parser.add_argument("--input_file", type=str, required=True, help="original formatted JSONL")
parser.add_argument("--output_ref_file", type=str, required=True, help="output reference path")
parser.add_argument("--output_pred_file", type=str, required=True, help="output prediction path")
parser.add_argument("--ref_unique_file", default=None, type=str, help="reference unique ID file")
parser.add_argument(
    "--ref_type",
    default="e2e",
    choices=["e2e", "webnlg", "dart"],
    help="dataset reference format",
)
parser.add_argument("--ref_num", default=4, type=int, help="number of references")
parser.add_argument("--tokenize", action="store_true", help="tokenize output text")
parser.add_argument("--lower", action="store_true", help="lowercase output text")
parser.add_argument(
    "--filter",
    default="all",
    choices=["all", "seen", "unseen"],
    help="WebNLG category filter",
)


def main():
    args = parser.parse_args()

    print(f"Decoding predictions from {args.sample_file}")
    print(f"Reference type: {args.ref_type}")

    decode_predictions(
        vocab_dir=args.vocab,
        sample_file=args.sample_file,
        input_file=args.input_file,
        output_ref_file=args.output_ref_file,
        output_pred_file=args.output_pred_file,
        ref_type=args.ref_type,
        ref_num=args.ref_num,
        tokenize=args.tokenize,
        lower=args.lower,
        filter_type=args.filter,
        ref_unique_file=args.ref_unique_file,
    )

    print(f"Predictions saved to {args.output_pred_file}")
    print(f"References saved to {args.output_ref_file}")


if __name__ == "__main__":
    main()
