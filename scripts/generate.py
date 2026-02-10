#!/usr/bin/env python3
"""
Generate text from a fine-tuned GPT-2 + LoRA model using beam search.

Usage:
    python -m torch.distributed.launch --nproc_per_node=1 scripts/generate.py \
        --data ./data/e2e/test.jsonl \
        --model_card gpt2.md \
        --init_checkpoint ./trained_models/GPT2_M/e2e/model.26289.pt \
        --platform local \
        --lora_dim 4 --lora_alpha 32 \
        --beam 10 --length_penalty 0.8 \
        --no_repeat_ngram_size 4 --eos_token_id 628 \
        --eval_len 64 \
        --work_dir ./trained_models/GPT2_M/e2e \
        --output_file predict.jsonl

    python scripts/generate.py --help
"""
import argparse
import os
import sys

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.data.dataset import FT_Dataset
from src.generation.beam_search import beam_search
from src.models.gpt2 import GPT2Config, GPT2LMModel
from src.training.distributed import (
    add_gpu_params,
    cleanup,
    distributed_sync,
    parse_gpu,
)
from src.utils.exp_utils import create_exp_dir

parser = argparse.ArgumentParser(description="GPT-2 LoRA Beam Search Generation")

add_gpu_params(parser)

parser.add_argument("--data", type=str, required=True, help="path to test data (encoded JSONL)")
parser.add_argument("--batch_size", type=int, default=1, help="batch size")
parser.add_argument("--seq_len", type=int, default=512, help="max sequence length")
parser.add_argument("--eval_len", type=int, default=256, help="max generation length")
parser.add_argument("--min_length", type=int, default=0, help="minimum generation length")
parser.add_argument(
    "--model_card",
    default="gpt2.md",
    choices=["gpt2.sm", "gpt2.md", "gpt2.lg"],
    help="model size preset",
)
parser.add_argument("--init_checkpoint", default=None, type=str, help="model checkpoint path")
parser.add_argument("--lora_dim", type=int, default=0, help="LoRA rank")
parser.add_argument("--lora_alpha", type=int, default=128, help="LoRA alpha")
parser.add_argument(
    "--work_dir",
    type=str,
    default=os.getenv("PT_OUTPUT_DIR", "trained_models"),
    help="output directory",
)
parser.add_argument("--beam", type=int, default=1, help="beam search width")
parser.add_argument("--length_penalty", type=float, default=1.0, help="length penalty")
parser.add_argument("--no_repeat_ngram_size", type=int, default=4, help="n-gram repetition blocking")
parser.add_argument("--repetition_penalty", type=float, default=1.0, help="repetition penalty")
parser.add_argument(
    "--eos_token_id",
    action="append",
    type=int,
    default=[50256],
    help="EOS token ID(s)",
)
parser.add_argument("--output_file", type=str, default="beam_prediction.jsonl", help="output filename")


def main():
    args = parser.parse_args()
    parse_gpu(args)

    if args.rank == 0:
        print("=" * 100)
        for k, v in args.__dict__.items():
            print(f"        - {k} : {v}")
        print("=" * 100)

    if args.rank == 0:
        args.logging = create_exp_dir(args.work_dir)

    valid_data = FT_Dataset(args.data, args.batch_size, args.seq_len, args.eval_len)
    valid_sampler = torch.utils.data.distributed.DistributedSampler(valid_data)
    valid_loader = DataLoader(
        valid_data,
        batch_size=args.batch_size,
        num_workers=0,
        shuffle=False,
        pin_memory=False,
        drop_last=False,
        sampler=valid_sampler,
    )

    if args.model_card == "gpt2.sm":
        config = GPT2Config(
            n_embd=768, n_layer=12, n_head=12,
            lora_attn_dim=args.lora_dim, lora_attn_alpha=args.lora_alpha,
        )
    elif args.model_card == "gpt2.md":
        config = GPT2Config(
            n_embd=1024, n_layer=24, n_head=16,
            lora_attn_dim=args.lora_dim, lora_attn_alpha=args.lora_alpha,
        )
    elif args.model_card == "gpt2.lg":
        config = GPT2Config(
            n_embd=1280, n_layer=36, n_head=20,
            lora_attn_dim=args.lora_dim, lora_attn_alpha=args.lora_alpha,
        )

    lm_net = GPT2LMModel(config)
    if args.init_checkpoint is not None:
        print("loading model pretrained weight.")
        cp = torch.load(args.init_checkpoint, map_location=torch.device("cpu"))
        lm_net.load_weight(cp)
    lm_net = lm_net.cuda()

    print("model sampling ...")
    beam_search(lm_net, valid_loader, args)
    distributed_sync(args)
    print("cleanup dist ...")
    cleanup(args)


if __name__ == "__main__":
    main()
