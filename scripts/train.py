#!/usr/bin/env python3
"""
Train GPT-2 with LoRA on NLG datasets.

Fine-tunes a GPT-2 model using Low-Rank Adaptation (LoRA) on the attention
layers. Only LoRA parameters are trained, resulting in ~0.35M trainable
parameters compared to 354M for full fine-tuning.

Usage:
    # Single GPU
    python -m torch.distributed.launch --nproc_per_node=1 scripts/train.py \
        --train_data ./data/e2e/train.jsonl \
        --valid_data ./data/e2e/valid.jsonl \
        --model_card gpt2.md \
        --init_checkpoint ./pretrained_checkpoints/gpt2-medium-pytorch_model.bin \
        --platform local \
        --lora_dim 4 --lora_alpha 32 --lora_dropout 0.1 \
        --lr 0.0002 --warmup_step 500 --max_epoch 5 \
        --train_batch_size 8 --seq_len 512 \
        --label_smooth 0.1 --work_dir ./trained_models/GPT2_M/e2e

    # See all options
    python scripts/train.py --help
"""
import argparse
import itertools
import math
import os
import random
import sys
import time

import torch
from torch.utils.data import DataLoader

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import loralib as lora

from src.data.dataset import FT_Dataset
from src.models.gpt2 import GPT2Config, GPT2LMModel
from src.training.distributed import (
    add_gpu_params,
    cleanup,
    distributed_opt,
    distributed_sync,
    parse_gpu,
)
from src.training.optimizer import (
    add_optimizer_params,
    create_adam_optimizer_from_args,
    create_optimizer_scheduler,
)
from src.utils.exp_utils import create_exp_dir

parser = argparse.ArgumentParser(description="GPT-2 LoRA Fine-tuning for NLG")

add_gpu_params(parser)
add_optimizer_params(parser)

parser.add_argument("--train_data", required=True, help="path to training data (encoded JSONL)")
parser.add_argument("--valid_data", required=True, help="path to validation data (encoded JSONL)")
parser.add_argument("--train_batch_size", type=int, default=8, help="training batch size")
parser.add_argument("--valid_batch_size", type=int, default=4, help="validation batch size")
parser.add_argument("--grad_acc", type=int, default=1, help="gradient accumulation steps")
parser.add_argument("--clip", type=float, default=0.0, help="gradient clip (0=disabled)")
parser.add_argument("--seq_len", type=int, default=512, help="max sequence length")
parser.add_argument(
    "--model_card",
    default="gpt2.md",
    choices=["gpt2.sm", "gpt2.md", "gpt2.lg"],
    help="model size preset",
)
parser.add_argument("--init_checkpoint", default=None, help="pretrained checkpoint path")
parser.add_argument("--fp16", action="store_true", help="train with fp16 (requires apex)")
parser.add_argument("--log_interval", type=int, default=100, help="log interval (steps)")
parser.add_argument("--eval_interval", type=int, default=2000, help="eval interval (steps)")
parser.add_argument("--save_interval", type=int, default=500, help="save interval (steps)")
parser.add_argument(
    "--work_dir",
    type=str,
    default=os.getenv("PT_OUTPUT_DIR", "trained_models"),
    help="output directory",
)
parser.add_argument("--lora_dim", type=int, default=0, help="LoRA rank (0=disabled)")
parser.add_argument("--lora_alpha", type=int, default=128, help="LoRA scaling alpha")
parser.add_argument("--lora_dropout", default=0.0, type=float, help="LoRA dropout")
parser.add_argument(
    "--obj",
    default="clm",
    choices=["jlm", "clm"],
    help="training objective (clm=causal LM, jlm=joint LM)",
)
parser.add_argument("--label_smooth", default=0.0, type=float, help="label smoothing")
parser.add_argument("--eval_epoch", type=int, default=1, help="eval per number of epochs")


class AverageMeter:
    """Computes and stores the running average."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def optimizer_step(_loss, _optimizer, _model, _schedule, args, is_update=True):
    """Perform a single optimizer step with optional gradient clipping."""
    _loss.backward()

    if is_update:
        if args.clip > 0:
            torch.nn.utils.clip_grad_norm_(_model.parameters(), args.clip)
        _optimizer.step()
        _optimizer.zero_grad()

    if _schedule is not None:
        _schedule.step()


def evaluate(model, valid_loader, args):
    """Evaluate model on validation set, returning loss and perplexity."""
    model.eval()
    avg_lm_loss = AverageMeter()

    with torch.no_grad():
        for idx, data in enumerate(valid_loader):
            _input = data["input"].to(args.device)
            _target = data["target"].to(args.device)
            _msk = data["mask"].to(args.device)

            _lm_logits, _loss = model(_input, lm_labels=_target, lm_mask=_msk)
            loss = _loss.mean()
            avg_lm_loss.update(loss.item())

            if idx % 100 == 0:
                print("eval samples:", idx, "loss:", loss.float())

        print("average loss", avg_lm_loss.avg)
    return avg_lm_loss.avg, math.exp(avg_lm_loss.avg)


def train_validate(model, optimizer, scheduler, train_loader, valid_loader, args, train_step=0, epoch=0):
    """Run one epoch of training with periodic validation and checkpointing."""
    model.train()
    avg_lm_loss = AverageMeter()
    print("start to train the model................", epoch)
    log_start_time = time.time()
    best_val_ppl = None

    train_loader.sampler.set_epoch(epoch)

    for idx, data in enumerate(train_loader):
        _input = data["input"].to(args.device)
        _target = data["target"].to(args.device)
        _msk = data["mask"].to(args.device)

        _lm_logits, _lm_loss = model(
            _input, lm_labels=_target, lm_mask=_msk, label_smooth=args.label_smooth
        )

        _lm_loss = _lm_loss.mean()
        train_step += 1
        is_update = train_step % args.grad_acc == 0
        avg_lm_loss.update(_lm_loss.item())
        optimizer_step(
            _lm_loss / args.grad_acc, optimizer, model, scheduler, args, is_update=is_update
        )

        if train_step % args.log_interval == 0:
            elapsed = time.time() - log_start_time
            lr = optimizer.param_groups[0]["lr"]
            log_str = (
                f"| epoch {epoch:3d} step {train_step:>8d} | {idx + 1:>6d} batches | "
                f"lr {lr:.3g} | ms/batch {elapsed * 1000 / args.log_interval:5.2f} | "
                f"loss {avg_lm_loss.val:5.2f} | avg loss {avg_lm_loss.avg:5.2f} | "
                f"ppl {math.exp(avg_lm_loss.avg):5.2f}"
            )
            if args.rank == 0:
                print(log_str)
            log_start_time = time.time()
            avg_lm_loss.reset()

        if train_step % args.save_interval == 0:
            if args.rank == 0:
                model_path = os.path.join(args.work_dir, f"model.{train_step}.pt")
                print("saving checkpoint", model_path)
                torch.save({"model_state_dict": lora.lora_state_dict(model)}, model_path)
            distributed_sync(args)

        if train_step % args.eval_interval == 0:
            eval_start_time = time.time()
            valid_loss, valid_ppl = evaluate(model, valid_loader, args)

            if best_val_ppl is None or valid_ppl < best_val_ppl:
                best_val_ppl = valid_ppl

            log_str = (
                f"| Eval {train_step // args.eval_interval:3d} at step {train_step:>8d} | "
                f"time: {time.time() - eval_start_time:5.2f}s | valid loss {valid_loss:5.2f} | "
                f"valid ppl {valid_ppl:5.2f} | best ppl {best_val_ppl:5.2f} "
            )

            if args.rank == 0:
                print("-" * 100)
                print(log_str)
                print("-" * 100)

            model.train()
            distributed_sync(args)

        if train_step == args.max_step:
            break

    if args.rank == 0:
        model_path = os.path.join(args.work_dir, f"model.{train_step}.pt")
        print("saving checkpoint", model_path)
        torch.save({"model_state_dict": model.state_dict()}, model_path)
    distributed_sync(args)
    return train_step


def main():
    args = parser.parse_args()
    parse_gpu(args)

    if args.rank == 0:
        print("=" * 100)
        for k, v in args.__dict__.items():
            print(f"        - {k} : {v}")
        print("=" * 100)

    torch.manual_seed(args.random_seed)
    random.seed(args.random_seed)

    if args.rank == 0:
        args.logging = create_exp_dir(args.work_dir)

    train_data = FT_Dataset(
        args.train_data, args.train_batch_size, args.seq_len, joint_lm=args.obj == "jlm"
    )
    valid_data = FT_Dataset(args.valid_data, args.valid_batch_size, args.seq_len)

    train_loader = DataLoader(
        train_data,
        batch_size=args.train_batch_size,
        num_workers=0,
        shuffle=False,
        pin_memory=False,
        drop_last=True,
        sampler=torch.utils.data.distributed.DistributedSampler(train_data, seed=args.random_seed),
    )
    valid_loader = DataLoader(
        valid_data,
        batch_size=args.valid_batch_size,
        num_workers=0,
        shuffle=False,
        pin_memory=False,
        drop_last=False,
        sampler=torch.utils.data.distributed.DistributedSampler(valid_data, seed=args.random_seed),
    )

    if args.model_card == "gpt2.sm":
        config = GPT2Config(
            n_embd=768, n_layer=12, n_head=12,
            lora_attn_dim=args.lora_dim, lora_attn_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
        )
    elif args.model_card == "gpt2.md":
        config = GPT2Config(
            n_embd=1024, n_layer=24, n_head=16,
            lora_attn_dim=args.lora_dim, lora_attn_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
        )
    elif args.model_card == "gpt2.lg":
        config = GPT2Config(
            n_embd=1280, n_layer=36, n_head=20,
            lora_attn_dim=args.lora_dim, lora_attn_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
        )

    lm_net = GPT2LMModel(config)
    if args.init_checkpoint is not None:
        print("loading model pretrained weight.")
        lm_net.load_weight(torch.load(args.init_checkpoint))

    lm_net = lm_net.cuda()

    if args.lora_dim > 0:
        lora.mark_only_lora_as_trainable(lm_net)
    optimizer = create_adam_optimizer_from_args(lm_net, args)

    if args.max_step is None:
        args.max_step = (args.max_epoch * train_data.num_batches + args.world_size - 1) // args.world_size
        print("set max_step:", args.max_step)

    scheduler = create_optimizer_scheduler(optimizer, args)
    lm_net, optimizer = distributed_opt(args, lm_net, optimizer, grad_acc=args.grad_acc)

    try:
        train_step = 0
        for epoch in itertools.count(start=1):
            train_step = train_validate(
                lm_net, optimizer, scheduler, train_loader, valid_loader, args,
                train_step=train_step, epoch=epoch,
            )
            if train_step >= args.max_step or (args.max_epoch is not None and epoch >= args.max_epoch):
                if args.rank == 0:
                    print("-" * 100)
                    print("End of training")
                break
    except KeyboardInterrupt:
        if args.rank == 0:
            print("-" * 100)
            print("Exiting from training early")

    distributed_sync(args)
    print("cleanup dist ...")
    cleanup(args)


if __name__ == "__main__":
    main()
