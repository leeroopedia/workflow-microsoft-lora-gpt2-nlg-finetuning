#  ------------------------------------------------------------------------------------------
#  Copyright (c) Microsoft Corporation. All rights reserved.
#  Licensed under the MIT License (MIT). See LICENSE in the repo root for license information.
#  ------------------------------------------------------------------------------------------
"""AdamW optimizer and learning rate schedulers for GPT-2 fine-tuning."""
import argparse
import math
from typing import Dict, List, Optional, Tuple

import torch
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR, _LRScheduler


def add_optimizer_params(parser: argparse.ArgumentParser) -> None:
    """Add optimizer-related arguments to an argument parser."""
    parser.add_argument("--lr", default=0.00001, type=float, help="learning rate")
    parser.add_argument("--weight_decay", default=0.01, type=float, help="weight decay rate")
    parser.add_argument("--correct_bias", action="store_true", help="correct adam bias term")
    parser.add_argument("--adam_epislon", default=1e-6, type=float, help="adam epsilon")
    parser.add_argument("--no_decay_bias", action="store_true", help="no weight decay on bias")
    parser.add_argument("--adam_beta1", default=0.9, type=float, help="adam beta1 term")
    parser.add_argument("--adam_beta2", default=0.98, type=float, help="adam beta2 term")
    parser.add_argument(
        "--scheduler",
        default="linear",
        type=str,
        choices=["cosine", "inv_sqrt", "dev_perf", "constant", "linear", "cycle"],
        help="lr scheduler to use",
    )
    parser.add_argument("--max_step", type=int, default=None, help="upper step limit")
    parser.add_argument("--max_epoch", type=int, default=None, help="max epoch of training")
    parser.add_argument("--warmup_step", type=int, default=0, help="warmup steps")
    parser.add_argument("--i_steps", type=str, default="0", help="interval_steps")
    parser.add_argument("--i_lrs", type=str, default="0.00025", help="interval_lrs")


class AdamW(Optimizer):
    """Implements AdamW optimizer with weight decay fix.

    Args:
        params: Iterable of parameters to optimize.
        lr: Learning rate. Defaults to 1e-3.
        betas: Adam beta parameters. Defaults to (0.9, 0.98).
        eps: Adam epsilon. Defaults to 1e-6.
        weight_decay: Weight decay coefficient. Defaults to 0.0.
        correct_bias: Whether to correct bias terms. Defaults to True.
    """

    def __init__(
        self,
        params,
        lr: float = 1e-3,
        betas: Tuple[float, float] = (0.9, 0.98),
        eps: float = 1e-6,
        weight_decay: float = 0.0,
        correct_bias: bool = True,
    ):
        defaults = dict(
            lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, correct_bias=correct_bias
        )
        super().__init__(params, defaults)

    def step(self, closure=None):
        loss = None
        if closure is not None:
            loss = closure()

        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad.data
                if grad.is_sparse:
                    raise RuntimeError("AdamW does not support sparse gradients")

                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p.data)
                    state["exp_avg_sq"] = torch.zeros_like(p.data)

                exp_avg, exp_avg_sq = state["exp_avg"], state["exp_avg_sq"]
                beta1, beta2 = group["betas"]
                state["step"] += 1

                exp_avg.mul_(beta1).add_(grad, alpha=1.0 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
                denom = exp_avg_sq.sqrt().add_(group["eps"])

                step_size = group["lr"]
                if "correct_bias" in group and group["correct_bias"]:
                    bias_correction1 = 1.0 - beta1 ** state["step"]
                    bias_correction2 = 1.0 - beta2 ** state["step"]
                    step_size = step_size * math.sqrt(bias_correction2) / bias_correction1

                p.data.addcdiv_(-step_size, exp_avg, denom)

                if group["weight_decay"] > 0.0:
                    p.data.add_(p.data, alpha=-group["lr"] * group["weight_decay"])

        return loss


class CosineAnnealingWarmupRestarts(_LRScheduler):
    """Cosine annealing scheduler with warmup."""

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        max_lr: float = 0.1,
        min_lr: float = 0.0,
        warmup_steps: int = 0,
        max_steps: int = 1,
        alpha: float = 0.0,
        last_epoch: int = -1,
    ):
        self.max_lr = max_lr
        self.min_lr = min_lr
        self.warmup_steps = warmup_steps
        self.alpha = alpha
        self.max_steps = max_steps
        super().__init__(optimizer, last_epoch)
        self.init_lr()

    def init_lr(self):
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = self.min_lr

    def get_lr(self):
        if self.last_epoch < self.warmup_steps:
            return self.max_lr * self.last_epoch / self.warmup_steps
        else:
            _step = min(self.last_epoch, self.max_steps)
            cosine_decay = 0.5 * (1 + math.cos(math.pi * _step / self.max_steps))
            decayed = (1 - self.alpha) * cosine_decay + self.alpha
            return self.max_lr * decayed

    def step(self, epoch=None):
        if epoch is None:
            epoch = self.last_epoch + 1
        self.last_epoch = math.floor(epoch)
        _lr = self.get_lr()
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = _lr


class CyclicScheduler(_LRScheduler):
    """Cyclic learning rate scheduler with piecewise linear interpolation."""

    def __init__(self, optimizer, interval_steps=None, interval_lrs=None, last_epoch=-1):
        self.optimizer = optimizer
        self.interval_steps = interval_steps or []
        self.interval_lrs = interval_lrs or []
        self.last_epoch = last_epoch
        super().__init__(optimizer, last_epoch)
        self.init_lr()

    def init_lr(self):
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = self.interval_lrs[0]

    def get_lr(self):
        for _i in range(len(self.interval_steps) - 1):
            if self.interval_steps[_i] <= self.last_epoch < self.interval_steps[_i + 1]:
                _alpha = (self.last_epoch - self.interval_steps[_i]) / (
                    self.interval_steps[_i + 1] - self.interval_steps[_i] + 1e-6
                )
                _alpha = max(0, min(1, _alpha))
                return _alpha * self.interval_lrs[_i + 1] + (1.0 - _alpha) * self.interval_lrs[_i]
        return self.interval_lrs[-1]

    def step(self, epoch=None):
        if epoch is None:
            epoch = self.last_epoch + 1
        self.last_epoch = math.floor(epoch)
        _lr = self.get_lr()
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = _lr


def get_linear_schedule_with_warmup(
    optimizer: Optimizer, num_warmup_steps: int, num_training_steps: int, last_epoch: int = -1
) -> LambdaLR:
    """Linear warmup then linear decay schedule."""

    def lr_lambda(current_step):
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        return max(
            0.0,
            float(num_training_steps - current_step)
            / float(max(1, num_training_steps - num_warmup_steps)),
        )

    return LambdaLR(optimizer, lr_lambda, last_epoch)


def get_constant_schedule_with_warmup(
    optimizer: Optimizer, num_warmup_steps: int, num_training_steps: int, last_epoch: int = -1
) -> LambdaLR:
    """Linear warmup then constant schedule."""

    def lr_lambda(current_step):
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        return 1.0

    return LambdaLR(optimizer, lr_lambda, last_epoch)


def create_grouped_parameters(model: torch.nn.Module, no_decay_bias: bool) -> List[Dict]:
    """Create parameter groups with optional bias weight decay exclusion."""
    if not no_decay_bias:
        return [{"params": [p for n, p in model.named_parameters()]}]
    else:
        no_decay = ["bias", "layer_norm.weight"]
        return [
            {
                "params": [
                    p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)
                ],
            },
            {
                "params": [
                    p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)
                ],
                "weight_decay": 0.0,
            },
        ]


def create_adam_optimizer_from_args(
    model: torch.nn.Module, args: argparse.Namespace, grouped_parameters: Optional[List] = None
) -> AdamW:
    """Create an AdamW optimizer from parsed command-line arguments."""
    if grouped_parameters is None:
        grouped_parameters = create_grouped_parameters(model, args.no_decay_bias)

    return AdamW(
        grouped_parameters,
        lr=args.lr,
        betas=(args.adam_beta1, args.adam_beta2),
        eps=args.adam_epislon,
        weight_decay=args.weight_decay,
        correct_bias=args.correct_bias,
    )


def create_optimizer_scheduler(optimizer: Optimizer, args: argparse.Namespace):
    """Create a learning rate scheduler based on args.scheduler."""
    if args.scheduler == "cosine":
        return CosineAnnealingWarmupRestarts(
            optimizer,
            max_lr=args.lr,
            min_lr=0.0,
            warmup_steps=args.warmup_step,
            max_steps=args.max_step,
            alpha=0,
        )
    elif args.scheduler == "linear":
        return get_linear_schedule_with_warmup(optimizer, args.warmup_step, args.max_step)
    elif args.scheduler == "cycle":
        if args.i_steps is not None:
            args.i_steps = [int(_i) for _i in args.i_steps.split(",")]
            args.i_lrs = [float(_i) for _i in args.i_lrs.split(",")]
        args.max_step = args.i_steps[-1]
        return CyclicScheduler(optimizer, interval_steps=args.i_steps, interval_lrs=args.i_lrs)
    elif args.scheduler == "constant":
        return get_constant_schedule_with_warmup(optimizer, args.warmup_step, args.max_step)
    else:
        return None
