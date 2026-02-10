#  ------------------------------------------------------------------------------------------
#  Copyright (c) Microsoft Corporation. All rights reserved.
#  Licensed under the MIT License (MIT). See LICENSE in the repo root for license information.
#  ------------------------------------------------------------------------------------------
"""Distributed training utilities for multi-GPU training with PyTorch DDP."""
import argparse
import os

import torch
import torch.distributed as dist


def add_gpu_params(parser: argparse.ArgumentParser) -> None:
    """Add GPU/distributed training arguments to a parser."""
    parser.add_argument("--platform", default="local", type=str, help="platform (local)")
    parser.add_argument("--local_rank", default=0, type=int, help="local rank")
    parser.add_argument("--rank", default=0, type=int, help="rank")
    parser.add_argument("--device", default=0, type=int, help="device")
    parser.add_argument("--world_size", default=0, type=int, help="world size")
    parser.add_argument("--random_seed", default=10, type=int, help="random seed")


def distributed_opt(args: argparse.Namespace, model, opt, grad_acc: int = 1):
    """Wrap model and optimizer for distributed training.

    Args:
        args: Parsed arguments with platform info.
        model: PyTorch model.
        opt: Optimizer.
        grad_acc: Gradient accumulation steps.

    Returns:
        Tuple of (distributed_model, optimizer).
    """
    if args.platform == "local":
        model = torch.nn.parallel.DistributedDataParallel(
            model,
            device_ids=[args.local_rank],
            output_device=args.local_rank,
            find_unused_parameters=False,
            broadcast_buffers=False,
        )
    return model, opt


def distributed_gather(args: argparse.Namespace, tensor: torch.Tensor) -> torch.Tensor:
    """Gather tensors from all processes."""
    g_y = [torch.zeros_like(tensor) for _ in range(args.world_size)]
    torch.distributed.all_gather(g_y, tensor, async_op=False)
    return torch.stack(g_y)


def distributed_sync(args: argparse.Namespace) -> None:
    """Synchronize all processes."""
    args.dist.barrier()


def parse_gpu(args: argparse.Namespace) -> None:
    """Initialize distributed training environment.

    Sets up NCCL backend and assigns device, rank, and world_size to args.
    """
    torch.manual_seed(args.random_seed)

    dist.init_process_group(backend="nccl")
    local_rank = torch.distributed.get_rank()
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    args.rank = local_rank
    args.device = device
    args.local_rank = local_rank
    args.world_size = torch.distributed.get_world_size()
    args.dist = dist

    print(
        "myrank:", args.rank,
        "local_rank:", args.local_rank,
        "device_count:", torch.cuda.device_count(),
        "world_size:", args.world_size,
    )


def cleanup(args: argparse.Namespace) -> None:
    """Clean up the distributed process group."""
    args.dist.destroy_process_group()
