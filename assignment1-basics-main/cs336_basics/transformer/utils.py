import math
import os
from collections.abc import Iterable
from typing import BinaryIO, IO

import numpy as np
import torch


def data_loading(
    x: np.ndarray,  batch_size: int, context_length: int, device: torch.device | None,
) -> tuple[torch.Tensor, torch.Tensor]:

    max_start_idx = len(x) - context_length
    start_indices = np.random.randint(low=0, high=max_start_idx, size=batch_size)
    inputs = np.empty((batch_size, context_length), dtype=np.int16)
    targets = np.empty((batch_size, context_length), dtype=np.int16)
    for batch, start_idx in enumerate(start_indices):
        inputs[batch] = x[start_idx:start_idx + context_length]
        targets[batch] = x[start_idx + 1:start_idx + context_length + 1]
    return torch.from_numpy(inputs).long().to(device), torch.from_numpy(targets).long().to(device)


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    iteration: int,
    out: str | os.PathLike | BinaryIO | IO[bytes],
) -> None:

    checkpoint = {
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'iteration': iteration
    }
    torch.save(checkpoint, out)


def load_checkpoint(
    src: str | os.PathLike | BinaryIO | IO[bytes],
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
) -> int:

    checkpoint = torch.load(src,  weights_only=True)

    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

    return checkpoint['iteration']


def gradient_clipping(
    parameters: Iterable[torch.nn.Parameter],
    max_l2_norm: float | int,
    eps: float | int = 1e-6,
) -> None:

    total_norm = 0.0
    for parameter in parameters:
        if parameter.grad is not None:
            param_norm = parameter.grad.data.norm(2)
            total_norm += param_norm.item() ** 2
    total_norm = total_norm ** 0.5

    if total_norm > max_l2_norm:
        scale = max_l2_norm / (total_norm + eps)
        for parameter in parameters:
            if parameter.grad is not None:
                parameter.grad.mul_(scale)


def learning_rate_schedule(
    iteration: int,
    lr_max: float | int,
    lr_min: float | int,
    warmup_iters: int,
    cosine_cycle_iters: int,
) -> float | int:

    if cosine_cycle_iters - warmup_iters == 0:
        raise ValueError('cosine_cycle_iters == warmup_iters')

    if iteration < warmup_iters:
        return lr_max * iteration / warmup_iters
    elif warmup_iters <= iteration <= cosine_cycle_iters:
        progress = (iteration - warmup_iters) / (cosine_cycle_iters - warmup_iters)
        return lr_min + 0.5 * (1 + math.cos(math.pi *  progress)) * (lr_max - lr_min)
    return lr_min


def cross_entropy(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    batch_size, vocab_size = logits.shape

    logits -= torch.max(logits, dim=-1, keepdim=True).values
    target_logits = logits[torch.arange(batch_size), targets]
    log_sum_exp = torch.log(torch.sum(torch.exp(logits), dim=1))
    return torch.mean(log_sum_exp - target_logits)


def perplexity(losses: torch.Tensor) -> torch.Tensor:
    return torch.exp(losses)


def softmax(in_features: torch.Tensor, dim: int) -> torch.Tensor:
    in_features -= torch.max(in_features, dim=dim, keepdim=True).values
    exponents = torch.exp(in_features)
    return exponents / torch.sum(exponents, dim=dim, keepdim=True)