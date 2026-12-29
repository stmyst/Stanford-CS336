import random
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from clearml import Logger
from tqdm import trange

from cs336_basics.pipeline.config import Config
from cs336_basics.transformer.adamw import AdamW
from cs336_basics.transformer.transformer import TransformerLM
from cs336_basics.transformer.utils import (
    data_loading,
    cross_entropy,
    gradient_clipping,
    learning_rate_schedule,
    load_checkpoint,
    save_checkpoint,
)


@dataclass
class TrainResult:
    model: TransformerLM
    optimizer: AdamW
    train_losses: list[float | int]
    eval_losses: list[float | int]
    iteration: int


def train(config: Config, save: bool, load: bool, logger: Logger | None) -> TrainResult:
    if logger is not None:
        logger.report_text(f'loaded model config: {config.model_config}')
        logger.report_text(f'loaded optimizer config: {config.optimizer_config}')
        logger.report_text(f'loaded train config: {config.train_config}')

    model = TransformerLM(
        vocab_size=config.model_config.vocab_size,
        max_seq_len=config.model_config.max_seq_len,
        num_layers=config.model_config.num_layers,
        d_model=config.model_config.d_model,
        num_heads=config.model_config.num_heads,
        d_ff=config.model_config.d_ff,
        theta=config.model_config.theta,
        device=config.model_config.device,
        dtype=config.model_config.dtype,
    )
    optimizer = AdamW(
        params=list(model.parameters()),
        lr=config.optimizer_config.lr,
        betas=config.optimizer_config.betas,
        eps=config.optimizer_config.eps,
        weight_decay=config.optimizer_config.weight_decay,
    )

    train_data = np.memmap(
        filename=config.train_config.path_to_train_data, dtype=np.uint16, mode='r+',
    )
    eval_data = np.memmap(
        filename=config.train_config.path_to_eval_data, dtype=np.uint16, mode='r+',
    )
    eval_every = config.train_config.num_train_iter // config.train_config.eval_every_multiplier

    train_losses = []
    eval_losses = []
    if load:
        start_it = load_checkpoint(src=config.train_config.path_to_save_model, model=model, optimizer=optimizer)
    else:
        start_it = 1

    last_it = start_it + config.train_config.num_train_iter
    pbar = trange(start_it, last_it, desc='Training')

    model.train()
    for iteration in pbar:
        lr = learning_rate_schedule(
            iteration=iteration,
            lr_max=config.train_config.lr_max,
            lr_min=config.train_config.lr_min,
            warmup_iters=config.train_config.warmup_iters,
            cosine_cycle_iters=config.train_config.num_train_iter - config.train_config.warmup_iters,
        )
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr
        optimizer.zero_grad()

        train_loss = _forward(data=train_data, model=model, config=config)
        if logger is not None:
            logger.report_scalar(title="CE", series="Train", iteration=iteration, value=train_loss.item())
            logger.report_scalar(title="LR", series="Train", iteration=iteration, value=lr)
            logger.report_scalar(
                title="GPU MEM", series="Train", iteration=iteration, value=torch.cuda.max_memory_allocated() / 1024**3,
            )

        train_losses.append(train_loss.item())
        train_loss.backward()
        gradient_clipping(model.parameters(), max_l2_norm=config.train_config.max_l2_norm)
        optimizer.step()
        pbar.set_postfix(train_loss=train_loss.item())

        if iteration % 50 == 0:
            grads_stats = monitor_grads(model)
            for name, stats in grads_stats.items():
                if logger is not None:
                    logger.report_scalar(title=name, series="Train", iteration=iteration, value=stats)

        if iteration % eval_every == 0:
            mean_train_losses = np.array(train_losses[-eval_every:]).mean()
            pbar.write(f'iteration = {iteration}, train loss mean = {mean_train_losses}')
            model.eval()
            with torch.no_grad():
                for _ in range(config.train_config.num_val_iter):
                    eval_loss = _forward(data=eval_data, model=model, config=config)
                    eval_losses.append(eval_loss.item())
                    pbar.set_postfix(eval_loss=eval_loss.item())
            mean_losses = np.array(eval_losses[-config.train_config.num_val_iter:]).mean()
            pbar.write(f'eval loss mean = {mean_losses}')

            if logger is not None:
                logger.report_scalar(title="CE", series="Test", iteration=iteration, value=mean_losses)
            model.train()

    if save:
        save_checkpoint(
            model=model,
            optimizer=optimizer,
            iteration=start_it+config.train_config.num_train_iter,
            out=config.train_config.path_to_save_model,
        )
        print('model saved:', config.train_config.path_to_save_model)
    return TrainResult(
        model=model,
        optimizer=optimizer,
        train_losses=train_losses,
        eval_losses=eval_losses,
        iteration=last_it,
    )


def _forward(data: np.memmap[tuple, Any], model: torch.nn.Module, config: Config) -> torch.Tensor:
    inputs, targets = data_loading(
        x=data,
        batch_size=config.train_config.batch_size,
        context_length=config.model_config.max_seq_len,
        device=config.model_config.device,
    )
    logits = model(inputs)
    logits_flat = logits.view(-1, logits.size(-1))
    targets_flat = targets.view(-1)
    return cross_entropy(logits_flat, targets_flat)


def seed_everything(seed: int = 0) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_params(model: torch.nn.Module) -> None:
    total_params = sum(p.numel() for p in model.parameters()) / 1e9
    print(f'Model initialized with {total_params} B parameters')


def monitor_grads(model: TransformerLM) -> dict:
    stats = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.grad is not None:
            g = param.grad.detach().float()
            stats[name] = g.norm(2).item()
    return stats
