from dataclasses import dataclass, field
from typing import Tuple

import torch


@dataclass
class ModelConfig:
    vocab_size: int = 10000
    max_seq_len: int = 256
    num_layers: int = 4
    d_model: int = 512
    num_heads: int = 16
    d_ff: int = 1344
    theta: int = 10000
    device: torch.device | None = torch.device('cuda')
    dtype: torch.dtype | None = None


@dataclass
class OptimizerConfig:
    lr: float | int = 1e-3
    betas: Tuple[float | int, float | int] = (0.9, 0.999)
    eps: float | int  = 1e-8
    weight_decay: float | int = 0.01


@dataclass
class TrainConfig:
    folder: str = r''
    vocab_filepath=rf'{folder}\TinyStoriesV2-GPT4-train_vocab.pkl'
    merges_filepath= rf'{folder}\TinyStoriesV2-GPT4-train_merges.pkl'
    path_to_train_data: str =  rf'{folder}\TinyStoriesV2-GPT4-train.bin'
    path_to_eval_data: str = rf'{folder}\TinyStoriesV2-GPT4-valid.bin'
    path_to_save_model: str = rf'{folder}\TSmodel'
    num_train_iter: int = 3000
    num_val_iter: int = 200
    eval_every_multiplier: int = 10
    batch_size: int = 64
    max_l2_norm: float | int = 1.5
    lr_max: float | int = 3e-3
    lr_min: float | int = 1e-5
    warmup_iters: int = 800


@dataclass
class Config:
    model_config: ModelConfig = field(default_factory=ModelConfig)
    optimizer_config: OptimizerConfig = field(default_factory=OptimizerConfig)
    train_config: TrainConfig = field(default_factory=TrainConfig)

