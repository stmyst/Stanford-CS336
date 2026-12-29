import torch

from cs336_basics.transformer.linear import Linear


class SwiGLU(torch.nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        device: torch.device | None = None,
        dtype:torch.dtype | None = None,
    ):
        super().__init__()
        self.up = Linear(in_features=in_features, out_features=out_features, device=device, dtype=dtype)
        self.down = Linear(in_features=out_features, out_features=in_features, device=device, dtype=dtype)
        self.gate = Linear(in_features=in_features, out_features=out_features, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(silu(self.up(x)) * self.gate(x))


def silu(x: torch.Tensor) -> torch.Tensor:
    return x * torch.sigmoid(x)
