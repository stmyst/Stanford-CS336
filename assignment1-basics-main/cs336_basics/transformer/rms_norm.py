import torch


class RMSNorm(torch.nn.Module):
    def __init__(
        self,
        d_model: int,
        eps: float = 1e-5,
        device: torch.device | None = None,
        dtype:torch.dtype | None = None
    ) -> None:
        super().__init__()
        self.weights = torch.nn.Parameter(data=torch.ones(d_model, device=device, dtype=dtype))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        in_dtype = x.dtype
        x = x.to(torch.float32)
        rms_x_squared = x.pow(2).mean(dim=-1, keepdim=True) + self.eps
        rms_norm = self.weights * (x / torch.sqrt(rms_x_squared ))
        return rms_norm.to(in_dtype)

    def reset_parameters(self) -> None:
        torch.nn.init.ones_(self.weights)