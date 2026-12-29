import einx
import torch


class Linear(torch.nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        self.weights = torch.nn.Parameter(
            data=torch.empty((out_features, in_features), device=device, dtype=dtype)
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        in_features, out_features = self.weights.shape
        std = (2 / (in_features + out_features)) ** 0.5
        torch.nn.init.trunc_normal_(self.weights, mean=0.0, std=std, a=-3 * std, b=3 * std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return einx.dot(
            'd_out d_in,  ... d_in -> ... d_out',
            self.weights, x,
        )


if __name__ == '__main__':
    # in_features == seq_len

    torch.manual_seed(0)
    input_data = {'batch_size': 2, 'in_features': 12, 'emb_size': 4, 'out_features': 2}

    W = Linear(
        in_features=input_data['in_features'],
        out_features=input_data['out_features'],
    )
    X = torch.randn(
        input_data['batch_size'],
        input_data['emb_size'],
        input_data['in_features'],
    )
    print(W.weights)
    print(W(X))