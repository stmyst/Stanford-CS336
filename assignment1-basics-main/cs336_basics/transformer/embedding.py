import torch


class Embedding(torch.nn.Module):
    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        device: torch.device | None = None,
        dtype:torch.dtype | None = None
    ) -> None:
        super().__init__()
        self.weights = torch.nn.Parameter(
            data=torch.empty((num_embeddings, embedding_dim), device=device, dtype=dtype),
        )
        self.reset_parameters()

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        if token_ids.dtype != torch.long:
            token_ids = token_ids.long()
        return self.weights[token_ids]

    def reset_parameters(self) -> None:
        std = 1.0
        torch.nn.init.trunc_normal_(self.weights, mean=0.0, std=std, a=-3*std, b=3*std)


if __name__ == '__main__':
    E = Embedding(
        num_embeddings=5,
        embedding_dim=4,
    )
    print(E.weights)
    print(E(torch.tensor([0, 2, 4])))