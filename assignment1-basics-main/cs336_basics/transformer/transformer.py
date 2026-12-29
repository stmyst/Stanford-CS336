import torch

from cs336_basics.transformer.rms_norm import RMSNorm
from cs336_basics.transformer.attention import MultiheadSelfAttention
from cs336_basics.transformer.swiglu import SwiGLU
from cs336_basics.transformer.rope import RoPE
from cs336_basics.transformer.embedding import Embedding
from cs336_basics.transformer.linear import Linear


class TransformerLM(torch.nn.Module):
    def __init__(
        self,
        vocab_size: int,
        max_seq_len: int,
        num_layers: int,
        d_model: int,
        num_heads: int,
        d_ff: int,
        theta: float | int,
        device: torch.device | None = None,
        dtype:torch.dtype | None = None,
    ):
        super().__init__()
        self.max_seq_len = max_seq_len
        self.embedding = Embedding(num_embeddings=vocab_size, embedding_dim=d_model, device=device, dtype=dtype)
        self.layers = torch.nn.ModuleList(
            [TransformerBlock(
                d_model=d_model,
                num_heads=num_heads,
                d_ff=d_ff,
                max_seq_len=self.max_seq_len,
                theta=theta,
                device=device,
                dtype=dtype,
            ) for _ in range(num_layers)]
        )
        self.norm = RMSNorm(d_model=d_model, device=device, dtype=dtype)
        self.linear = Linear(in_features=d_model, out_features=vocab_size, device=device, dtype=dtype)


    def forward(self, token_ids: torch.Tensor, token_positions: torch.Tensor | None = None) -> torch.Tensor:
        x = self.embedding(token_ids)

        for layer in self.layers:
            x = layer(x=x, token_positions=token_positions)

        return self.linear(x=self.norm(x))


class TransformerBlock(torch.nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        theta: float | int,
        max_seq_len: int,
        device: torch.device | None = None,
        dtype:torch.dtype | None = None,
    ):
        super().__init__()
        self.norm1 = RMSNorm(d_model=d_model, device=device, dtype=dtype)
        self.norm2 = RMSNorm(d_model=d_model, device=device, dtype=dtype)
        self.rope = RoPE(theta=theta, head_size=d_model // num_heads, max_seq_len=max_seq_len, device=device)
        self.mha = MultiheadSelfAttention(
            d_model=d_model, num_heads=num_heads, rope=self.rope, device=device, dtype=dtype,
        )
        self.ffn = SwiGLU(in_features=d_model, out_features=d_ff, device=device, dtype=dtype)


    def forward(self, x: torch.Tensor, token_positions: torch.Tensor | None = None) -> torch.Tensor:
        x = x + self.mha(x=self.norm1(x), token_positions=token_positions)
        return x + self.ffn(x=self.norm2(x))


