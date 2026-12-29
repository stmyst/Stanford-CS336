import einx
import torch
from torch import Tensor

from cs336_basics.transformer.linear import Linear
from cs336_basics.transformer.rope import RoPE
from cs336_basics.transformer.utils import softmax


class MultiheadSelfAttention(torch.nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        rope: RoPE | None = None,
        device: torch.device | None = None,
        dtype:torch.dtype | None = None,
    ):
        super().__init__()
        self.w_q = Linear(in_features=d_model, out_features=d_model, device=device, dtype=dtype)
        self.w_k = Linear(in_features=d_model, out_features=d_model, device=device, dtype=dtype)
        self.w_v = Linear(in_features=d_model, out_features=d_model, device=device, dtype=dtype)
        self.w_o = Linear(in_features=d_model, out_features=d_model, device=device, dtype=dtype)
        self.num_heads = num_heads
        self.rope = rope

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor | None = None) -> torch.Tensor:
        seq_len = x.shape[1]

        q_proj = self._split_heads(proj_mtx=self.w_q(x))
        k_proj = self._split_heads(proj_mtx=self.w_k(x))
        v_proj = self._split_heads(proj_mtx=self.w_v(x))

        if self.rope is not None:
            q_proj = self.rope(x=q_proj, token_positions=token_positions)
            k_proj = self.rope(x=k_proj, token_positions=token_positions)

        mask = torch.tril(
            input=torch.ones(size=(seq_len, seq_len), device=x.device)
        ).unsqueeze(0).unsqueeze(0)

        attn_output = einx.id(
            "batch_size num_heads seq_len head_size -> batch_size seq_len (num_heads head_size)",
            scaled_dot_product_attention(q_proj=q_proj, k_proj=k_proj, v_proj=v_proj, mask=mask),
            num_heads=self.num_heads,
        )

        return self.w_o(attn_output)

    def _split_heads(self, proj_mtx: torch.Tensor) -> Tensor:
        return einx.id(
            'batch_size seq_len (num_heads head_size) -> batch_size num_heads seq_len head_size',
            proj_mtx,
            num_heads=self.num_heads,
        )


def scaled_dot_product_attention(
    q_proj: torch.Tensor,
    k_proj: torch.Tensor,
    v_proj: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:

    d_k = q_proj.shape[-1]

    attention_score = einx.dot(
        '... q_len head_size, ... k_len head_size -> ... q_len k_len',
        q_proj, k_proj
    ) / d_k ** 0.5

    if mask is not None:
        attention_score = attention_score.masked_fill(mask=mask==0, value=float('-inf'))

    attention_probs = softmax(in_features=attention_score, dim=-1)

    return einx.dot(
        '... q_len k_len, ... k_len head_size -> ... q_len head_size',
        attention_probs, v_proj,
    )



if __name__ == '__main__':
    torch.manual_seed(0)

    D_MODEL = 64
    NUM_HEADS = 4
    D_K = D_MODEL // NUM_HEADS


    rope = RoPE(
        theta=10000,
        head_size=16,
        max_seq_len=16,
    )

    mha = MultiheadSelfAttention(d_model=D_MODEL, num_heads=NUM_HEADS, rope=rope)
    x = torch.randn(4, 12, 64)
    token_pos = torch.tensor([[ 0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11]])
    mha(x=x, token_positions=token_pos)
