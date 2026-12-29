import torch


class RoPE(torch.nn.Module):
    def __init__(self, theta: float| int, head_size: int, max_seq_len: int, device: torch.device | None = None):
        super().__init__()
        inverse_freq = [1 / (theta ** (2 * i / head_size)) for i in range(head_size // 2)]
        inverse_freq = torch.Tensor(inverse_freq).to(device)
        positions_idx = torch.arange(max_seq_len, dtype=torch.float, device=device)
        freq_mtx = torch.outer(input=positions_idx, vec2=inverse_freq)

        self.register_buffer("cos", torch.cos(freq_mtx), persistent=False)
        self.register_buffer("sin", torch.sin(freq_mtx), persistent=False)

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor | None) -> torch.Tensor:

        if token_positions is None:
            seq_len = x.shape[-2]
            token_positions = torch.arange(seq_len, device=x.device)
            token_positions = token_positions.unsqueeze(0)

        cos_rows = self.cos[token_positions]
        sin_rows = self.sin[token_positions]
        x_even = x[..., 0::2]
        x_odd = x[...,  1::2]

        x_even_rot = x_even * cos_rows - x_odd * sin_rows
        x_odd_rot = x_odd * cos_rows + x_even * sin_rows

        x_rot = torch.zeros_like(x)
        x_rot[..., 0::2] = x_even_rot
        x_rot[..., 1::2] = x_odd_rot
        return x_rot


if __name__ == '__main__':
    torch.manual_seed(0)

    rope = RoPE(
        theta=10000,
        head_size=16,
        max_seq_len=16,
    )
    x = torch.randn(4, 4, 12, 16)
    token_pos = torch.tensor([[ 0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11]])

    rope(x, token_pos)