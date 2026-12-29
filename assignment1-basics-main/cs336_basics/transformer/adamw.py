import math
from collections.abc import Callable

import torch


class AdamW(torch.optim.Optimizer):
    def __init__(
        self,
        params: list[torch.Tensor],
        lr: float | int = 1e-3,
        betas: tuple[float | int, float | int] = (0.9, 0.999),
        eps: float | int = 1e-8,
        weight_decay: float | int = 0.01,
    ):
        for param, label in zip((lr, eps, weight_decay), ('lr', 'eps', 'weight_decay')):
            if param <= 0.0:
                raise ValueError(f'Invalid: {label} value == {param}')
        for idx, param in enumerate(betas):
            if not 0.0 <= param < 1.0:
                raise ValueError(f'Invalid beta parameter at index {idx}')
        defaults = {
            'lr': lr, 'betas': betas, 'eps': eps, 'weight_decay': weight_decay,
        }
        super().__init__(params=params, defaults=defaults)


    @torch.no_grad()
    def step(self, closure: Callable | None = None):

        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            b1, b2 = group['betas']

            for p in group['params']:
                if p.grad is None:
                    continue

                state = self.state[p]

                if len(state) == 0:
                    state['step'] = 0
                    state['exp_avg'] = torch.zeros_like(p.data)
                    state['exp_avg_sq'] = torch.zeros_like(p.data)

                state['step'] += 1
                t, exp_avg, exp_avg_sq = state["step"], state['exp_avg'], state['exp_avg_sq']

                grad = p.grad.data
                adjusted_lr = group['lr'] * math.sqrt(1.0 - b2**t) / (1.0 - b1**t)
                p.data.mul_(1 - group['lr'] * group['weight_decay'])
                exp_avg.mul_(b1).add_(grad, alpha=1.0-b1)
                exp_avg_sq.mul_(b2).addcmul_(
                    tensor1=grad, tensor2=grad, value=1.0-b2,
                )

                p.data.addcdiv_(
                   tensor1=exp_avg,
                   tensor2=exp_avg_sq.sqrt().add_(group['eps']),
                   value=-adjusted_lr,
               )
        return loss


if __name__ == '__main__':
    p1 = torch.nn.Parameter(torch.randn(10, 10))
    p2 = torch.nn.Parameter(p1.detach().clone())

    opt1 = AdamW([p1], lr=1e-3)
    opt2 = torch.optim.AdamW([p2], lr=1e-3, foreach=False)

    for _ in range(100):
        grad = torch.randn_like(p1)

        p1.grad = grad.clone()
        p2.grad = grad.clone()

        opt1.step()
        opt2.step()

    torch.testing.assert_close(p1, p2)

    print("AdamW implementation is correct!")