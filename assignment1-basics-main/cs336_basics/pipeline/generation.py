import torch

from cs336_basics.tokenizer.tokenizer import Tokenizer
from cs336_basics.transformer.transformer import TransformerLM
from cs336_basics.transformer.utils import softmax


@torch.inference_mode()
def generate(
    prompt: str,
    model: TransformerLM,
    tokenizer: Tokenizer,
    max_tokens: int,
    top_p: float | int | None = None,
    temperature: float | int = 1.0,
    eos_token: str = '<|endoftext|>',
):

    if temperature < 0:
        raise ValueError('temperature must be >= 0 !')

    if top_p is not None and not 0 < top_p <= 1:
        raise ValueError('top_p must be in (0, 1]')

    eos_token_ids = tokenizer.encode(eos_token)
    if len(eos_token_ids) != 1:
        raise ValueError(f'eos_token "{eos_token}" must encode to a single token ID, got {eos_token_ids}')
    eos_token_id = eos_token_ids[0]

    prompt_ids = tokenizer.encode(prompt)
    if not prompt_ids:
        return ''

    model.eval()
    x = torch.tensor(
        prompt_ids,
        dtype=torch.long,
        device=next(model.parameters()).device
    ).unsqueeze(0)

    for _ in range(max_tokens):
        seq_to_process = x[:, -model.max_seq_len:]
        last_token_logits = model(seq_to_process)[:, -1, :]

        if temperature == 0:
            next_token = torch.argmax(input=last_token_logits, dim=-1, keepdim=True)
        else:
            scaled_logits = last_token_logits / temperature
            probs = softmax(in_features=scaled_logits, dim=-1)
            if top_p is not None and top_p < 1.0:
                next_token = _top_p_sampling(probs=probs, top_p=top_p)
            else:
                next_token = torch.multinomial(input=probs, num_samples=1)

        if next_token.item() == eos_token_id:
            break
        x = torch.cat(tensors=(x, next_token), dim=1)

    return tokenizer.decode(x.flatten().tolist())


def _top_p_sampling(probs: torch.Tensor, top_p: float | int) -> torch.Tensor:
    sorted_probs, sorted_indices = torch.sort(input=probs, descending=True)
    cumsum_probs = torch.cumsum(input=probs, dim=-1)
    sorted_indices_to_remove = cumsum_probs > top_p

    sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
    sorted_indices_to_remove[..., 0] = False
    sorted_probs = sorted_probs.masked_fill(sorted_indices_to_remove, 0.0)
    sampled_idx = torch.multinomial(input=sorted_probs, num_samples=1)
    return torch.gather(input=sorted_indices, dim=-1, index=sampled_idx)
