import pickle
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np
import regex as re
from tqdm import tqdm


class Tokenizer(object):
    def __init__(
        self,
        vocab: dict[int, bytes],
        merges: list[tuple[bytes, bytes]],
        special_tokens: list[str] | None = None,
    ):
        self.vocab: dict[int, bytes] = vocab
        self.merges: list[tuple[bytes, bytes]] = merges
        self.merges_index: dict[tuple[bytes, bytes], int] = {
            merge:idx for idx, merge in enumerate(self.merges)
        }
        self.special_tokens: set[str] | None = self._handle_special_tokens(
            special_tokens=special_tokens,
        )
        self.inv_vocab: dict[bytes, int] = {
            token_bytes: token_id for token_id, token_bytes in self.vocab.items()
        }


    def decode(self, ids: list[int]) -> str:
        byte_list = b''.join(self.vocab[id_] for id_ in ids)
        return byte_list.decode('UTF-8', errors='replace')


    def encode(self, text: str) -> list[int]:
        pre_tokenized_text = self._pre_tokenize_text(text)
        result = []
        for word in pre_tokenized_text:
            encoded_word = word.encode("utf-8")
            if self.special_tokens is not None and word in self.special_tokens:
                result.append(encoded_word)
            else:
                tok = self._merge_word_tokens(tuple(bytes([b]) for b in encoded_word))
                result.extend(tok)
        return [self.inv_vocab[tok] for tok in result]


    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        for chunk in iterable:
            yield from self.encode(chunk)


    @classmethod
    def from_files(cls, vocab_filepath: str, merges_filepath: str, special_tokens: list[str] | None = None):

        with open(vocab_filepath, 'rb') as f:
            vocab = pickle.load(f)

        with open(merges_filepath, 'rb') as f:
            merges = pickle.load(f)

        return cls(vocab=vocab, merges=merges, special_tokens=special_tokens)


    def _handle_special_tokens(self, special_tokens: list[str] | None = None) -> set[str] | None:
        if special_tokens is None or not special_tokens:
            return None
        special_tokens = set(special_tokens)
        token_values = set(self.vocab.values())
        if len(token_values) != len(self.vocab):
            raise ValueError("vocab contains duplicate token bytes")

        next_id = max(self.vocab, default=-1) + 1
        for token in special_tokens:
            token_bytes = token.encode("utf-8")
            if token_bytes not in token_values:
                self.vocab[next_id] = token_bytes
                token_values.add(token_bytes)
                next_id += 1
        return special_tokens


    def _merge_word_tokens(self, word: tuple[bytes, ...]) -> tuple[bytes, ...]:
        while len(word) > 1:
            token_pairs = (
                (word[i], word[i+1])
                for i in range(len(word)-1) if (word[i], word[i+1]) in self.merges_index
            )
            first_pair = min(
                token_pairs, key=self.merges_index.__getitem__, default=None,
            )

            if first_pair is None:
                break

            first, second = first_pair
            word_with_merged_tokens = []
            i = 0
            while i < len(word):
                if (
                        i + 1 < len(word)
                        and word[i] == first
                        and word[i + 1] == second
                ):
                    word_with_merged_tokens.append(first + second)
                    i += 2
                else:
                    word_with_merged_tokens.append(word[i])
                    i += 1

            word = tuple(word_with_merged_tokens)
        return word


    def _pre_tokenize_text(self, text: str) -> list[str]:

        tokens_split_pattern = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

        if self.special_tokens is None:
            return re.findall(pattern=tokens_split_pattern, string=text)

        special_tokens_split_pattern = "|".join(
            (re.escape(token) for token in sorted(self.special_tokens, key=len, reverse=True))
        )

        pre_tokenized_text = []
        for word in re.split(pattern=f'({special_tokens_split_pattern})', string=text):
            if word in self.special_tokens:
                pre_tokenized_text.append(word)
            else:
                pre_tokenized_text.extend(re.findall(pattern=tokens_split_pattern, string=word))
        return pre_tokenized_text


def encode_file_to_bin(
    tokenizer: Tokenizer,
    file_to_encode: Path | str,
    result_path: Path | str
) -> None:
    with tqdm(
            total=Path(file_to_encode).stat().st_size,
            desc="Encoding to binary", unit="B",
            unit_scale=True
    ) as pbar:
        with open(file_to_encode, encoding="utf-8") as f_in, open(result_path, "wb") as f_out:
            for line in f_in:
                token_ids = tokenizer.encode(line)
                arr = np.array(token_ids, dtype=np.uint16)
                arr.tofile(f_out)
                pbar.update(len(line.encode("utf-8")))


if __name__ == '__main__':
    FIXTURES_PATH = Path(r'')
    train = Path('TinyStoriesV2-GPT4-train')
    valid = Path('TinyStoriesV2-GPT4-valid')

    tokenizer = Tokenizer.from_files(
        vocab_filepath=f'{FIXTURES_PATH / train / train}_vocab.pkl',
        merges_filepath= f'{FIXTURES_PATH / train / train}_merges.pkl',
        special_tokens=["<|endoftext|>"]
    )
    encode_file_to_bin(
        tokenizer=tokenizer,
        file_to_encode=f'{FIXTURES_PATH / train}.txt',
        result_path=f'{(FIXTURES_PATH / train / train)}.bin',
    )
    encode_file_to_bin(
        tokenizer=tokenizer,
        file_to_encode=f'{FIXTURES_PATH / valid}.txt',
        result_path=f'{(FIXTURES_PATH / train / valid)}.bin',
    )