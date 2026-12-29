import heapq
import json
import os
import pickle
import time
from collections import Counter, defaultdict
from collections.abc import Callable
from functools import wraps
from multiprocessing import Pool
from pathlib import Path
from typing import BinaryIO

import regex as re
from tqdm import tqdm


def timing(func: Callable) -> Callable:
    @wraps(func)
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        result = func(*args, **kwargs)
        end = time.perf_counter()
        print(f"{func.__name__} took {end - start:.2f} seconds")
        return result
    return wrapper


@timing
def train_bpe(
    input_path: str | os.PathLike,
    vocab_size: int,
    special_tokens: list[str],
    num_processes: int = 16,
) -> tuple[dict[int, bytes], list[tuple[bytes, ...]]]:

    vocab: dict[int, bytes] = _init_vocab(special_tokens=special_tokens)
    merges: list[tuple[bytes, ...]] = []

    counter_words_in_corpus, frequency_table, pair_to_words = _pre_tokenization(
        input_path=input_path,
        special_tokens=special_tokens,
        num_processes=num_processes,
    )

    num_merges = max(0, vocab_size - len(vocab))
    pair_heap = _build_pairs_heap(frequency_table=frequency_table, vocab=vocab)
    with tqdm(total=num_merges, desc="filling vocab") as pbar:
        while len(vocab) < vocab_size:

            most_frequent_pair = _pop_most_frequent_pair(heap=pair_heap, frequency_table=frequency_table)
            if most_frequent_pair is None:
                print('no merging candidates')
                return vocab, merges

            merges.append(tuple(vocab[b] for b in most_frequent_pair))
            vocab[len(vocab)] = vocab[most_frequent_pair[0]] + vocab[most_frequent_pair[1]]
            new_token = len(vocab) - 1

            _merge_pair(
                counter_words_in_corpus=counter_words_in_corpus,
                frequency_table=frequency_table,
                most_frequent_pair=most_frequent_pair,
                new_token=new_token,
                vocab=vocab,
                pair_heap=pair_heap,
                pair_to_words=pair_to_words,
            )
            pbar.update(1)
        return vocab, merges


class HeapItem(object):
    def __init__(self, neg_freq: int, pair_bytes: tuple[bytes, bytes], pair: tuple[int, int]):
        self.neg_freq = neg_freq
        self.pair_bytes = pair_bytes
        self.pair = pair

    def __lt__(self, other: "HeapItem") -> bool:
        if self.neg_freq != other.neg_freq:
            return self.neg_freq < other.neg_freq
        return self.pair_bytes > other.pair_bytes


def _merge_pair(
    counter_words_in_corpus: Counter,
    frequency_table: Counter,
    most_frequent_pair: tuple[int, int],
    new_token: int,
    vocab: dict[int, bytes],
    pair_heap: list[HeapItem],
    pair_to_words: defaultdict[tuple[int, int], set[tuple[int, ...]]],
) -> None:

    changed_pairs: set[tuple[int, int]] = set()
    affected_words = list(pair_to_words.get(most_frequent_pair, set()))

    for word_tokens in affected_words:
        freq = counter_words_in_corpus.get(word_tokens, 0)
        if freq <= 0 or len(word_tokens) < 2:
            continue

        # 1. Remove the old word from the corpus counts.
        counter_words_in_corpus.pop(word_tokens)

        # 2. Subtract ALL old adjacent pairs for this word + remove old word from index.
        for token_idx in range(len(word_tokens) - 1):
            pair = (word_tokens[token_idx], word_tokens[token_idx + 1])
            frequency_table[pair] -= freq
            if frequency_table[pair] <= 0:
                frequency_table.pop(pair, None)
            changed_pairs.add(pair)

            tokens_to_delete = pair_to_words.get(pair)
            if tokens_to_delete is not None:
                tokens_to_delete.discard(word_tokens)
                if not tokens_to_delete:
                    pair_to_words.pop(pair)


        new_word_tokens = _merge_tokens(
            word_tokens=word_tokens, new_token=new_token, most_frequent_pair=most_frequent_pair,
        )
        counter_words_in_corpus[new_word_tokens] += freq

        if len(new_word_tokens) >= 2:
            for token_idx in range(len(new_word_tokens) - 1):
                pair = (new_word_tokens[token_idx], new_word_tokens[token_idx + 1])
                frequency_table[pair] += freq
                changed_pairs.add(pair)
                pair_to_words.setdefault(pair, set()).add(new_word_tokens)

    _update_heap(
        pair_heap=pair_heap,
        frequency_table=frequency_table,
        changed_pairs=changed_pairs,
        vocab=vocab,
    )


def _build_pairs_heap(frequency_table: Counter, vocab: dict[int, bytes]) -> list[HeapItem]:
    heap = []
    for pair, frequency in frequency_table.items():
        item = HeapItem(
            neg_freq=-frequency, pair_bytes=(vocab[pair[0]], vocab[pair[1]]), pair=pair,
        )
        heapq.heappush(heap, item)
    return heap


def _update_heap(
    pair_heap: list[HeapItem],
    frequency_table: Counter,
    changed_pairs:set[tuple[int, int]],
    vocab: dict[int, bytes],
) -> None:
    for pair in changed_pairs:
        frequency = frequency_table.get(pair, 0)
        item = HeapItem(
            neg_freq=-frequency, pair_bytes=(vocab[pair[0]], vocab[pair[1]]), pair=pair,
        )
        heapq.heappush(pair_heap, item)


def _merge_tokens(
    word_tokens: tuple[int,...],
    new_token: int,
    most_frequent_pair: tuple[int, int],
) -> tuple[int, ...]:
    merged_tokens = []
    token_idx = 0
    while token_idx < len(word_tokens):
        merge_conditions = (
            token_idx < len(word_tokens) - 1 and
            word_tokens[token_idx] == most_frequent_pair[0] and
            word_tokens[token_idx+1] == most_frequent_pair[1],
        )
        if all(merge_conditions):
            merged_tokens.append(new_token)
            token_idx += 2
        else:
            merged_tokens.append(word_tokens[token_idx])
            token_idx += 1
    return tuple(merged_tokens)


def _pop_most_frequent_pair(heap: list[HeapItem], frequency_table: Counter) -> tuple[int, int] | None:
    while heap:
        item = heap[0]  # Peek at the top item
        cur_f = frequency_table.get(item.pair, 0)
        if cur_f <= 0 or -item.neg_freq != cur_f:  # frequency changed, which means the pair we store in heap is stale
            heapq.heappop(heap)
            continue
        return item.pair
    return None


@timing
def _pre_tokenization(
    input_path: str,
    special_tokens: list[str],
    num_processes: int,
) -> tuple[Counter, Counter, defaultdict[tuple[int, int], set[tuple[int, ...]]]] :
    with open(input_path, "rb") as f:
        chunk_boundaries = _find_chunk_boundaries(
            file=f,
            desired_num_chunks=num_processes,
            split_special_token="<|endoftext|>".encode("utf-8"),
        )

        special_tokens_split_pattern = re.compile("|".join(re.escape(tok) for tok in special_tokens))
        tokens_split_pattern = re.compile(r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""")

        task_args = [
            (input_path, start, end, special_tokens_split_pattern, tokens_split_pattern)
            for start, end in zip(chunk_boundaries[:-1], chunk_boundaries[1:])
        ]
        with Pool(processes=num_processes) as pool:
            counted_words_in_chunk = pool.map(_pre_tokenize_chunk, task_args)

        counter_words_in_corpus = Counter()
        for chunk in counted_words_in_chunk:
            counter_words_in_corpus.update(chunk)

        frequency_table = Counter()
        pair_to_words = defaultdict(set)
        for word in counter_words_in_corpus:
            for token_idx in range(len(word) - 1):
                pair = (word[token_idx], word[token_idx + 1])
                pair_to_words[pair].add(word)
                frequency_table[pair] += counter_words_in_corpus[word]
        return counter_words_in_corpus, frequency_table, pair_to_words


def _pre_tokenize_chunk(args: tuple[str, int, int, re.Pattern, re.Pattern]) -> Counter:
    input_path, start, end, special_tokens_split_pattern, tokens_split_pattern = args

    counted_words_in_chunk = Counter()
    with open(input_path, "rb") as f:
        f.seek(start)
        chunk = f.read(end - start).decode("utf-8", errors="ignore")

        for split_by_special_tokens_chunk in special_tokens_split_pattern.split(chunk):
            for match in tokens_split_pattern.finditer(split_by_special_tokens_chunk):
                word_encoded = tuple(match.group(0).encode("utf-8"))
                counted_words_in_chunk[word_encoded] += 1
    return counted_words_in_chunk


def _init_vocab(special_tokens: list[str] | None = None) -> dict[int, bytes]:
    vocab: dict[int, bytes] = {x: bytes([x]) for x in range(256)}
    if special_tokens and special_tokens is not None:
        for token in special_tokens:
            vocab[len(vocab)] = token.encode("utf-8")
    return vocab


def _find_chunk_boundaries(
    file: BinaryIO,
    desired_num_chunks: int,
    split_special_token: bytes,
) -> list[int]:
    """
    Chunk the file into parts that can be counted independently.
    May return fewer chunks if the boundaries end up overlapping.
    """
    assert isinstance(split_special_token, bytes), "Must represent special token as a bytestring"

    # Get total file size in bytes
    file.seek(0, os.SEEK_END)
    file_size = file.tell()
    file.seek(0)

    chunk_size = file_size // desired_num_chunks

    # Initial guesses for chunk boundary locations, uniformly spaced
    # Chunks start on previous index, don't include last index
    chunk_boundaries = [i * chunk_size for i in range(desired_num_chunks + 1)]
    chunk_boundaries[-1] = file_size

    mini_chunk_size = 4096  # Read ahead by 4k bytes at a time

    for bi in range(1, len(chunk_boundaries) - 1):
        initial_position = chunk_boundaries[bi]
        file.seek(initial_position)  # Start at boundary guess
        while True:
            mini_chunk = file.read(mini_chunk_size)  # Read a mini chunk

            # If EOF, this boundary should be at the end of the file
            if mini_chunk == b"":
                chunk_boundaries[bi] = file_size
                break

            # Find the special token in the mini chunk
            found_at = mini_chunk.find(split_special_token)
            if found_at != -1:
                chunk_boundaries[bi] = initial_position + found_at
                break
            initial_position += mini_chunk_size

    # Make sure all boundaries are unique, but might be fewer than desired_num_chunks
    return sorted(set(chunk_boundaries))


def save_results(
    path_to_dataset: Path,
    vocab_size: int,
    special_tokens: list[str] | None = None,
) -> None:

    print()
    print(f'processing {path_to_dataset.name}')


    vocab, merges = train_bpe(
        input_path=str(path_to_dataset.with_suffix('.txt')),
        vocab_size=vocab_size,
        special_tokens=special_tokens,
    )
    tokens_with_max_len = sorted(vocab.values(), key=lambda x: len(x), reverse=True)
    print(f'tokens_with_max_len {tokens_with_max_len[:10]}')


    path_to_dataset.mkdir(parents=True, exist_ok=True)
    save_dir = path_to_dataset / path_to_dataset.stem
    print(save_dir)

    vocab_inv = {v.decode('latin1'): k for k, v in vocab.items()}
    with open(f'{save_dir}_vocab.json', 'w', encoding='utf-8') as f:
        json.dump(vocab_inv, f, ensure_ascii=False, indent=2)

    with open(f'{save_dir}_merges.txt', 'w', encoding='utf-8') as f:
        for pair in merges:
            f.write(f'{pair[0].decode('latin1')} {pair[1].decode('latin1')}\n')

    with open(f'{save_dir}_merges.pkl', 'wb') as f:
        pickle.dump(merges, f, protocol=pickle.HIGHEST_PROTOCOL)

    with open(f'{save_dir}_vocab.pkl', 'wb') as f:
        pickle.dump(vocab, f, protocol=pickle.HIGHEST_PROTOCOL)

    print(f'saved vocab and merges, vocab size: {len(vocab)}, merges size: {len(merges)}')



if __name__=="__main__":

    FIXTURES_PATH = Path(r'')
    DATASETS = ('TinyStoriesV2-GPT4-train', 'owt_train.txt')
    VOCAB_SIZES = (10000, 32000)

    for dataset, size in zip(DATASETS, VOCAB_SIZES):
        save_results(
            path_to_dataset=FIXTURES_PATH / Path(dataset),
            vocab_size=size,
            special_tokens=["<|endoftext|>"],
        )
