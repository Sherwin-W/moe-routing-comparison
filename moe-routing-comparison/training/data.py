"""
Data loading and preprocessing for WikiText-103.

Downloads WikiText-103 via HuggingFace, tokenizes with GPT-2 BPE,
and produces DataLoaders of fixed-length 256-token chunks.
"""

import torch
from torch.utils.data import Dataset, DataLoader
from typing import Tuple


class WikiTextChunkDataset(Dataset):
    """
    Converts a flat token tensor into fixed-length chunks for LM training.

    Each sample is a dict with:
        'input_ids': tokens[i : i + seq_len]
        'targets':   tokens[i + 1 : i + seq_len + 1]
    """

    def __init__(self, token_ids: torch.Tensor, seq_len: int = 256):
        self.token_ids = token_ids
        self.seq_len = seq_len
        # Number of full chunks we can make
        self.num_chunks = (len(token_ids) - 1) // seq_len

    def __len__(self):
        return self.num_chunks

    def __getitem__(self, idx):
        start = idx * self.seq_len
        end = start + self.seq_len
        return {
            "input_ids": self.token_ids[start:end],
            "targets": self.token_ids[start + 1 : end + 1],
        }


def load_and_tokenize_wikitext103(
    seq_len: int = 256,
    batch_size: int = 32,
    num_workers: int = 2,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Download WikiText-103, tokenize with GPT-2 BPE, return DataLoaders.

    Returns:
        (train_loader, val_loader, test_loader)
    """
    from datasets import load_dataset
    from transformers import GPT2TokenizerFast

    print("Loading WikiText-103...")
    dataset = load_dataset("wikitext", "wikitext-103-v1")

    print("Loading GPT-2 tokenizer...")
    tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")

    def tokenize_split(split_name: str) -> torch.Tensor:
        texts = dataset[split_name]["text"]
        # Filter out empty lines and join
        full_text = "\n".join([t for t in texts if t.strip()])
        print(f"  Tokenizing {split_name} ({len(full_text):,} chars)...")
        token_ids = tokenizer.encode(full_text)
        return torch.tensor(token_ids, dtype=torch.long)

    train_tokens = tokenize_split("train")
    val_tokens = tokenize_split("validation")
    test_tokens = tokenize_split("test")

    print(f"  Train tokens: {len(train_tokens):,}")
    print(f"  Val tokens:   {len(val_tokens):,}")
    print(f"  Test tokens:  {len(test_tokens):,}")

    train_dataset = WikiTextChunkDataset(train_tokens, seq_len)
    val_dataset = WikiTextChunkDataset(val_tokens, seq_len)
    test_dataset = WikiTextChunkDataset(test_tokens, seq_len)

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True, drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True, drop_last=True,
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True, drop_last=True,
    )

    return train_loader, val_loader, test_loader
