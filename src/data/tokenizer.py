"""Tokenizer wrapper for deterministic text preprocessing."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import torch
from transformers import AutoTokenizer


@dataclass
class TokenizerWrapper:
    """
    Wrapper around Hugging Face tokenizers with deterministic padding/truncation.

    Args:
        name: Tokenizer model name or path.
        max_length: Maximum sequence length.
        padding: Padding strategy.
        truncation: Whether to truncate.

    Example:
        # Minimal usage
        # tok = TokenizerWrapper("bert-base-uncased", 128)
        # tokens = tok("a caption")
    """

    name: str
    max_length: int = 128
    padding: str = "max_length"
    truncation: bool = True

    def __post_init__(self) -> None:
        self._tokenizer = AutoTokenizer.from_pretrained(self.name, use_fast=True)

    def __call__(self, text: str) -> Dict[str, torch.Tensor]:
        """
        Tokenize text into model inputs.

        Args:
            text: Input text.

        Returns:
            Dict of tensors for model inputs.
        """
        tokens = self._tokenizer(
            text,
            max_length=self.max_length,
            padding=self.padding,
            truncation=self.truncation,
            return_tensors="pt",
        )
        return tokens
