"""Token embedding (ids -> vectors) and LM head (vectors -> vocabulary logits)."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class VocabEmbedding(nn.Module):
    """A lookup table: row `i` of `weight` is the vector of token id `i`. No math, just indexing."""

    def __init__(self, vocab_size: int, hidden_size: int):
        super().__init__()
        # torch.empty: values come from the checkpoint; random init would only waste time.
        self.weight = nn.Parameter(torch.empty(vocab_size, hidden_size))

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return F.embedding(input_ids, self.weight)


class LMHead(nn.Module):
    """Scores every vocabulary entry: logits = x @ W.T, W has shape [vocab, hidden].

    With tie_word_embeddings the model points `weight` at the embedding's parameter, so the
    same matrix maps ids -> vectors at the input and vectors -> id scores at the output.
    """

    def __init__(self, vocab_size: int, hidden_size: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(vocab_size, hidden_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight)
