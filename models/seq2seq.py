"""
models/seq2seq.py
-----------------
Seq2Seq model that glues the LSTMEncoder and LSTMDecoder together.

Supports:
  - Teacher-forcing during training.
  - Greedy decoding at inference time.
  - A simple vocabulary-building helper.
"""

import random
import logging
from collections import Counter
from typing import Optional

import torch
import torch.nn as nn

from models.encoder import LSTMEncoder
from models.decoder import LSTMDecoder
from config import (
    VOCAB_SIZE, EMBED_DIM, HIDDEN_DIM, NUM_LAYERS, DROPOUT,
    TEACHER_FORCING, MAX_OUTPUT_LEN,
)

logger = logging.getLogger(__name__)

# Special tokens
PAD_TOKEN = "<PAD>"
SOS_TOKEN = "<SOS>"
EOS_TOKEN = "<EOS>"
UNK_TOKEN = "<UNK>"
SPECIAL_TOKENS = [PAD_TOKEN, SOS_TOKEN, EOS_TOKEN, UNK_TOKEN]


class SimpleVocabulary:
    """
    Token ↔ integer mapping built from a list of tokenised sentences.
    """

    def __init__(self, max_size: int = VOCAB_SIZE) -> None:
        self.max_size = max_size
        self.token2idx: dict[str, int] = {}
        self.idx2token: dict[int, str] = {}
        self._build_specials()

    def _build_specials(self) -> None:
        for tok in SPECIAL_TOKENS:
            idx = len(self.token2idx)
            self.token2idx[tok] = idx
            self.idx2token[idx] = tok

    @property
    def pad_idx(self) -> int:
        return self.token2idx[PAD_TOKEN]

    @property
    def sos_idx(self) -> int:
        return self.token2idx[SOS_TOKEN]

    @property
    def eos_idx(self) -> int:
        return self.token2idx[EOS_TOKEN]

    @property
    def unk_idx(self) -> int:
        return self.token2idx[UNK_TOKEN]

    def build(self, sentences: list[list[str]]) -> None:
        """Populate vocabulary from tokenised sentences."""
        counter: Counter = Counter()
        for sent in sentences:
            counter.update(sent)

        for token, _ in counter.most_common(self.max_size - len(SPECIAL_TOKENS)):
            idx = len(self.token2idx)
            self.token2idx[token] = idx
            self.idx2token[idx]   = token

        logger.info("Vocabulary built | size=%d", len(self.token2idx))

    def encode(self, tokens: list[str]) -> list[int]:
        return [self.token2idx.get(t, self.unk_idx) for t in tokens]

    def decode(self, indices: list[int]) -> list[str]:
        return [self.idx2token.get(i, UNK_TOKEN) for i in indices]

    def __len__(self) -> int:
        return len(self.token2idx)


class Seq2SeqModel(nn.Module):
    """
    Full Encoder–Decoder Seq2Seq model with LSTM + Bahdanau Attention.

    Parameters
    ----------
    vocab_size  : int
    embed_dim   : int
    hidden_dim  : int
    num_layers  : int
    dropout     : float
    pad_idx     : int
    sos_idx     : int
    eos_idx     : int
    """

    def __init__(
        self,
        vocab_size: int  = VOCAB_SIZE,
        embed_dim: int   = EMBED_DIM,
        hidden_dim: int  = HIDDEN_DIM,
        num_layers: int  = NUM_LAYERS,
        dropout: float   = DROPOUT,
        pad_idx: int     = 0,
        sos_idx: int     = 1,
        eos_idx: int     = 2,
    ) -> None:
        super().__init__()

        self.sos_idx = sos_idx
        self.eos_idx = eos_idx

        encoder_output_dim = hidden_dim * 2   # bidirectional

        self.encoder = LSTMEncoder(
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
            pad_idx=pad_idx,
        )

        self.decoder = LSTMDecoder(
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            hidden_dim=hidden_dim,
            encoder_hidden_dim=encoder_output_dim,
            num_layers=num_layers,
            dropout=dropout,
            pad_idx=pad_idx,
        )

        logger.info(
            "Seq2SeqModel created | vocab=%d  embed=%d  hidden=%d  layers=%d",
            vocab_size, embed_dim, hidden_dim, num_layers,
        )

    def forward(
        self,
        src: torch.Tensor,
        tgt: Optional[torch.Tensor] = None,
        teacher_forcing_ratio: float = TEACHER_FORCING,
    ) -> torch.Tensor:
        """
        Training forward pass (teacher-forcing optional).

        Parameters
        ----------
        src                   : [batch, src_len]
        tgt                   : [batch, tgt_len]  – required for training
        teacher_forcing_ratio : float

        Returns
        -------
        all_logits : [batch, tgt_len - 1, vocab_size]
        """
        batch_size = src.size(0)
        enc_outputs, hidden, cell = self.encoder(src)

        # First decoder input: <SOS>
        dec_input = torch.full(
            (batch_size,), self.sos_idx, dtype=torch.long, device=src.device
        )

        tgt_len     = tgt.size(1) if tgt is not None else MAX_OUTPUT_LEN
        all_logits  = []

        for t in range(1, tgt_len):
            logits, hidden, cell, _ = self.decoder(dec_input, hidden, cell, enc_outputs)
            all_logits.append(logits.unsqueeze(1))

            if tgt is not None and random.random() < teacher_forcing_ratio:
                dec_input = tgt[:, t]
            else:
                dec_input = logits.argmax(dim=-1)

        return torch.cat(all_logits, dim=1)   # [B, tgt_len-1, V]

    @torch.no_grad()
    def generate(
        self,
        src: torch.Tensor,
        max_len: int = MAX_OUTPUT_LEN,
    ) -> list[list[int]]:
        """
        Greedy decoding at inference time.

        Parameters
        ----------
        src     : [batch, src_len]
        max_len : int

        Returns
        -------
        sequences : list of token-index lists (one per batch item)
        """
        self.eval()
        batch_size = src.size(0)
        enc_outputs, hidden, cell = self.encoder(src)

        dec_input = torch.full(
            (batch_size,), self.sos_idx, dtype=torch.long, device=src.device
        )

        sequences  = [[] for _ in range(batch_size)]
        finished   = [False] * batch_size

        for _ in range(max_len):
            logits, hidden, cell, _ = self.decoder(dec_input, hidden, cell, enc_outputs)
            dec_input = logits.argmax(dim=-1)

            for b in range(batch_size):
                token = dec_input[b].item()
                if not finished[b]:
                    if token == self.eos_idx:
                        finished[b] = True
                    else:
                        sequences[b].append(token)

            if all(finished):
                break

        return sequences
