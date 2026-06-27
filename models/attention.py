"""
models/attention.py
-------------------
Bahdanau (additive) Attention Mechanism.

The attention layer computes a context vector by scoring how relevant each
encoder hidden state is for the current decoder step, then taking a weighted
sum.

Reference: Bahdanau et al., 2015 – "Neural Machine Translation by Jointly
           Learning to Align and Translate"
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import logging

logger = logging.getLogger(__name__)


class BahdanauAttention(nn.Module):
    """
    Additive (Bahdanau) attention.

    Parameters
    ----------
    encoder_hidden_dim : int
        Size of encoder hidden state (× 2 when bidirectional).
    decoder_hidden_dim : int
        Size of decoder hidden state.
    attention_dim : int
        Projection dimension for the energy computation.
    """

    def __init__(
        self,
        encoder_hidden_dim: int,
        decoder_hidden_dim: int,
        attention_dim: int = 128,
    ) -> None:
        super().__init__()
        self.attn_encoder  = nn.Linear(encoder_hidden_dim, attention_dim)
        self.attn_decoder  = nn.Linear(decoder_hidden_dim, attention_dim)
        self.energy_vector = nn.Linear(attention_dim, 1, bias=False)

        logger.debug(
            "BahdanauAttention initialised | encoder_dim=%d  decoder_dim=%d  attn_dim=%d",
            encoder_hidden_dim,
            decoder_hidden_dim,
            attention_dim,
        )

    def forward(
        self,
        encoder_outputs: torch.Tensor,
        decoder_hidden: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Parameters
        ----------
        encoder_outputs : Tensor  [batch, src_len, encoder_hidden_dim]
        decoder_hidden  : Tensor  [batch, decoder_hidden_dim]

        Returns
        -------
        context : Tensor  [batch, encoder_hidden_dim]
        weights : Tensor  [batch, src_len]   – attention distribution
        """
        # decoder_hidden → [batch, 1, attn_dim]
        dec_proj = self.attn_decoder(decoder_hidden).unsqueeze(1)

        # encoder_outputs → [batch, src_len, attn_dim]
        enc_proj = self.attn_encoder(encoder_outputs)

        # energy → [batch, src_len, 1] → squeeze → [batch, src_len]
        energy  = torch.tanh(enc_proj + dec_proj)
        energy  = self.energy_vector(energy).squeeze(-1)
        weights = F.softmax(energy, dim=-1)

        # context → [batch, encoder_hidden_dim]
        context = torch.bmm(weights.unsqueeze(1), encoder_outputs).squeeze(1)
        return context, weights
