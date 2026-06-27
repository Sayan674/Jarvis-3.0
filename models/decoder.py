"""
models/decoder.py
-----------------
LSTM-based Decoder with Bahdanau Attention for the Seq2Seq model.

At each decoding step the decoder:
  1. Embeds the previous output token.
  2. Uses the attention module to compute a context vector over encoder outputs.
  3. Concatenates the embedding and context vector as LSTM input.
  4. Projects the LSTM output to a vocabulary distribution.
"""

import torch
import torch.nn as nn
import logging

from models.attention import BahdanauAttention

logger = logging.getLogger(__name__)


class LSTMDecoder(nn.Module):
    """
    Single-step LSTM decoder with Bahdanau attention.

    Parameters
    ----------
    vocab_size          : int
    embed_dim           : int
    hidden_dim          : int   – must match encoder's projected hidden dim
    encoder_hidden_dim  : int   – full encoder output dim (hidden_dim * 2 for bidir)
    num_layers          : int
    dropout             : float
    attention_dim       : int
    pad_idx             : int
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int,
        hidden_dim: int,
        encoder_hidden_dim: int,
        num_layers: int = 2,
        dropout: float = 0.3,
        attention_dim: int = 128,
        pad_idx: int = 0,
    ) -> None:
        super().__init__()

        self.hidden_dim = hidden_dim
        self.vocab_size = vocab_size

        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)

        self.attention = BahdanauAttention(
            encoder_hidden_dim=encoder_hidden_dim,
            decoder_hidden_dim=hidden_dim,
            attention_dim=attention_dim,
        )

        # Input = embed + context vector
        self.lstm = nn.LSTM(
            input_size=embed_dim + encoder_hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        # Output projection to vocabulary
        self.fc_out = nn.Linear(hidden_dim + encoder_hidden_dim + embed_dim, vocab_size)

        self.dropout = nn.Dropout(dropout)

        logger.debug(
            "LSTMDecoder | vocab=%d  embed=%d  hidden=%d  enc_hidden=%d  layers=%d",
            vocab_size, embed_dim, hidden_dim, encoder_hidden_dim, num_layers,
        )

    def forward(
        self,
        tgt_token: torch.Tensor,
        hidden: torch.Tensor,
        cell: torch.Tensor,
        encoder_outputs: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        One decoding step.

        Parameters
        ----------
        tgt_token       : LongTensor   [batch]            – current input token
        hidden          : FloatTensor  [num_layers, B, H] – LSTM hidden state
        cell            : FloatTensor  [num_layers, B, H] – LSTM cell state
        encoder_outputs : FloatTensor  [B, src_len, enc_H]

        Returns
        -------
        logits   : [batch, vocab_size]
        hidden   : [num_layers, B, H]
        cell     : [num_layers, B, H]
        attn_w   : [batch, src_len]
        """
        # Embed current token  →  [B, 1, E]
        embedded = self.dropout(self.embedding(tgt_token.unsqueeze(1)))

        # Attention over encoder outputs using top decoder hidden layer
        top_hidden = hidden[-1]                             # [B, H]
        context, attn_w = self.attention(encoder_outputs, top_hidden)
        context = context.unsqueeze(1)                      # [B, 1, enc_H]

        # LSTM input = [embed; context]
        lstm_input = torch.cat([embedded, context], dim=-1) # [B, 1, E+enc_H]
        lstm_out, (hidden, cell) = self.lstm(lstm_input, (hidden, cell))
        # lstm_out: [B, 1, H]

        # Prediction from [lstm_out; context; embedded]
        pred_input = torch.cat(
            [lstm_out.squeeze(1), context.squeeze(1), embedded.squeeze(1)], dim=-1
        )
        logits = self.fc_out(pred_input)                    # [B, vocab_size]

        return logits, hidden, cell, attn_w
