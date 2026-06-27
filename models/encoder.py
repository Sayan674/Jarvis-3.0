"""
models/encoder.py
-----------------
LSTM-based Encoder for the Seq2Seq summarisation model.

The encoder reads a padded token sequence and produces:
  - output hidden states at every time step (passed to attention)
  - the final hidden and cell states (used to initialise the decoder)
"""

import torch
import torch.nn as nn
import logging

logger = logging.getLogger(__name__)


class LSTMEncoder(nn.Module):
    """
    Multi-layer bidirectional LSTM encoder.

    Parameters
    ----------
    vocab_size  : int  – number of tokens in the vocabulary
    embed_dim   : int  – token embedding dimension
    hidden_dim  : int  – LSTM hidden size *per direction*
    num_layers  : int  – stacked LSTM layers
    dropout     : float
    pad_idx     : int  – vocabulary index of the <PAD> token
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int,
        hidden_dim: int,
        num_layers: int = 2,
        dropout: float = 0.3,
        pad_idx: int = 0,
    ) -> None:
        super().__init__()

        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)

        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=True,
        )

        # Project bidirectional output to hidden_dim for the decoder
        self.fc_hidden = nn.Linear(hidden_dim * 2, hidden_dim)
        self.fc_cell   = nn.Linear(hidden_dim * 2, hidden_dim)

        self.dropout = nn.Dropout(dropout)

        logger.debug(
            "LSTMEncoder | vocab=%d  embed=%d  hidden=%d  layers=%d  bidir=True",
            vocab_size, embed_dim, hidden_dim, num_layers,
        )

    def forward(
        self, src: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Parameters
        ----------
        src : LongTensor  [batch, src_len]

        Returns
        -------
        outputs : [batch, src_len, hidden_dim * 2]  – all time-step states
        hidden  : [num_layers, batch, hidden_dim]   – projected final hidden
        cell    : [num_layers, batch, hidden_dim]   – projected final cell
        """
        embedded = self.dropout(self.embedding(src))          # [B, L, E]
        outputs, (hidden, cell) = self.lstm(embedded)         # bidir outputs

        # hidden/cell shape: [num_layers*2, B, H]
        # Concatenate forward and backward for each layer, then project
        def _project(state: torch.Tensor, fc: nn.Linear) -> torch.Tensor:
            # state: [num_layers*2, B, H]
            num_layers = state.shape[0] // 2
            layers = []
            for i in range(num_layers):
                fwd = state[2 * i]
                bwd = state[2 * i + 1]
                layers.append(torch.tanh(fc(torch.cat([fwd, bwd], dim=-1))))
            return torch.stack(layers, dim=0)               # [num_layers, B, H]

        hidden = _project(hidden, self.fc_hidden)
        cell   = _project(cell,   self.fc_cell)

        return outputs, hidden, cell
