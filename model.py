"""
model.py
========
Neural network architectures for the interactive AWGN communication protocol.

Components
----------
* ``PositionalEncoding``  – standard sinusoidal PE added to token embeddings.
* ``TransformerBlock``    – one Pre-LN transformer block (as in the assignment).
* ``TXEncoder``           – transmitter: MLP pre-processing → Transformer → MLP → coded symbol.
* ``RXDecoder``           – receiver: Transformer over all rounds → MLP → logits per symbol.
* ``CommSystem``          – end-to-end system that orchestrates T interactive rounds.

Architecture details follow the assignment specification:
    H^(0) = Z^(t) + PE
    H^(l) = LayerNorm( H^(l-1) + MultiHead(H^(l-1), H^(l-1), H^(l-1)) )
    H^(l) = LayerNorm( H^(l)   + FFN(H^(l)) )

"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from parameters import cfg


# =========================================================================== #
#  Helper modules                                                              #
# =========================================================================== #

class PositionalEncoding(nn.Module):
    """
    Standard sinusoidal positional encoding.

    Parameters
    ----------
    d_model : int
        Token embedding dimension.
    max_len : int
        Maximum sequence length to pre-compute.
    dropout : float
    """

    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        # Pre-compute PE matrix: (max_len, d_model)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float)
            * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)          # (1, max_len, d_model)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Add positional encoding to token embeddings.

        Parameters
        ----------
        x : Tensor, shape (batch, seq_len, d_model)

        Returns
        -------
        Tensor, shape (batch, seq_len, d_model)
        """
        x = x + self.pe[:, : x.size(1), :]
        return self.dropout(x)


class TransformerBlock(nn.Module):
    """
    Single Pre-LayerNorm transformer block as specified in the assignment:

        H^(l) = LayerNorm( H^(l-1) + MultiHead(H^(l-1)) )
        H^(l) = LayerNorm( H^(l)   + FFN(H^(l)) )

    Parameters
    ----------
    d_model : int
    num_heads : int
    ffn_dim : int
    dropout : float
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        ffn_dim: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, d_model),
            nn.Dropout(dropout),
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : Tensor, shape (batch, seq_len, d_model)

        Returns
        -------
        Tensor, shape (batch, seq_len, d_model)
        """
        # Self-attention sub-layer with residual + LayerNorm
        attn_out, _ = self.attn(x, x, x)
        x = self.norm1(x + attn_out)

        # FFN sub-layer with residual + LayerNorm
        x = self.norm2(x + self.ffn(x))
        return x


# =========================================================================== #
#  TX Encoder                                                                  #
# =========================================================================== #

class TXEncoder(nn.Module):
    """
    Transmitter (TX) Encoder.

    At each round t the encoder receives:
      - The original message one-hot: (batch, L, alphabet_size)
      - Previously transmitted coded symbols: history of shape (batch, L, t-1)
      - Feedback from the receiver for rounds 1..t-1: (batch, L, t-1)

    These are concatenated along the feature dimension, projected to d_model via
    a pre-processing MLP, passed through stacked transformer blocks, then mapped
    to a coded symbol via a post-processing MLP.  Power normalisation is applied
    so that E[||x^(t)||²] ≤ power_constraint.

    Parameters
    ----------
    alphabet_size : int
    message_length : int
    num_rounds : int
    d_model : int
    num_layers : int
    num_heads : int
    ffn_dim : int
    mlp_hidden : int
    dropout : float
    power_constraint : float
    """

    def __init__(
        self,
        alphabet_size: int,
        message_length: int,
        num_rounds: int,
        d_model: int,
        num_layers: int,
        num_heads: int,
        ffn_dim: int,
        mlp_hidden: int,
        dropout: float,
        power_constraint: float,
    ):
        super().__init__()
        self.message_length = message_length
        self.power_constraint = power_constraint

        # At round t the raw feature per token:
        #   one-hot (alphabet_size) + coded_history (t-1) + feedback_history (t-1)
        # Maximum raw feature dim = alphabet_size + 2*(num_rounds-1)
        max_raw_dim = alphabet_size + 2 * (num_rounds - 1)

        # Pre-processing MLP: raw_dim → d_model
        self.pre_mlp = nn.Sequential(
            nn.Linear(max_raw_dim, mlp_hidden),
            nn.GELU(),
            nn.Linear(mlp_hidden, d_model),
        )

        # Positional encoding
        self.pos_enc = PositionalEncoding(d_model, max_len=message_length, dropout=dropout)

        # Stacked transformer blocks
        self.transformer_blocks = nn.ModuleList([
            TransformerBlock(d_model, num_heads, ffn_dim, dropout)
            for _ in range(num_layers)
        ])

        # Post-processing MLP: d_model → 1 coded scalar per token
        self.post_mlp = nn.Sequential(
            nn.Linear(d_model, mlp_hidden),
            nn.GELU(),
            nn.Linear(mlp_hidden, 1),  # one coded value per symbol position
        )

        # Padding to always feed max_raw_dim inputs
        self.max_raw_dim = max_raw_dim

    def forward(
        self,
        message_onehot: torch.Tensor,
        coded_history: torch.Tensor,
        feedback_history: torch.Tensor,
    ) -> torch.Tensor:
        """
        Encode the message for the current round.

        Parameters
        ----------
        message_onehot : Tensor, shape (batch, L, alphabet_size)
            One-hot representation of the original message.
        coded_history : Tensor, shape (batch, L, t-1)
            Previously transmitted coded symbols (empty at t=0).
        feedback_history : Tensor, shape (batch, L, t-1)
            Noisy feedback received from RX (empty at t=0).

        Returns
        -------
        x_t : Tensor, shape (batch, L)
            Power-normalised coded symbols for this round.
        """
        B, L, _ = message_onehot.shape

        # Concatenate raw features
        parts = [message_onehot, coded_history, feedback_history]
        raw = torch.cat(parts, dim=-1)          # (B, L, current_dim)

        # Zero-pad to max_raw_dim so the linear layer has a fixed input size
        pad_size = self.max_raw_dim - raw.shape[-1]
        if pad_size > 0:
            raw = F.pad(raw, (0, pad_size))     # (B, L, max_raw_dim)

        # Pre-processing MLP → d_model
        z = self.pre_mlp(raw)                   # (B, L, d_model)

        # Add positional encoding: H^(0) = Z^(t) + PE
        z = self.pos_enc(z)                     # (B, L, d_model)

        # Stacked transformer blocks
        h = z
        for block in self.transformer_blocks:
            h = block(h)                        # (B, L, d_model)

        # Post MLP → scalar per token
        raw_symbol = self.post_mlp(h).squeeze(-1)  # (B, L)

        # Power normalisation: scale so ||x||² / L ≤ power_constraint
        # We normalise per sample over the L symbols
        norm = raw_symbol.norm(dim=-1, keepdim=True) / math.sqrt(L * self.power_constraint)
        x_t = raw_symbol / (norm + 1e-8)        # (B, L)

        return x_t


# =========================================================================== #
#  RX Decoder                                                                  #
# =========================================================================== #

class RXDecoder(nn.Module):
    """
    Receiver (RX) Decoder.

    After T rounds the decoder receives all noisy received symbols stacked as
    a tensor of shape (batch, L, T).  It maps this to logits for each of the
    ``alphabet_size`` classes at each of the ``message_length`` positions.

    Architecture: MLP pre-processing → Transformer → MLP → logits

    Parameters
    ----------
    message_length : int
    num_rounds : int
    alphabet_size : int
    d_model : int
    num_layers : int
    num_heads : int
    ffn_dim : int
    mlp_hidden : int
    dropout : float
    """

    def __init__(
        self,
        message_length: int,
        num_rounds: int,
        alphabet_size: int,
        d_model: int,
        num_layers: int,
        num_heads: int,
        ffn_dim: int,
        mlp_hidden: int,
        dropout: float,
    ):
        super().__init__()
        self.message_length = message_length
        self.alphabet_size = alphabet_size

        # Input: T received symbols per token position
        input_dim = num_rounds

        # Pre-processing MLP
        self.pre_mlp = nn.Sequential(
            nn.Linear(input_dim, mlp_hidden),
            nn.GELU(),
            nn.Linear(mlp_hidden, d_model),
        )

        # Positional encoding
        self.pos_enc = PositionalEncoding(d_model, max_len=message_length, dropout=dropout)

        # Stacked transformer blocks
        self.transformer_blocks = nn.ModuleList([
            TransformerBlock(d_model, num_heads, ffn_dim, dropout)
            for _ in range(num_layers)
        ])

        # Post-processing MLP: d_model → alphabet_size (logits)
        self.post_mlp = nn.Sequential(
            nn.Linear(d_model, mlp_hidden),
            nn.GELU(),
            nn.Linear(mlp_hidden, alphabet_size),
        )

    def forward(self, received_all: torch.Tensor) -> torch.Tensor:
        """
        Decode the message from all received symbols.

        Parameters
        ----------
        received_all : Tensor, shape (batch, L, T)
            All noisy received signals over T rounds.

        Returns
        -------
        logits : Tensor, shape (batch, L, alphabet_size)
            Unnormalised class scores for each symbol position.
        """
        # Pre-processing
        z = self.pre_mlp(received_all)          # (B, L, d_model)
        z = self.pos_enc(z)

        # Transformer blocks
        h = z
        for block in self.transformer_blocks:
            h = block(h)                        # (B, L, d_model)

        # Output logits
        logits = self.post_mlp(h)               # (B, L, alphabet_size)
        return logits


# =========================================================================== #
#  End-to-end Communication System                                             #
# =========================================================================== #

class CommSystem(nn.Module):
    """
    End-to-end learned communication system.

    Orchestrates T interactive rounds:
      1. TX encodes the message (+ history + feedback) into a coded symbol.
      2. Coded symbol is sent over the AWGN channel.
      3. RX receives the noisy symbol; sends it back as feedback (simple relay).
      4. After all T rounds, RX decodes and produces class logits.

    Parameters
    ----------
    channel_params  : ChannelParams (from parameters.py)
    model_params    : ModelParams   (from parameters.py)
    """

    def __init__(self, channel_params, model_params):
        super().__init__()
        ch = channel_params
        mp = model_params

        self.num_rounds = ch.num_rounds
        self.noise_variance = ch.noise_variance
        self.message_length = ch.message_length
        self.alphabet_size = ch.alphabet_size

        # TX Encoder
        self.tx_encoder = TXEncoder(
            alphabet_size=ch.alphabet_size,
            message_length=ch.message_length,
            num_rounds=ch.num_rounds,
            d_model=mp.d_model,
            num_layers=mp.num_layers,
            num_heads=mp.num_heads,
            ffn_dim=mp.ffn_dim,
            mlp_hidden=mp.encoder_mlp_hidden,
            dropout=mp.dropout,
            power_constraint=ch.power_constraint,
        )

        # RX Decoder
        self.rx_decoder = RXDecoder(
            message_length=ch.message_length,
            num_rounds=ch.num_rounds,
            alphabet_size=ch.alphabet_size,
            d_model=mp.d_model,
            num_layers=mp.num_layers,
            num_heads=mp.num_heads,
            ffn_dim=mp.ffn_dim,
            mlp_hidden=mp.decoder_mlp_hidden,
            dropout=mp.dropout,
        )

    def awgn_channel(self, x: torch.Tensor) -> torch.Tensor:
        """
        Pass signal through additive white Gaussian noise channel.

        y = x + ε,  ε ~ N(0, σ²·I)

        Parameters
        ----------
        x : Tensor, shape (batch, L)

        Returns
        -------
        y : Tensor, shape (batch, L)
        """
        noise = torch.randn_like(x) * math.sqrt(self.noise_variance)
        return x + noise

    def forward(self, message_onehot: torch.Tensor) -> torch.Tensor:
        """
        Run the full T-round interactive communication protocol.

        Parameters
        ----------
        message_onehot : Tensor, shape (batch, L, alphabet_size)
            One-hot encoded messages.

        Returns
        -------
        logits : Tensor, shape (batch, L, alphabet_size)
            Decoder logits for loss computation.
        """
        B = message_onehot.shape[0]
        L = self.message_length

        # Accumulators — histories grow by one column per round
        coded_history   = torch.zeros(B, L, 0, device=message_onehot.device)
        feedback_history = torch.zeros(B, L, 0, device=message_onehot.device)
        received_all    = torch.zeros(B, L, 0, device=message_onehot.device)

        for t in range(self.num_rounds):
            # ----- TX: encode -----
            x_t = self.tx_encoder(
                message_onehot, coded_history, feedback_history
            )  # (B, L)

            # ----- Channel: AWGN -----
            y_t = self.awgn_channel(x_t)  # (B, L)

            # ----- Feedback: simple relay (noiseless) -----
            # RX sends back the noisy received symbol y_t (Hint 1 in assignment)
            f_t = y_t  # (B, L)

            # Update histories
            coded_history    = torch.cat([coded_history,    x_t.unsqueeze(-1)], dim=-1)
            feedback_history = torch.cat([feedback_history, f_t.unsqueeze(-1)], dim=-1)
            received_all     = torch.cat([received_all,     y_t.unsqueeze(-1)], dim=-1)

        # ----- RX: decode after all T rounds -----
        logits = self.rx_decoder(received_all)  # (B, L, alphabet_size)
        return logits

    def decode(self, message_onehot: torch.Tensor) -> torch.Tensor:
        """
        Run the protocol and return hard predicted symbol indices.

        Parameters
        ----------
        message_onehot : Tensor, shape (batch, L, alphabet_size)

        Returns
        -------
        predictions : Tensor (long), shape (batch, L)
            Predicted symbol class indices in [0, alphabet_size).
        """
        logits = self.forward(message_onehot)
        return logits.argmax(dim=-1)


def build_model(device: str | torch.device) -> CommSystem:
    """
    Instantiate the CommSystem using the global config and move it to `device`.

    Parameters
    ----------
    device : str | torch.device

    Returns
    -------
    CommSystem
    """
    model = CommSystem(
        channel_params=cfg.channel,
        model_params=cfg.model,
    ).to(device)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[Model] Trainable parameters: {total_params:,}")
    return model
