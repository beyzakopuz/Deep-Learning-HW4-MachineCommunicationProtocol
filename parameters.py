"""
parameters.py
=============
Central configuration for the learned interactive AWGN communication protocol.
All hyperparameters are defined here and imported by other modules.
"""

from dataclasses import dataclass, field
import torch


@dataclass
class ChannelParams:
    """Parameters that define the AWGN channel and the communication protocol."""

    # ----- Symbol alphabet & message structure -----
    alphabet_size: int = 8          # |S_0| = 8  →  symbols drawn from {1, ..., 8}
    message_length: int = 4         # Each message m is a sequence of 4 symbols

    # ----- Communication rounds -----
    num_rounds: int = 4             # T = 4 interactive rounds (as per assignment)

    # ----- Channel noise -----
    noise_variance: float = 0.25    # σ² = 0.25  →  ε ~ N(0, σ²·I)

    # ----- Power constraint -----
    # Per-round average power: E[||x^(t)||²] ≤ 1
    power_constraint: float = 1.0

    # ----- Coded symbol dimension -----
    # Each coded symbol x^(t) is a scalar per message position (d=1)
    # So x^(t) ∈ R^4 (one per symbol in the message)
    coded_dim: int = 1              # Dimension of each coded scalar

    # ----- Feedback dimension -----
    # Simple relay: feedback = noisy received symbols → same dim as coded signal
    feedback_dim: int = 1           # k = 1 per symbol position


@dataclass
class ModelParams:
    """Transformer architecture hyperparameters for both TX encoder and RX decoder."""

    # ----- Embedding / model dimension -----
    d_model: int = 64               # dmodel for transformer token dimension

    # ----- Transformer depth -----
    num_layers: int = 2             # Number of stacked transformer blocks (L)

    # ----- Multi-head attention -----
    num_heads: int = 4              # Number of attention heads

    # ----- Feed-forward network hidden dim -----
    ffn_dim: int = 128              # Inner dimension of the FFN sub-layer

    # ----- Dropout -----
    dropout: float = 0.1

    # ----- MLP dimensions (pre/post transformer) -----
    # Encoder pre-processing MLP: raw features → d_model
    encoder_mlp_hidden: int = 64
    # Encoder output MLP: d_model → coded_dim  (with power normalisation)
    decoder_mlp_hidden: int = 64


@dataclass
class TrainParams:
    """Training loop hyperparameters."""

    # ----- Data -----
    batch_size: int = 256
    # 300 batches × 256 samples = 76,800 samples per epoch — enough gradient signal
    # without making each epoch too slow on CPU (~20-30s vs ~200s with 1000 batches).
    num_train_batches: int = 300
    # High ceiling — early stopping will kick in well before this limit.
    num_epochs: int = 30

    # ----- Optimiser -----
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    optimizer: str = "adamw"        # "adam" or "adamw"

    # ----- LR scheduler -----
    use_scheduler: bool = True
    scheduler_patience: int = 5     # ReduceLROnPlateau patience
    scheduler_factor: float = 0.5
    min_lr: float = 1e-5

    # ----- Early stopping -----
    # Stop training if val_loss does not improve for `early_stop_patience` consecutive
    # validation epochs. Set to 0 to disable early stopping entirely.
    early_stop_patience: int = 15
    # Minimum absolute improvement in val_loss that counts as "better".
    # Prevents stopping on noise-level fluctuations (e.g. 0.0195 vs 0.0196).
    early_stop_min_delta: float = 1e-4

    # ----- Logging -----
    log_every: int = 100            # Print loss every N batches
    eval_every: int = 1             # Evaluate on validation set every N epochs

    # ----- Checkpointing -----
    checkpoint_dir: str = "checkpoints"
    best_model_name: str = "best_model.pt"

    # ----- Reproducibility -----
    seed: int = 42


@dataclass
class TestParams:
    """Evaluation / test hyperparameters."""

    batch_size: int = 512
    num_test_batches: int = 200     # Number of batches to evaluate over
    checkpoint_path: str = "checkpoints/best_model.pt"


@dataclass
class Config:
    """Top-level config that aggregates all parameter groups."""

    channel: ChannelParams = field(default_factory=ChannelParams)
    model: ModelParams = field(default_factory=ModelParams)
    train: TrainParams = field(default_factory=TrainParams)
    test: TestParams = field(default_factory=TestParams)

    # ----- Device -----
    device: str = field(default_factory=lambda: (
        "cuda" if torch.cuda.is_available() else "cpu"
    ))

    def __post_init__(self):
        """Derived / sanity-checked values."""
        # Number of distinct messages: alphabet_size ^ message_length
        self.num_messages = self.channel.alphabet_size ** self.channel.message_length
        print(f"[Config] Device         : {self.device}")
        print(f"[Config] Total messages : {self.num_messages:,}")
        print(f"[Config] Rounds T       : {self.channel.num_rounds}")
        print(f"[Config] Noise σ²       : {self.channel.noise_variance}")


# --------------------------------------------------------------------------- #
# Singleton — import `cfg` anywhere to get the shared configuration object    #
# --------------------------------------------------------------------------- #
cfg = Config()