"""
main.py
=======
Entry point for the learned interactive AWGN communication protocol.

"""

import argparse
import random
import numpy as np
import torch

from parameters import cfg
from train import train
from test import test


def set_seed(seed: int) -> None:
    """
    Set random seeds for reproducibility across Python, NumPy, and PyTorch.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False


def parse_args() -> argparse.Namespace:
    """
    Parse command-line arguments.

    Returns
    -------
    argparse.Namespace
    """
    parser = argparse.ArgumentParser(
        description=(
            "CS515 HW4 Part 2 - Learned interactive AWGN communication protocol.\n"
            "Two neural networks (TX Encoder + RX Decoder) are trained end-to-end\n"
            "to communicate over T noisy rounds with noiseless feedback."
        ),
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "--mode",
        choices=["train", "test", "both"],
        default="both",
        help=(
            "train : train from scratch\n"
            "test  : evaluate a checkpoint\n"
            "both  : train then evaluate  (default)"
        ),
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to a checkpoint .pt file (used in 'test' and 'both' modes).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=cfg.train.seed,
        help=f"Global random seed (default: {cfg.train.seed}).",
    )
    return parser.parse_args()


def print_config_summary() -> None:
    ch = cfg.channel
    mp = cfg.model
    tp = cfg.train

    print("\n" + "=" * 60)
    print("  CS515 HW4 Part 2 - Communication Protocol")
    print("=" * 60)
    print(f"  Device            : {cfg.device}")
    print()
    print("  [Channel]")
    print(f"    Alphabet size   : {ch.alphabet_size}")
    print(f"    Message length  : {ch.message_length}")
    print(f"    Rounds T        : {ch.num_rounds}")
    print(f"    Noise σ²        : {ch.noise_variance}")
    print(f"    Power limit     : {ch.power_constraint}")
    print()
    print("  [Model]")
    print(f"    d_model         : {mp.d_model}")
    print(f"    Transformer L   : {mp.num_layers}")
    print(f"    Attention heads : {mp.num_heads}")
    print(f"    FFN dim         : {mp.ffn_dim}")
    print(f"    Dropout         : {mp.dropout}")
    print()
    print("  [Training]")
    print(f"    Epochs          : {tp.num_epochs}")
    print(f"    Batches/epoch   : {tp.num_train_batches}")
    print(f"    Batch size      : {tp.batch_size}")
    print(f"    Optimizer       : {tp.optimizer.upper()}")
    print(f"    LR              : {tp.learning_rate}")
    print(f"    Weight decay    : {tp.weight_decay}")
    print("=" * 60 + "\n")


def main() -> None:
    """
    Orchestrate training and/or evaluation based on CLI arguments.
    """
    args = parse_args()

    # Reproducibility
    set_seed(args.seed)

    # Summarise configuration
    print_config_summary()

    trained_model = None

    if args.mode in ("train", "both"):
        print("[main] Starting training ...\n")
        trained_model, _history = train()

    if args.mode in ("test", "both"):
        print("[main] Starting evaluation ...\n")
        if args.mode == "both" and trained_model is not None:
            # Reuse the already-trained model (best weights loaded by train())
            test(model=trained_model)
        else:
            test(checkpoint_path=args.checkpoint)

    print("[main] Done.")


if __name__ == "__main__":
    main()
