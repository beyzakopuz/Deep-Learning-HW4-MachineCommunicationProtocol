"""
test.py
=======
Evaluation script for the learned interactive AWGN communication protocol.

Metrics reported
----------------
* Symbol Error Rate (SER)  – fraction of wrongly decoded individual symbols.
* Message Error Rate (MER) – fraction of messages with at least one wrong symbol.
* Cross-entropy loss       – standard classification loss.
* Per-position accuracy    – breakdown of accuracy at each of the L symbol positions.
"""

import argparse
import math
import os

import torch
import torch.nn as nn

from parameters import cfg
from model import CommSystem, build_model
from dataset import get_dataloader
from train import compute_loss, symbol_error_rate, message_error_rate


# --------------------------------------------------------------------------- #
#  Noise-sweep helper                                                          #
# --------------------------------------------------------------------------- #

@torch.no_grad()
def evaluate_at_noise(
    model: CommSystem,
    criterion: nn.CrossEntropyLoss,
    noise_variance: float,
    device: torch.device,
    num_batches: int,
    batch_size: int,
) -> dict:
    """
    Evaluate model performance at a specific channel noise level.

    Temporarily overrides ``model.noise_variance`` during evaluation.

    Parameters
    ----------
    model : CommSystem
    criterion : nn.CrossEntropyLoss
    noise_variance : float
        σ² value to use for the AWGN channel.
    device : torch.device
    num_batches : int
    batch_size : int

    Returns
    -------
    metrics : dict with keys 'loss', 'ser', 'mer', 'snr_db'
    """
    original_nv = model.noise_variance
    model.noise_variance = noise_variance

    loader = get_dataloader(batch_size=batch_size, num_batches=num_batches, seed=42)

    total_loss, total_ser, total_mer = 0.0, 0.0, 0.0
    count = 0

    for labels, one_hot in loader:
        labels  = labels.to(device)
        one_hot = one_hot.to(device)

        logits = model(one_hot)
        total_loss += compute_loss(logits, labels, criterion).item()
        total_ser  += symbol_error_rate(logits, labels)
        total_mer  += message_error_rate(logits, labels)
        count += 1

    model.noise_variance = original_nv

    # SNR (dB) relative to unit power constraint
    snr_db = 10 * math.log10(1.0 / (noise_variance + 1e-12))
    return {
        "loss":   total_loss / count,
        "ser":    total_ser  / count,
        "mer":    total_mer  / count,
        "snr_db": snr_db,
        "sigma2": noise_variance,
    }


# --------------------------------------------------------------------------- #
#  Per-position accuracy                                                       #
# --------------------------------------------------------------------------- #

@torch.no_grad()
def per_position_accuracy(
    model: CommSystem,
    device: torch.device,
    num_batches: int,
    batch_size: int,
) -> list[float]:
    """
    Compute per-symbol-position accuracy.

    Parameters
    ----------
    model : CommSystem
    device : torch.device
    num_batches : int
    batch_size : int

    Returns
    -------
    accuracies : list of float, length = message_length
        accuracy[i] = fraction of correct predictions at position i.
    """
    L = cfg.channel.message_length
    loader = get_dataloader(batch_size=batch_size, num_batches=num_batches, seed=77)

    correct = torch.zeros(L)
    total   = 0

    for labels, one_hot in loader:
        labels  = labels.to(device)
        one_hot = one_hot.to(device)

        logits = model(one_hot)
        preds  = logits.argmax(dim=-1)   # (B, L)

        correct += (preds == labels).float().sum(dim=0).cpu()
        total   += labels.shape[0]

    return (correct / total).tolist()


# --------------------------------------------------------------------------- #
#  Main evaluation function                                                    #
# --------------------------------------------------------------------------- #

@torch.no_grad()
def test(checkpoint_path: str | None = None, model: CommSystem | None = None) -> dict:
    """
    Run the full test evaluation suite.

    Parameters
    ----------
    checkpoint_path : str | None
        Path to a saved checkpoint.  Falls back to ``cfg.test.checkpoint_path``
        if ``None``.
    model : CommSystem | None
        If provided, this model is used directly (checkpoint loading skipped).

    Returns
    -------
    results : dict
        Dictionary with all computed metrics.
    """
    tp = cfg.test
    device = torch.device(cfg.device)

    # ----- Load model -----
    if model is None:
        model = build_model(device)
        ckpt_path = checkpoint_path or tp.checkpoint_path
        if not os.path.isfile(ckpt_path):
            raise FileNotFoundError(
                f"Checkpoint not found: {ckpt_path}\n"
                "Run training first (python train.py or python main.py --mode train)."
            )
        checkpoint = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        print(f"[Test] Loaded checkpoint: {ckpt_path}")
        print(f"       (saved at epoch {checkpoint.get('epoch', '?')}, "
              f"val_loss={checkpoint.get('val_loss', float('nan')):.4f})")

    model.eval()
    criterion = nn.CrossEntropyLoss()

    print(f"\n{'='*60}")
    print("  EVALUATION RESULTS")
    print(f"{'='*60}")

    # ---- 1. Default noise (σ² = cfg) ----
    print(f"\n[1] Performance at training noise  σ² = {cfg.channel.noise_variance}")
    main_metrics = evaluate_at_noise(
        model, criterion,
        noise_variance=cfg.channel.noise_variance,
        device=device,
        num_batches=tp.num_test_batches,
        batch_size=tp.batch_size,
    )
    print(f"    Loss : {main_metrics['loss']:.4f}")
    print(f"    SER  : {main_metrics['ser']:.4f}  ({main_metrics['ser']*100:.2f}%)")
    print(f"    MER  : {main_metrics['mer']:.4f}  ({main_metrics['mer']*100:.2f}%)")

    # ---- 2. Noise sweep ----
    print("\n[2] Performance across noise levels (σ²):")
    noise_levels = [0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0]
    sweep_results = []
    header = f"  {'σ²':>6}  {'SNR(dB)':>8}  {'SER':>8}  {'MER':>8}  {'Loss':>8}"
    print(header)
    print("  " + "-" * (len(header) - 2))
    for nv in noise_levels:
        res = evaluate_at_noise(
            model, criterion,
            noise_variance=nv,
            device=device,
            num_batches=50,
            batch_size=tp.batch_size,
        )
        print(
            f"  {nv:>6.3f}  {res['snr_db']:>8.2f}  "
            f"{res['ser']:>8.4f}  {res['mer']:>8.4f}  {res['loss']:>8.4f}"
        )
        sweep_results.append(res)

    # ---- 3. Per-position accuracy ----
    print("\n[3] Per-symbol-position accuracy:")
    pos_acc = per_position_accuracy(
        model, device, num_batches=tp.num_test_batches, batch_size=tp.batch_size
    )
    for i, acc in enumerate(pos_acc):
        bar_len = int(acc * 30)
        bar = "█" * bar_len + "░" * (30 - bar_len)
        print(f"    Position {i}: [{bar}]  {acc*100:.2f}%")

    print(f"\n{'='*60}\n")

    results = {
        "main": main_metrics,
        "sweep": sweep_results,
        "per_position_accuracy": pos_acc,
    }
    return results


# --------------------------------------------------------------------------- #
#  CLI entry point                                                             #
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate the communication protocol model.")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to model checkpoint (defaults to cfg.test.checkpoint_path).",
    )
    args = parser.parse_args()
    test(checkpoint_path=args.checkpoint)
