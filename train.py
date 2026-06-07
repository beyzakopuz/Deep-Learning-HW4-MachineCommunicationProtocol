"""
train.py
========
Training loop for the learned interactive AWGN communication protocol.

The loop:
  1. Sample a batch of random messages.
  2. Run the CommSystem forward pass (T rounds of TX → channel → RX).
  3. Compute cross-entropy loss over all message positions.
  4. Backpropagate and update weights with AdamW.
  5. Validate on a held-out stream every ``eval_every`` epochs.
  6. Save the best checkpoint (lowest validation loss).
  7. Stop early if val_loss has not improved by at least ``early_stop_min_delta``
     for ``early_stop_patience`` consecutive validation epochs.
"""

import os
import math
import time
import torch
import torch.nn as nn

from parameters import cfg
from model import CommSystem, build_model
from dataset import get_dataloader


# --------------------------------------------------------------------------- #
#  Loss helper                                                                 #
# --------------------------------------------------------------------------- #

def compute_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    criterion: nn.CrossEntropyLoss,
) -> torch.Tensor:
    """
    Compute cross-entropy loss over all symbol positions.

    Parameters
    ----------
    logits : Tensor, shape (batch, L, alphabet_size)
    labels : Tensor (long), shape (batch, L)
        True symbol indices in [0, alphabet_size).
    criterion : nn.CrossEntropyLoss

    Returns
    -------
    loss : scalar Tensor
    """
    B, L, A = logits.shape
    # Reshape for CrossEntropyLoss: (B*L, A) vs (B*L,)
    loss = criterion(logits.reshape(B * L, A), labels.reshape(B * L))
    return loss


def symbol_error_rate(logits: torch.Tensor, labels: torch.Tensor) -> float:
    """
    Compute the symbol error rate (SER): fraction of incorrectly decoded symbols.

    Parameters
    ----------
    logits : Tensor, shape (batch, L, alphabet_size)
    labels : Tensor (long), shape (batch, L)

    Returns
    -------
    ser : float
    """
    preds = logits.argmax(dim=-1)          # (B, L)
    correct = (preds == labels).float()
    return 1.0 - correct.mean().item()


def message_error_rate(logits: torch.Tensor, labels: torch.Tensor) -> float:
    """
    Compute the message error rate (MER): fraction of messages with ≥1 wrong symbol.

    Parameters
    ----------
    logits : Tensor, shape (batch, L, alphabet_size)
    labels : Tensor (long), shape (batch, L)

    Returns
    -------
    mer : float
    """
    preds = logits.argmax(dim=-1)          # (B, L)
    all_correct = (preds == labels).all(dim=-1)   # (B,)
    return 1.0 - all_correct.float().mean().item()


# --------------------------------------------------------------------------- #
#  Optimiser factory                                                           #
# --------------------------------------------------------------------------- #

def build_optimizer(model: nn.Module) -> torch.optim.Optimizer:
    """
    Create the optimiser specified in ``cfg.train``.

    Parameters
    ----------
    model : nn.Module

    Returns
    -------
    torch.optim.Optimizer
    """
    tp = cfg.train
    if tp.optimizer.lower() == "adamw":
        return torch.optim.AdamW(
            model.parameters(),
            lr=tp.learning_rate,
            weight_decay=tp.weight_decay,
        )
    elif tp.optimizer.lower() == "adam":
        return torch.optim.Adam(
            model.parameters(),
            lr=tp.learning_rate,
            weight_decay=tp.weight_decay,
        )
    else:
        raise ValueError(f"Unknown optimizer: {tp.optimizer}")


# --------------------------------------------------------------------------- #
#  Validation                                                                  #
# --------------------------------------------------------------------------- #

@torch.no_grad()
def validate(
    model: CommSystem,
    criterion: nn.CrossEntropyLoss,
    device: torch.device,
    num_batches: int = 50,
) -> dict:
    """
    Evaluate the model on a freshly generated validation set.

    Parameters
    ----------
    model : CommSystem
    criterion : nn.CrossEntropyLoss
    device : torch.device
    num_batches : int
        Number of batches to average over.

    Returns
    -------
    metrics : dict with keys 'loss', 'ser', 'mer'
    """
    model.eval()
    val_loader = get_dataloader(
        batch_size=cfg.train.batch_size,
        num_batches=num_batches,
        seed=999,  # fixed seed for reproducible validation
    )

    total_loss, total_ser, total_mer = 0.0, 0.0, 0.0
    count = 0

    for labels, one_hot in val_loader:
        labels  = labels.to(device)
        one_hot = one_hot.to(device)

        logits = model(one_hot)
        loss   = compute_loss(logits, labels, criterion)

        total_loss += loss.item()
        total_ser  += symbol_error_rate(logits, labels)
        total_mer  += message_error_rate(logits, labels)
        count += 1

    model.train()
    return {
        "loss": total_loss / count,
        "ser":  total_ser  / count,
        "mer":  total_mer  / count,
    }


# --------------------------------------------------------------------------- #
#  Main training function                                                      #
# --------------------------------------------------------------------------- #

def train(model: CommSystem | None = None) -> CommSystem:
    """
    Train the end-to-end communication system.

    Parameters
    ----------
    model : CommSystem | None
        Pass a pre-built model to continue training; otherwise a fresh one is
        created from ``parameters.cfg``.

    Returns
    -------
    model : CommSystem
        The trained model (best weights loaded from checkpoint).
    """
    tp = cfg.train
    device = torch.device(cfg.device)

    # ----- Model -----
    if model is None:
        model = build_model(device)

    # ----- Criterion -----
    criterion = nn.CrossEntropyLoss()

    # ----- Optimiser -----
    optimizer = build_optimizer(model)

    # ----- LR Scheduler -----
    scheduler = None
    if tp.use_scheduler:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=tp.scheduler_factor,
            patience=tp.scheduler_patience,
            min_lr=tp.min_lr,
        )

    # ----- Checkpoint directory -----
    os.makedirs(tp.checkpoint_dir, exist_ok=True)
    best_ckpt_path = os.path.join(tp.checkpoint_dir, tp.best_model_name)

    best_val_loss     = math.inf
    global_step       = 0
    epochs_no_improve = 0          # consecutive epochs without meaningful improvement
    stopped_early     = False

    # History — populated each epoch, returned at the end for plotting
    history: dict[str, list] = {
        "epoch":      [],
        "train_loss": [],
        "train_ser":  [],
        "val_loss":   [],
        "val_ser":    [],
        "val_mer":    [],
        "lr":         [],
    }

    es_enabled = tp.early_stop_patience > 0
    es_tag = (
        f"patience={tp.early_stop_patience}, min_delta={tp.early_stop_min_delta}"
        if es_enabled else "disabled"
    )

    print(f"\n{'='*60}")
    print(f"  Training  |  max_epochs={tp.num_epochs}  |  device={device}")
    print(f"  Early stopping: {es_tag}")
    print(f"{'='*60}\n")

    for epoch in range(1, tp.num_epochs + 1):
        model.train()
        epoch_loss = 0.0
        epoch_ser  = 0.0
        t0 = time.time()

        train_loader = get_dataloader(
            batch_size=tp.batch_size,
            num_batches=tp.num_train_batches,
            seed=cfg.train.seed + epoch,  # different seed each epoch
        )

        for batch_idx, (labels, one_hot) in enumerate(train_loader):
            labels  = labels.to(device)
            one_hot = one_hot.to(device)

            # Forward
            logits = model(one_hot)
            loss   = compute_loss(logits, labels, criterion)

            # Backward
            optimizer.zero_grad()
            loss.backward()
            # Gradient clipping for stability
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            epoch_loss += loss.item()
            epoch_ser  += symbol_error_rate(logits, labels)
            global_step += 1

            if (batch_idx + 1) % tp.log_every == 0:
                avg_loss = epoch_loss / (batch_idx + 1)
                avg_ser  = epoch_ser  / (batch_idx + 1)
                lr_now   = optimizer.param_groups[0]["lr"]
                print(
                    f"  Epoch [{epoch:>3}/{tp.num_epochs}] "
                    f"Step [{batch_idx+1:>5}/{tp.num_train_batches}] | "
                    f"Loss: {avg_loss:.4f}  SER: {avg_ser:.4f}  LR: {lr_now:.2e}"
                )

        # ----- End of epoch: validation -----
        if epoch % tp.eval_every == 0:
            val_metrics = validate(model, criterion, device)
            elapsed = time.time() - t0

            # Early-stopping counter status tag
            es_status = (
                f"  [no-improve: {epochs_no_improve}/{tp.early_stop_patience}]"
                if es_enabled else ""
            )
            print(
                f"\n>>> Epoch {epoch:>3} | "
                f"Val Loss: {val_metrics['loss']:.4f}  "
                f"Val SER:  {val_metrics['ser']:.4f}  "
                f"Val MER:  {val_metrics['mer']:.4f}  "
                f"[{elapsed:.1f}s]{es_status}\n"
            )

            if scheduler is not None:
                scheduler.step(val_metrics["loss"])

            # ---- Record history ----
            history["epoch"].append(epoch)
            history["train_loss"].append(epoch_loss / tp.num_train_batches)
            history["train_ser"].append(epoch_ser  / tp.num_train_batches)
            history["val_loss"].append(val_metrics["loss"])
            history["val_ser"].append(val_metrics["ser"])
            history["val_mer"].append(val_metrics["mer"])
            history["lr"].append(optimizer.param_groups[0]["lr"])

            # ---- Checkpoint & early-stopping bookkeeping ----
            improved = val_metrics["loss"] < best_val_loss - tp.early_stop_min_delta

            if improved:
                best_val_loss = val_metrics["loss"]
                epochs_no_improve = 0
                torch.save(
                    {
                        "epoch":               epoch,
                        "model_state_dict":    model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "val_loss":            best_val_loss,
                        "val_ser":             val_metrics["ser"],
                        "val_mer":             val_metrics["mer"],
                    },
                    best_ckpt_path,
                )
                print(f"  [Checkpoint] Best model saved (val_loss={best_val_loss:.4f})\n")
            else:
                epochs_no_improve += 1
                if es_enabled and epochs_no_improve >= tp.early_stop_patience:
                    print(
                        f"  [Early stopping] No improvement for "
                        f"{tp.early_stop_patience} epochs. "
                        f"Best val_loss: {best_val_loss:.4f}\n"
                    )
                    stopped_early = True
                    break

    stop_reason = "early stopping" if stopped_early else f"reached {tp.num_epochs} epochs"
    print(f"\n{'='*60}")
    print(f"  Training complete ({stop_reason}).")
    print(f"  Best val loss: {best_val_loss:.4f}")
    print(f"  Checkpoint: {best_ckpt_path}")
    print(f"{'='*60}\n")

    # Persist history for offline plotting
    try:
        from plot import save_history
        save_history(history, path=os.path.join(tp.checkpoint_dir, "history.json"))
    except ImportError:
        pass  # plot.py not present; skip silently

    # Load best weights
    checkpoint = torch.load(best_ckpt_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model, history


if __name__ == "__main__":
    torch.manual_seed(cfg.train.seed)
    _model, _history = train()