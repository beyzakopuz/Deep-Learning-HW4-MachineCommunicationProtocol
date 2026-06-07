"""
plot.py
=======
Plotting utilities for the learned AWGN communication protocol.
"""

import argparse
import json
import math
import os

import matplotlib
matplotlib.use("Agg")           # headless backend — no display needed
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np


# --------------------------------------------------------------------------- #
#  Style constants                                                             #
# --------------------------------------------------------------------------- #

BLUE    = "#378ADD"
ORANGE  = "#D85A30"
GREEN   = "#1D9E75"
AMBER   = "#BA7517"
PURPLE  = "#7F77DD"
GRAY    = "#888780"
RED_MK  = "#E24B4A"

GRID_ALPHA  = 0.15
LINE_WIDTH  = 1.8
MARKER_SIZE = 3


def _style_ax(ax: plt.Axes, xlabel: str = "", ylabel: str = "") -> None:
    """Apply consistent styling to a single Axes object."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(GRAY)
    ax.spines["bottom"].set_color(GRAY)
    ax.tick_params(colors=GRAY, labelsize=9)
    ax.grid(True, color=GRAY, alpha=GRID_ALPHA, linestyle="--", linewidth=0.7)
    ax.set_xlabel(xlabel, fontsize=10, color=GRAY, labelpad=6)
    ax.set_ylabel(ylabel, fontsize=10, color=GRAY, labelpad=6)


# --------------------------------------------------------------------------- #
#  Individual panels                                                           #
# --------------------------------------------------------------------------- #

def plot_loss(ax: plt.Axes, history: dict) -> None:
    """
    Plot training and validation cross-entropy loss.

    Parameters
    ----------
    ax : plt.Axes
    history : dict   (keys: epoch, train_loss, val_loss)
    """
    epochs = history["epoch"]
    ax.plot(epochs, history["train_loss"], color=BLUE,   lw=LINE_WIDTH,
            marker="o", markersize=MARKER_SIZE, label="Train loss")
    ax.plot(epochs, history["val_loss"],   color=ORANGE, lw=LINE_WIDTH,
            marker="s", markersize=MARKER_SIZE, label="Val loss")

    # Mark the best epoch
    best_idx = int(np.argmin(history["val_loss"]))
    best_ep  = epochs[best_idx]
    best_v   = history["val_loss"][best_idx]
    ax.axvline(best_ep, color=RED_MK, linestyle="--", linewidth=1.0, alpha=0.7,
               label=f"Best epoch ({best_ep})")
    ax.annotate(f"{best_v:.4f}",
                xy=(best_ep, best_v),
                xytext=(best_ep + 0.4, best_v * 1.15),
                fontsize=8, color=RED_MK,
                arrowprops=dict(arrowstyle="-", color=RED_MK, lw=0.8))

    _style_ax(ax, xlabel="Epoch", ylabel="Cross-entropy loss")
    ax.set_title("Loss curves", fontsize=11, fontweight="medium", color="black", pad=8)
    ax.legend(fontsize=8, framealpha=0.6)


def plot_ser(ax: plt.Axes, history: dict) -> None:
    """
    Plot train SER, val SER, and val MER over epochs.

    Parameters
    ----------
    ax : plt.Axes
    history : dict   (keys: epoch, train_ser, val_ser, val_mer)
    """
    epochs = history["epoch"]
    ax.plot(epochs, history["train_ser"], color=BLUE,   lw=LINE_WIDTH,
            marker="o", markersize=MARKER_SIZE, label="Train SER")
    ax.plot(epochs, history["val_ser"],   color=GREEN,  lw=LINE_WIDTH,
            marker="s", markersize=MARKER_SIZE, label="Val SER")
    ax.plot(epochs, history["val_mer"],   color=AMBER,  lw=LINE_WIDTH,
            marker="^", markersize=MARKER_SIZE, linestyle="--", label="Val MER")

    best_idx = int(np.argmin(history["val_ser"]))
    best_ep  = epochs[best_idx]
    ax.axvline(best_ep, color=RED_MK, linestyle="--", linewidth=1.0, alpha=0.7,
               label=f"Best epoch ({best_ep})")

    _style_ax(ax, xlabel="Epoch", ylabel="Error rate")
    ax.set_title("SER / MER over training", fontsize=11, fontweight="medium",
                 color="black", pad=8)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1.0, decimals=1))
    ax.legend(fontsize=8, framealpha=0.6)


def plot_snr_sweep(ax: plt.Axes, sweep: list[dict]) -> None:
    """
    Plot SER and MER vs SNR (dB) from the noise sweep.

    Parameters
    ----------
    ax : plt.Axes
    sweep : list of dicts  (keys: snr_db, ser, mer, sigma2)
    """
    snr   = [d["snr_db"] for d in sweep]
    ser   = [d["ser"]    for d in sweep]
    mer   = [d["mer"]    for d in sweep]

    ax.plot(snr, ser, color=PURPLE, lw=LINE_WIDTH,
            marker="o", markersize=MARKER_SIZE, label="SER")
    ax.plot(snr, mer, color=ORANGE, lw=LINE_WIDTH,
            marker="^", markersize=MARKER_SIZE, linestyle="--", label="MER")

    # Vertical line at training noise level: σ²=0.25 → SNR=6.02 dB
    train_snr = 10 * math.log10(1.0 / 0.25)
    ax.axvline(train_snr, color=GRAY, linestyle=":", linewidth=1.0, alpha=0.8,
               label=f"Training σ²=0.25 ({train_snr:.1f} dB)")

    _style_ax(ax, xlabel="SNR (dB)", ylabel="Error rate")
    ax.set_title("SER / MER vs SNR", fontsize=11, fontweight="medium",
                 color="black", pad=8)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1.0, decimals=0))
    ax.legend(fontsize=8, framealpha=0.6)
    ax.invert_xaxis()   # higher SNR (lower noise) on the left → cleaner left→right degradation read


def plot_lr(ax: plt.Axes, history: dict) -> None:
    """
    Plot the learning-rate schedule (step function).

    Parameters
    ----------
    ax : plt.Axes
    history : dict   (keys: epoch, lr)
    """
    epochs = history["epoch"]
    ax.step(epochs, history["lr"], color=BLUE, lw=LINE_WIDTH, where="post",
            label="Learning rate")
    ax.set_yscale("log")

    _style_ax(ax, xlabel="Epoch", ylabel="Learning rate")
    ax.set_title("LR schedule", fontsize=11, fontweight="medium", color="black", pad=8)
    ax.legend(fontsize=8, framealpha=0.6)


# --------------------------------------------------------------------------- #
#  Public API                                                                  #
# --------------------------------------------------------------------------- #

def save_history(history: dict, path: str = "checkpoints/history.json") -> None:
    """
    Persist training history to a JSON file.

    Parameters
    ----------
    history : dict   (as returned by train())
    path : str
    """
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(history, f, indent=2)
    print(f"[plot] History saved → {path}")


def make_dashboard(
    history: dict,
    sweep: list[dict] | None = None,
    out_path: str = "checkpoints/training_dashboard.png",
    dpi: int = 150,
) -> None:
    """
    Render and save the 2×2 training dashboard.

    Parameters
    ----------
    history : dict
        Training history from train().  Required keys:
        epoch, train_loss, val_loss, train_ser, val_ser, val_mer, lr.
    sweep : list[dict] | None
        Noise-sweep results from test.evaluate_at_noise().
        If None, the bottom-left panel is skipped.
    out_path : str
        File path for the saved PNG.
    dpi : int
        Output resolution.
    """
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    fig.patch.set_facecolor("white")

    plot_loss(axes[0, 0], history)
    plot_ser(axes[0, 1], history)

    if sweep is not None:
        plot_snr_sweep(axes[1, 0], sweep)
    else:
        axes[1, 0].text(0.5, 0.5, "No sweep data\nrun test.py to generate",
                        ha="center", va="center", transform=axes[1, 0].transAxes,
                        color=GRAY, fontsize=10)
        axes[1, 0].set_axis_off()

    plot_lr(axes[1, 1], history)

    fig.suptitle(
        "CS515 HW4 Part 2 — Communication protocol training dashboard",
        fontsize=12, fontweight="medium", y=1.01, color="black"
    )
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[plot] Dashboard saved → {out_path}")


# --------------------------------------------------------------------------- #
#  CLI entry point                                                             #
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate training dashboard plots from a history JSON file."
    )
    parser.add_argument("--history", type=str, default=None,
                        help="Path to history JSON (default: checkpoints/history.json).")
    parser.add_argument("--sweep",   type=str, default=None,
                        help="Path to sweep JSON produced by test.py (optional).")
    parser.add_argument("--out",     type=str, default="checkpoints/training_dashboard.png",
                        help="Output PNG path.")
    parser.add_argument("--dpi",     type=int, default=150)
    args = parser.parse_args()

    hist_path = args.history or "checkpoints/history.json"
    if not os.path.isfile(hist_path):
        raise FileNotFoundError(
            f"History file not found: {hist_path}\n"
            "Train first (python main.py --mode train) then run this script."
        )

    with open(hist_path) as f:
        history = json.load(f)

    sweep = None
    if args.sweep and os.path.isfile(args.sweep):
        with open(args.sweep) as f:
            sweep = json.load(f)
        print(f"[plot] Loaded sweep data from {args.sweep}")

    make_dashboard(history, sweep=sweep, out_path=args.out, dpi=args.dpi)