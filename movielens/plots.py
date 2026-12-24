"""Plots used in the notebooks and in the report."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

FIGURES_DIR = Path(__file__).resolve().parent.parent / "figures"


def save_figure(name):
    """Save the current figure as vector files (pdf for LaTeX, and svg)."""
    FIGURES_DIR.mkdir(exist_ok=True)
    for extension in ["pdf", "svg"]:
        plt.savefig(FIGURES_DIR / f"{name}.{extension}", bbox_inches="tight")


def plot_history(history, save_as=None):
    """Loss (left), train and test RMSE (right). No titles: the caption does that."""
    iterations = range(1, len(history["loss"]) + 1)
    _, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(iterations, history["loss"], marker="o")
    axes[0].set_xlabel("Iteration")
    axes[0].set_ylabel("Loss")
    axes[1].plot(iterations, history["train_rmse"], marker="o", label="Train RMSE")
    if history["test_rmse"]:
        axes[1].plot(iterations, history["test_rmse"], marker="s", label="Test RMSE")
    axes[1].set_xlabel("Iteration")
    axes[1].set_ylabel("RMSE")
    axes[1].legend()
    if save_as:
        save_figure(save_as)
    plt.show()
    print("loss goes down at each iteration:", all(np.diff(history["loss"]) <= 0))
