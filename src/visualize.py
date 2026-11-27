import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from sklearn.metrics import confusion_matrix


def _ensure_parent_dir(save_path: str) -> None:
    dir_name = os.path.dirname(save_path)
    if dir_name:
        Path(dir_name).mkdir(parents=True, exist_ok=True)


def denormalize_image(
    tensor: torch.Tensor,
    mean: Tuple[float, float, float] = (0.4914, 0.4822, 0.4465),
    std: Tuple[float, float, float] = (0.2470, 0.2435, 0.2616),
) -> np.ndarray:
    """Chuyển tensor ảnh đã Normalize dạng (C, H, W) về mảng ảnh RGB [0, 1] dạng (H, W, C)."""
    img = tensor.detach().cpu().clone()
    mean_t = torch.tensor(mean).view(-1, 1, 1)
    std_t = torch.tensor(std).view(-1, 1, 1)
    img = img * std_t + mean_t
    img = torch.clamp(img, 0.0, 1.0)
    return img.permute(1, 2, 0).numpy()


def plot_sample_grid(
    images: torch.Tensor,
    labels: torch.Tensor,
    class_names: Sequence[str],
    save_path: str = "outputs/figures/dataloader_samples.png",
    mean: Tuple[float, float, float] = (0.4914, 0.4822, 0.4465),
    std: Tuple[float, float, float] = (0.2470, 0.2435, 0.2616),
    max_samples: int = 16,
    title: str = "CIFAR-10 Samples After DataLoader",
) -> None:
    """Vẽ lưới ảnh mẫu và nhãn sau DataLoader để kiểm tra trực quan (Sanity Check)."""
    _ensure_parent_dir(save_path)
    n = min(max_samples, images.size(0))
    cols = 4
    rows = math.ceil(n / cols)

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.4, rows * 2.4))
    axes_flat = np.atleast_1d(axes).ravel()

    for idx in range(rows * cols):
        ax = axes_flat[idx]
        if idx < n:
            img_np = denormalize_image(images[idx], mean=mean, std=std)
            cls_idx = int(labels[idx].item())
            cls_name = class_names[cls_idx] if cls_idx < len(class_names) else str(cls_idx)
            ax.imshow(img_np)
            ax.set_title(f"{cls_idx}: {cls_name}", fontsize=9)
        ax.axis("off")

    fig.suptitle(title, fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_learning_curves(
    history: Dict[str, Any],
    save_path: str = "outputs/figures/learning_curves.png",
    title: str = "Train vs Validation Curves",
) -> None:
    """Vẽ và lưu biểu đồ đường Loss, Accuracy và Learning Rate Schedule."""
    if not history.get("train_loss"):
        return

    _ensure_parent_dir(save_path)
    epochs = range(1, len(history["train_loss"]) + 1)

    has_lr = "lr" in history and len(history["lr"]) == len(history["train_loss"])
    num_plots = 3 if has_lr else 2
    fig, axes = plt.subplots(1, num_plots, figsize=(16, 4.5) if has_lr else (12, 4.5))

    axes[0].plot(epochs, history["train_loss"], label="Train Loss", marker="o", markersize=3)
    axes[0].plot(epochs, history["val_loss"], label="Val Loss", marker="s", markersize=3)
    axes[0].set_title(f"{title} - Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].legend()
    axes[0].grid(True, linestyle="--", alpha=0.5)

    axes[1].plot(epochs, history["train_acc"], label="Train Acc (%)", marker="o", markersize=3)
    axes[1].plot(epochs, history["val_acc"], label="Val Acc (%)", marker="s", markersize=3)
    axes[1].set_title(f"{title} - Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].legend()
    axes[1].grid(True, linestyle="--", alpha=0.5)

    if has_lr:
        axes[2].plot(epochs, history["lr"], label="Learning Rate", color="tab:green", marker="^", markersize=3)
        axes[2].set_title(f"{title} - LR Schedule")
        axes[2].set_xlabel("Epoch")
        axes[2].set_ylabel("Learning Rate")
        if all(lr > 0 for lr in history["lr"]):
            axes[2].set_yscale("log")
        axes[2].legend()
        axes[2].grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_confusion_matrix(
    y_true: List[int],
    y_pred: List[int],
    class_names: Optional[Sequence[str]] = None,
    save_path: str = "outputs/figures/confusion_matrix.png",
    title: str = "Confusion Matrix on Test Set",
) -> None:
    """Vẽ và lưu ma trận nhầm lẫn (Confusion Matrix) trên tập Test."""
    _ensure_parent_dir(save_path)
    cm = confusion_matrix(y_true, y_pred)

    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names if class_names else "auto",
        yticklabels=class_names if class_names else "auto",
        ax=ax,
    )
    ax.set_title(title)
    ax.set_xlabel("Nhãn dự đoán (Predicted)")
    ax.set_ylabel("Nhãn thực tế (True)")
    plt.xticks(rotation=35, ha="right")
    plt.yticks(rotation=0)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_per_class_accuracy(
    per_class_acc: Dict[str, float],
    save_path: str = "outputs/figures/per_class_accuracy.png",
    title: str = "Per-Class Accuracy on Test Set",
) -> None:
    """Vẽ biểu đồ cột độ chính xác từng lớp (Per-Class Accuracy) trên tập Test."""
    _ensure_parent_dir(save_path)
    classes = list(per_class_acc.keys())
    accs = [per_class_acc[c] for c in classes]
    mean_acc = float(np.mean(accs)) if accs else 0.0

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(classes, accs, color="steelblue", edgecolor="black", alpha=0.85)
    ax.axhline(mean_acc, color="crimson", linestyle="--", linewidth=1.5, label=f"Mean: {mean_acc:.2f}%")

    for bar, val in zip(bars, accs):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 1.0,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )

    ax.set_ylim(0, 108)
    ax.set_ylabel("Accuracy (%)")
    ax.set_xlabel("Lớp (CIFAR-10)")
    ax.set_title(title)
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.xticks(rotation=30, ha="right")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_misclassified_samples(
    mistakes: List[Dict[str, Any]],
    class_names: Sequence[str],
    save_path: str = "outputs/figures/misclassified_samples.png",
    mean: Tuple[float, float, float] = (0.4914, 0.4822, 0.4465),
    std: Tuple[float, float, float] = (0.2470, 0.2435, 0.2616),
    title: str = "Misclassified Test Samples",
) -> None:
    """Vẽ lưới các mẫu dự đoán sai trên tập Test kèm nhãn thực, nhãn đoán và xác suất."""
    if not mistakes:
        return

    _ensure_parent_dir(save_path)
    n = len(mistakes)
    cols = 4
    rows = math.ceil(n / cols)

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.8, rows * 2.8))
    axes_flat = np.atleast_1d(axes).ravel()

    for idx in range(rows * cols):
        ax = axes_flat[idx]
        if idx < n:
            item = mistakes[idx]
            img_np = denormalize_image(item["image"], mean=mean, std=std)
            true_name = class_names[item["true"]]
            pred_name = class_names[item["pred"]]
            ax.imshow(img_np)
            ax.set_title(
                f"T: {true_name}\nP: {pred_name} ({item['confidence']:.1f}%)",
                fontsize=8.5,
                color="darkred",
            )
        ax.axis("off")

    fig.suptitle(title, fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_lr_sweep(
    lrs: Sequence[float],
    val_accs: Sequence[float],
    val_losses: Sequence[float],
    save_path: str = "outputs/figures/lr_sweep.png",
    title: str = "Learning Rate Sweep (Log Scale - ResNet-18)",
) -> None:
    """Vẽ đồ thị quét 5 giá trị Learning Rate theo thang log trên tập Validation."""
    _ensure_parent_dir(save_path)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(lrs, val_accs, marker="o", linewidth=2, color="tab:blue")
    axes[0].set_xscale("log")
    axes[0].set_xlabel("Learning Rate (log scale)")
    axes[0].set_ylabel("Best Validation Accuracy (%)")
    axes[0].set_title(f"{title} - Val Accuracy")
    axes[0].grid(True, which="both", linestyle="--", alpha=0.5)
    for lr, acc in zip(lrs, val_accs):
        axes[0].annotate(f"{acc:.1f}%", (lr, acc), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8.5)

    axes[1].plot(lrs, val_losses, marker="s", linewidth=2, color="tab:orange")
    axes[1].set_xscale("log")
    axes[1].set_xlabel("Learning Rate (log scale)")
    axes[1].set_ylabel("Best Validation Loss")
    axes[1].set_title(f"{title} - Val Loss")
    axes[1].grid(True, which="both", linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_ablation_comparison(
    labels: Sequence[str],
    means: Sequence[float],
    stds: Sequence[float],
    save_path: str = "outputs/figures/ablation_comparison.png",
    title: str = "ResNet-18 Ablation Study (Test Accuracy Mean ± Std)",
) -> None:
    """Vẽ biểu đồ cột kèm thanh sai số (mean ± std) so sánh các cấu hình ablation."""
    _ensure_parent_dir(save_path)
    x = np.arange(len(labels))
    colors = ["tab:green" if i == 0 else "steelblue" for i in range(len(labels))]

    fig, ax = plt.subplots(figsize=(11, 5.5))
    bars = ax.bar(x, means, yerr=stds, capsize=5, color=colors, edgecolor="black", alpha=0.88)

    for bar, m, s in zip(bars, means, stds):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            m + s + 1.2,
            f"{m:.2f}±{s:.2f}%",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=22, ha="right")
    ax.set_ylim(0, min(105, max(means) + max(stds) + 12) if means else 100)
    ax.set_ylabel("Test Accuracy (%)")
    ax.set_title(title)
    ax.grid(axis="y", linestyle="--", alpha=0.45)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
