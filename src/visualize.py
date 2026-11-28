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

from src.attention_rollout import overlay_attention_map


def _ensure_parent_dir(save_path: str) -> None:
    dir_name = os.path.dirname(save_path)
    if dir_name:
        Path(dir_name).mkdir(parents=True, exist_ok=True)


def denormalize_image(
    tensor: torch.Tensor,
    mean: Tuple[float, float, float] = (0.4914, 0.4822, 0.4465),
    std: Tuple[float, float, float] = (0.2470, 0.2435, 0.2616),
) -> np.ndarray:
    """Chuyển tensor ảnh đã Normalize dạng (C, H, W) về mảng RGB [0, 1] dạng (H, W, C)."""
    img = tensor.detach().cpu().clone()
    mean_t = torch.tensor(mean, dtype=img.dtype).view(-1, 1, 1)
    std_t = torch.tensor(std, dtype=img.dtype).view(-1, 1, 1)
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
    title: str = "Samples After DataLoader",
) -> None:
    """Vẽ lưới ảnh mẫu và nhãn sau DataLoader để kiểm tra trực quan (Sanity Check 0)."""
    _ensure_parent_dir(save_path)
    n = min(max_samples, images.size(0))
    cols = 4
    rows = math.ceil(n / cols)

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.5, rows * 2.5))
    axes_flat = np.atleast_1d(axes).ravel()

    for idx in range(rows * cols):
        ax = axes_flat[idx]
        if idx < n:
            img_np = denormalize_image(images[idx], mean=mean, std=std)
            cls_idx = int(labels[idx].item())
            cls_name = class_names[cls_idx] if cls_idx < len(class_names) else str(cls_idx)
            ax.imshow(img_np)
            ax.set_title(f"{cls_idx}: {cls_name}", fontsize=8.5)
        ax.axis("off")

    fig.suptitle(title, fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_learning_curves(
    history: Dict[str, Any],
    save_path: str = "outputs/figures/learning_curves.png",
    title: str = "Train vs Validation Curves",
    show_top5: bool = False,
) -> None:
    """Vẽ và lưu biểu đồ đường Loss, Top-1 (kèm Top-5 cho CIFAR-100) và Learning Rate Schedule."""
    if not history.get("train_loss"):
        return

    _ensure_parent_dir(save_path)
    epochs = range(1, len(history["train_loss"]) + 1)

    has_lr = "lr" in history and len(history["lr"]) == len(history["train_loss"])
    num_plots = 3 if has_lr else 2
    fig, axes = plt.subplots(1, num_plots, figsize=(16, 4.5) if has_lr else (12, 4.5))

    axes[0].plot(epochs, history["train_loss"], label="Train Loss", marker="o", markersize=2.5)
    axes[0].plot(epochs, history["val_loss"], label="Val Loss", marker="s", markersize=2.5)
    axes[0].set_title(f"{title} - Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].legend()
    axes[0].grid(True, linestyle="--", alpha=0.5)

    axes[1].plot(epochs, history["train_acc"], label="Train Top-1 (%)", marker="o", markersize=2.5)
    axes[1].plot(epochs, history["val_acc"], label="Val Top-1 (%)", marker="s", markersize=2.5)
    if show_top5 and history.get("val_top5_acc"):
        axes[1].plot(
            epochs,
            history["val_top5_acc"],
            label="Val Top-5 (%)",
            linestyle="--",
            color="tab:purple",
            marker="^",
            markersize=2.5,
        )
    axes[1].set_title(f"{title} - Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].legend()
    axes[1].grid(True, linestyle="--", alpha=0.5)

    if has_lr:
        axes[2].plot(epochs, history["lr"], label="Learning Rate", color="tab:green", marker="^", markersize=2.5)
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
    """
    Vẽ và lưu ma trận nhầm lẫn trên tập Test:
    - Với <= 20 lớp (CIFAR-10): hiển thị đầy đủ số liệu từng ô và tên lớp.
    - Với > 20 lớp (CIFAR-100): vẽ heatmap gọn mắt không chồng chữ.
    """
    _ensure_parent_dir(save_path)
    num_classes = len(class_names) if class_names else len(set(y_true))
    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))

    is_large = num_classes > 20
    fig, ax = plt.subplots(figsize=(10, 8.5) if is_large else (9, 7))
    sns.heatmap(
        cm,
        annot=not is_large,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names if (class_names and not is_large) else False,
        yticklabels=class_names if (class_names and not is_large) else False,
        ax=ax,
    )
    ax.set_title(title)
    ax.set_xlabel("Nhãn dự đoán (Predicted)")
    ax.set_ylabel("Nhãn thực tế (True)")
    if not is_large:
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
    """
    Vẽ biểu đồ độ chính xác từng lớp:
    - Với <= 20 lớp (CIFAR-10): vẽ đủ tất cả các lớp.
    - Với > 20 lớp (CIFAR-100): vẽ Top-10 lớp cao nhất & Bottom-10 lớp thấp nhất.
    """
    _ensure_parent_dir(save_path)
    items = list(per_class_acc.items())
    mean_acc = float(np.mean([v for _, v in items])) if items else 0.0

    if len(items) > 20:
        sorted_items = sorted(items, key=lambda kv: kv[1])
        bottom10 = sorted_items[:10]
        top10 = sorted_items[-10:]

        fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
        b_names, b_vals = zip(*bottom10)
        t_names, t_vals = zip(*top10)

        axes[0].barh(b_names, b_vals, color="indianred", edgecolor="black", alpha=0.85)
        axes[0].axvline(mean_acc, color="navy", linestyle="--", label=f"Mean: {mean_acc:.1f}%")
        axes[0].set_xlim(0, 108)
        axes[0].set_xlabel("Test Top-1 Accuracy (%)")
        axes[0].set_title("10 lớp khó nhất (Thấp nhất)")
        axes[0].legend()
        axes[0].grid(axis="x", linestyle="--", alpha=0.4)

        axes[1].barh(t_names, t_vals, color="seagreen", edgecolor="black", alpha=0.85)
        axes[1].axvline(mean_acc, color="navy", linestyle="--", label=f"Mean: {mean_acc:.1f}%")
        axes[1].set_xlim(0, 108)
        axes[1].set_xlabel("Test Top-1 Accuracy (%)")
        axes[1].set_title("10 lớp dễ nhất (Cao nhất)")
        axes[1].legend()
        axes[1].grid(axis="x", linestyle="--", alpha=0.4)

        fig.suptitle(title, fontsize=12)
        plt.tight_layout()
        plt.savefig(save_path, dpi=150)
        plt.close(fig)
        return

    classes = [k for k, _ in items]
    accs = [v for _, v in items]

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
    ax.set_xlabel("Lớp")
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


def plot_model_comparison(
    labels: Sequence[str],
    means: Sequence[float],
    stds: Optional[Sequence[float]] = None,
    save_path: str = "outputs/figures/model_comparison.png",
    title: str = "Model Comparison (Test Top-1 Accuracy)",
    ylabel: str = "Test Top-1 Accuracy (%)",
    highlight_indices: Optional[Sequence[int]] = None,
) -> None:
    """Vẽ biểu đồ cột (kèm thanh sai số ± std nếu có) so sánh các cấu hình ViT / CNN."""
    if not labels:
        return
    _ensure_parent_dir(save_path)
    x = np.arange(len(labels))
    std_vals = list(stds) if stds is not None else [0.0] * len(labels)
    highlights = set(highlight_indices) if highlight_indices is not None else {0}
    colors = ["tab:green" if i in highlights else "steelblue" for i in range(len(labels))]

    fig, ax = plt.subplots(figsize=(max(9, len(labels) * 1.8), 5.4))
    has_err = any(s > 0 for s in std_vals)
    bars = ax.bar(
        x,
        means,
        yerr=std_vals if has_err else None,
        capsize=5 if has_err else 0,
        color=colors,
        edgecolor="black",
        alpha=0.88,
    )

    for bar, m, s in zip(bars, means, std_vals):
        text = f"{m:.2f}±{s:.2f}%" if s > 0 else f"{m:.2f}%"
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            m + s + 1.2,
            text,
            ha="center",
            va="bottom",
            fontsize=8.5,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    upper = max(m + s for m, s in zip(means, std_vals)) + 12
    ax.set_ylim(0, min(108, max(upper, 20)))
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(axis="y", linestyle="--", alpha=0.45)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_attention_rollout_grid(
    images_rgb: Sequence[np.ndarray],
    masks: Sequence[np.ndarray],
    titles: Sequence[str],
    save_path: str = "outputs/figures/attention_rollout_grid.png",
    suptitle: str = "ViT Attention Rollout Visualization",
    alpha: float = 0.5,
) -> None:
    """
    Vẽ lưới trực quan Attention Rollout gồm 3 hàng (hoặc n cặp 3 cột):
    - Cột 1: Ảnh gốc
    - Cột 2: Bản đồ chú ý (Attention Rollout Heatmap)
    - Cột 3: Attention Map chồng lên ảnh gốc
    """
    if not images_rgb:
        return
    _ensure_parent_dir(save_path)
    n = len(images_rgb)

    fig, axes = plt.subplots(n, 3, figsize=(10.5, n * 3.1))
    if n == 1:
        axes = np.expand_dims(axes, axis=0)

    for idx in range(n):
        img = images_rgb[idx]
        mask = masks[idx]
        overlay = overlay_attention_map(img, mask, alpha=alpha, cmap_name="jet")

        axes[idx, 0].imshow(img)
        axes[idx, 0].set_title(titles[idx], fontsize=9)
        axes[idx, 0].axis("off")

        axes[idx, 1].imshow(mask, cmap="jet", vmin=0.0, vmax=1.0)
        axes[idx, 1].set_title("Attention Rollout Map", fontsize=9)
        axes[idx, 1].axis("off")

        axes[idx, 2].imshow(overlay)
        axes[idx, 2].set_title("Overlay trên ảnh gốc", fontsize=9)
        axes[idx, 2].axis("off")

    fig.suptitle(suptitle, fontsize=13, y=0.995)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
