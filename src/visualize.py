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


def plot_cutout_comparison_16(
    author_images: torch.Tensor,
    self_images: torch.Tensor,
    labels: Sequence[int],
    class_names: Sequence[str],
    save_path: str = "outputs/figures/p9_cutout_visual_check_16.png",
    author_mean: Tuple[float, float, float] = (125.3 / 255.0, 123.0 / 255.0, 113.9 / 255.0),
    author_std: Tuple[float, float, float] = (63.0 / 255.0, 62.1 / 255.0, 66.7 / 255.0),
    self_mean: Tuple[float, float, float] = (0.4914, 0.4822, 0.4465),
    self_std: Tuple[float, float, float] = (0.2470, 0.2435, 0.2616),
    length: int = 16,
    title: Optional[str] = None,
) -> None:
    """
    Kiểm tra trực quan 16 ảnh sau Cutout giữa bản Repo Tác giả và bản Tự Code:
    - Vẽ 2 lưới 4x4 đặt cạnh nhau (4 hàng x 8 cột): 4 cột trái là bản Repo Tác giả,
      4 cột phải là bản Tự Code trên cùng 16 ảnh gốc.
    - Mỗi ảnh được giải chuẩn hóa theo đúng (mean, std) của phiên bản tương ứng để màu
      hiển thị chuẩn xác (vùng bị che 0.0 sau Normalize hiển thị đúng sắc xám trung bình).
    """
    _ensure_parent_dir(save_path)
    n = min(16, int(author_images.size(0)), int(self_images.size(0)), len(labels))
    rows, half_cols = 4, 4

    fig, axes = plt.subplots(rows, half_cols * 2, figsize=(15.5, 8.5))
    for idx in range(rows * half_cols):
        r = idx // half_cols
        c = idx % half_cols
        ax_author = axes[r, c]
        ax_self = axes[r, c + half_cols]

        if idx < n:
            cls_idx = int(labels[idx])
            cls_name = class_names[cls_idx] if cls_idx < len(class_names) else str(cls_idx)

            author_np = denormalize_image(author_images[idx], mean=author_mean, std=author_std)
            self_np = denormalize_image(self_images[idx], mean=self_mean, std=self_std)

            ax_author.imshow(author_np)
            ax_author.set_title(f"#{idx + 1:02d} {cls_name} [Repo]", fontsize=8.5)
            ax_self.imshow(self_np)
            ax_self.set_title(f"#{idx + 1:02d} {cls_name} [Self]", fontsize=8.5)

        ax_author.axis("off")
        ax_self.axis("off")

    fig.text(0.26, 0.94, f"Official Repo Cutout (L={length})", ha="center", fontsize=11, fontweight="bold")
    fig.text(0.75, 0.94, f"Self-Coded Cutout (L={length})", ha="center", fontsize=11, fontweight="bold")
    fig.suptitle(
        title or f"Visual Check: 16 CIFAR-10 Images After Cutout (Author Repo vs Self-Coded, L={length})",
        fontsize=13,
        y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_cutout_lengths_demo(
    images: torch.Tensor,
    labels: Sequence[int],
    class_names: Sequence[str],
    lengths: Sequence[int] = (0, 8, 12, 16, 20),
    save_path: str = "outputs/figures/p9_cutout_lengths_demo.png",
    mean: Tuple[float, float, float] = (0.4914, 0.4822, 0.4465),
    std: Tuple[float, float, float] = (0.2470, 0.2435, 0.2616),
) -> None:
    """
    Minh họa trực quan ảnh hưởng của kích thước ô vuông Cutout (0, 8, 12, 16, 20 px)
    trên cùng 4 ảnh đại diện để thấy tỷ lệ diện tích bị che trên ảnh 32x32.
    """
    from src.cutout import PaperCutout

    _ensure_parent_dir(save_path)
    n_imgs = min(4, int(images.size(0)), len(labels))
    n_cols = len(lengths)

    fig, axes = plt.subplots(n_imgs, n_cols, figsize=(n_cols * 2.5, n_imgs * 2.5))
    if n_imgs == 1:
        axes = np.expand_dims(axes, axis=0)

    h, w = int(images.shape[2]), int(images.shape[3])
    for r in range(n_imgs):
        cls_idx = int(labels[r])
        cls_name = class_names[cls_idx] if cls_idx < len(class_names) else str(cls_idx)
        center = (h // 2 - 2 + r, w // 2 - 2 + r)

        for c, length in enumerate(lengths):
            ax = axes[r, c]
            cutout = PaperCutout(length=int(length), n_holes=1)
            img_out = cutout(images[r], centers=[center]) if length > 0 else images[r]
            img_np = denormalize_image(img_out, mean=mean, std=std)
            ax.imshow(img_np)
            if r == 0:
                area_pct = min(100.0, (int(length) * int(length)) / float(h * w) * 100.0)
                ax.set_title(f"L={length}px ({area_pct:.1f}%)", fontsize=9.5)
            if c == 0:
                ax.set_ylabel(cls_name, fontsize=9.5, rotation=90)
            ax.set_xticks([])
            ax.set_yticks([])

    fig.suptitle("Cutout Square Length Comparison on 32×32 CIFAR-10 Images", fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_p9_impl_comparison(
    rows: Sequence[Dict[str, Any]],
    save_path: str = "outputs/figures/p9_impl_comparison.png",
    title: str = "Author Repo vs Self-Coded ResNet-18 on CIFAR-10 Subset (3 Seeds)",
) -> None:
    """Vẽ biểu đồ cột kép (Test Accuracy % và Test Error %) kèm thanh std qua 3 seed."""
    if not rows:
        return
    _ensure_parent_dir(save_path)

    labels = [r["label"] for r in rows]
    acc_means = [float(r["test_acc_mean"]) for r in rows]
    acc_stds = [float(r["test_acc_std"]) for r in rows]
    err_means = [float(r["test_err_mean"]) for r in rows]
    err_stds = [float(r["test_err_std"]) for r in rows]

    x = np.arange(len(labels))
    colors = ["slategray", "tab:blue", "darkorange", "tab:green"][: len(labels)]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    bars0 = axes[0].bar(x, acc_means, yerr=acc_stds, capsize=5, color=colors, edgecolor="black", alpha=0.88)
    for bar, m, s in zip(bars0, acc_means, acc_stds):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2.0,
            m + s + 0.3,
            f"{m:.2f}±{s:.2f}%",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=15, ha="right")
    axes[0].set_ylabel("Test Accuracy (%) ↑")
    axes[0].set_title("Test Accuracy (mean ± std)")
    min_acc = min(acc_means) - max(acc_stds) - 3.0
    axes[0].set_ylim(max(0.0, min_acc), min(100.0, max(acc_means) + max(acc_stds) + 3.0))
    axes[0].grid(axis="y", linestyle="--", alpha=0.45)

    bars1 = axes[1].bar(x, err_means, yerr=err_stds, capsize=5, color=colors, edgecolor="black", alpha=0.88)
    for bar, m, s in zip(bars1, err_means, err_stds):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2.0,
            m + s + 0.3,
            f"{m:.2f}±{s:.2f}%",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=15, ha="right")
    axes[1].set_ylabel("Test Error (%) ↓")
    axes[1].set_title("Test Error (mean ± std)")
    axes[1].set_ylim(0.0, max(err_means) + max(err_stds) + 3.5)
    axes[1].grid(axis="y", linestyle="--", alpha=0.45)

    fig.suptitle(title, fontsize=12.5)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_p9_length_ablation(
    lengths: Sequence[int],
    acc_means: Sequence[float],
    acc_stds: Sequence[float],
    err_means: Sequence[float],
    err_stds: Sequence[float],
    save_path: str = "outputs/figures/p9_ablation_length.png",
    title: str = "Cutout Square Length Ablation (ResNet-18, CIFAR-10 Subset, 3 Seeds)",
) -> None:
    """Vẽ biểu đồ Ablation theo cạnh ô vuông Cutout (0, 8, 12, 16, 20 px) kèm ±1 std."""
    if not lengths:
        return
    _ensure_parent_dir(save_path)

    x = np.asarray(lengths, dtype=np.float64)
    am = np.asarray(acc_means, dtype=np.float64)
    asd = np.asarray(acc_stds, dtype=np.float64)
    em = np.asarray(err_means, dtype=np.float64)
    esd = np.asarray(err_stds, dtype=np.float64)

    best_idx = int(np.argmax(am))

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))

    axes[0].errorbar(x, am, yerr=asd, marker="o", linewidth=2, capsize=5, color="tab:blue", label="Test Accuracy")
    axes[0].fill_between(x, am - asd, am + asd, color="tab:blue", alpha=0.15)
    axes[0].scatter([x[best_idx]], [am[best_idx]], color="tab:green", s=110, zorder=5, label=f"Best: L={int(x[best_idx])}px")
    for xi, m, s in zip(x, am, asd):
        axes[0].annotate(f"{m:.2f}%", (xi, m + s), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8.5)
    axes[0].set_xticks(x)
    axes[0].set_xlabel("Cutout Length (pixels)")
    axes[0].set_ylabel("Test Accuracy (%) ↑")
    axes[0].set_title("Test Accuracy vs Cutout Length")
    axes[0].legend()
    axes[0].grid(True, linestyle="--", alpha=0.45)

    axes[1].errorbar(x, em, yerr=esd, marker="s", linewidth=2, capsize=5, color="tab:red", label="Test Error")
    axes[1].fill_between(x, em - esd, em + esd, color="tab:red", alpha=0.15)
    axes[1].scatter([x[best_idx]], [em[best_idx]], color="tab:green", s=110, zorder=5, label=f"Best: L={int(x[best_idx])}px")
    for xi, m, s in zip(x, em, esd):
        axes[1].annotate(f"{m:.2f}%", (xi, m + s), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8.5)
    axes[1].set_xticks(x)
    axes[1].set_xlabel("Cutout Length (pixels)")
    axes[1].set_ylabel("Test Error (%) ↓")
    axes[1].set_title("Test Error vs Cutout Length")
    axes[1].legend()
    axes[1].grid(True, linestyle="--", alpha=0.45)

    fig.suptitle(title, fontsize=12.5)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
