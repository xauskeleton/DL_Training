import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from PIL import Image
import torch

from src.dataset import CLASS_NAMES

# Màu cố định cho 4 lớp động vật hoang dã
CLASS_COLORS: List[str] = ["#e6194B", "#3cb44b", "#4363d8", "#f58231"]


def _ensure_parent(save_path: str) -> None:
    parent = os.path.dirname(save_path)
    if parent:
        Path(parent).mkdir(parents=True, exist_ok=True)


def _to_rgb_numpy(image: Union[Image.Image, np.ndarray, torch.Tensor]) -> np.ndarray:
    """Chuyển ảnh PIL / Tensor / ndarray về mảng RGB uint8 [H, W, 3] để vẽ matplotlib."""
    if isinstance(image, Image.Image):
        return np.asarray(image.convert("RGB"), dtype=np.uint8)
    if isinstance(image, torch.Tensor):
        arr = image.detach().cpu().float().numpy()
        if arr.ndim == 3 and arr.shape[0] in (1, 3):
            arr = np.transpose(arr, (1, 2, 0))
        # Nếu ảnh đã normalize ImageNet (có giá trị âm hoặc > 1), đưa về [0, 1] bằng min-max
        if arr.min() < 0.0 or arr.max() > 1.0:
            mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
            std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
            arr_unnorm = arr * std + mean
            if arr_unnorm.min() >= -0.05 and arr_unnorm.max() <= 1.05:
                arr = np.clip(arr_unnorm, 0.0, 1.0)
            else:
                arr = (arr - arr.min()) / max(arr.max() - arr.min(), 1e-6)
        return (np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8)
    arr = np.asarray(image)
    if arr.dtype != np.uint8:
        arr = (np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8)
    return arr


def draw_boxes_on_ax(
    ax: plt.Axes,
    image: Union[Image.Image, np.ndarray, torch.Tensor],
    boxes: Union[np.ndarray, torch.Tensor],
    labels: Union[np.ndarray, torch.Tensor],
    scores: Optional[Union[np.ndarray, torch.Tensor]] = None,
    class_names: Sequence[str] = CLASS_NAMES,
    title: Optional[str] = None,
    conf_thresh: float = 0.0,
) -> None:
    """Vẽ ảnh kèm bounding box, tên lớp và điểm tin cậy lên một matplotlib Axes."""
    img_np = _to_rgb_numpy(image)
    ax.imshow(img_np)

    if isinstance(boxes, torch.Tensor):
        boxes_np = boxes.detach().cpu().numpy()
    else:
        boxes_np = np.asarray(boxes)

    if isinstance(labels, torch.Tensor):
        labels_np = labels.detach().cpu().numpy()
    else:
        labels_np = np.asarray(labels)

    if scores is not None:
        scores_np = (
            scores.detach().cpu().numpy()
            if isinstance(scores, torch.Tensor)
            else np.asarray(scores)
        )
    else:
        scores_np = None

    for idx in range(len(boxes_np)):
        if scores_np is not None and float(scores_np[idx]) < conf_thresh:
            continue
        x1, y1, x2, y2 = [float(v) for v in boxes_np[idx]]
        cls_id = int(labels_np[idx])
        cls_name = class_names[cls_id] if 0 <= cls_id < len(class_names) else f"cls_{cls_id}"
        color = CLASS_COLORS[cls_id % len(CLASS_COLORS)]

        rect = patches.Rectangle(
            (x1, y1),
            max(x2 - x1, 1.0),
            max(y2 - y1, 1.0),
            linewidth=2.0,
            edgecolor=color,
            facecolor="none",
        )
        ax.add_patch(rect)

        text_label = (
            f"{cls_name} {float(scores_np[idx]):.2f}"
            if scores_np is not None
            else cls_name
        )
        ax.text(
            x1,
            max(y1 - 4.0, 4.0),
            text_label,
            fontsize=8,
            fontweight="bold",
            color="white",
            bbox=dict(facecolor=color, alpha=0.82, pad=1.5, edgecolor="none"),
        )

    if title:
        ax.set_title(title, fontsize=9)
    ax.axis("off")


def plot_dataset_samples(
    samples: List[Dict[str, Any]],
    save_path: str,
    class_names: Sequence[str] = CLASS_NAMES,
    title: str = "DataLoader Sanity Check Samples",
) -> None:
    """Vẽ lưới các mẫu ảnh kèm box GT sau DataLoader để kiểm tra trực quan."""
    _ensure_parent(save_path)
    n = len(samples)
    if n == 0:
        return
    cols = min(4, n)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 3.8 * rows))
    axes_arr = np.atleast_1d(axes).ravel()

    for i, ax in enumerate(axes_arr):
        if i < n:
            item = samples[i]
            draw_boxes_on_ax(
                ax,
                image=item["image"],
                boxes=item["boxes"],
                labels=item["labels"],
                scores=item.get("scores"),
                class_names=class_names,
                title=item.get("title", f"Sample {i} (N={len(item['boxes'])})"),
            )
        else:
            ax.axis("off")

    fig.suptitle(title, fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_dataset_eda(eda_stats: Dict[str, Any], save_path: str) -> None:
    """
    Vẽ 3 biểu đồ thống kê EDA cho báo cáo mục Dữ liệu:
    1. Số lượng object mỗi lớp theo split (train/val/test)
    2. Phân bố số object trên mỗi ảnh
    3. Phân bố diện tích tương đối của bounding box (so với diện tích ảnh)
    """
    _ensure_parent(save_path)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))

    # 1. Object mỗi lớp theo split
    class_names = eda_stats["class_names"]
    splits = ["train", "val", "test"]
    x = np.arange(len(class_names))
    width = 0.25
    for idx, sp in enumerate(splits):
        counts = [eda_stats["splits"][sp]["class_counts"][c] for c in class_names]
        axes[0].bar(x + (idx - 1) * width, counts, width=width, label=sp.upper())
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(class_names)
    axes[0].set_ylabel("Số lượng object")
    axes[0].set_title("Phân bố object theo lớp & split")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.3)

    # 2. Số object trên mỗi ảnh
    objs_per_img = eda_stats.get("all_objects_per_image", [])
    if objs_per_img:
        max_obj = max(objs_per_img)
        bins = np.arange(0, max_obj + 2) - 0.5
        axes[1].hist(objs_per_img, bins=bins, color="#4363d8", edgecolor="white", alpha=0.85)
        axes[1].set_xticks(range(0, max_obj + 1))
    axes[1].set_xlabel("Số object / ảnh")
    axes[1].set_ylabel("Số ảnh")
    axes[1].set_title("Phân bố số object trên mỗi ảnh")
    axes[1].grid(axis="y", alpha=0.3)

    # 3. Phân bố diện tích tương đối của box
    rel_areas = np.asarray(eda_stats.get("all_rel_areas", []), dtype=np.float64)
    if rel_areas.size > 0:
        axes[2].hist(rel_areas, bins=25, color="#f58231", edgecolor="white", alpha=0.85)
        axes[2].axvline(0.04, color="red", linestyle="--", linewidth=1.3, label="Ngưỡng small (<0.04)")
        axes[2].legend()
    axes[2].set_xlabel("Diện tích box / diện tích ảnh")
    axes[2].set_ylabel("Số box")
    axes[2].set_title("Phân bố kích thước tương đối của box")
    axes[2].grid(axis="y", alpha=0.3)

    fig.suptitle("African Wildlife Dataset — Exploratory Data Analysis", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_training_curves(
    history: Dict[str, List[float]],
    exp_name: str,
    save_path: str,
) -> None:
    """Vẽ đường train loss và validation mAP@0.5 / mAP@[0.5:0.95] theo epoch."""
    _ensure_parent(save_path)
    epochs = list(range(1, len(history.get("train_loss", [])) + 1))
    if not epochs:
        return

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))

    axes[0].plot(epochs, history["train_loss"], marker="o", markersize=3.5, label="Train Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title(f"{exp_name} — Train Loss")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    if "val_map50" in history:
        axes[1].plot(
            epochs,
            [v * 100.0 for v in history["val_map50"]],
            marker="o",
            markersize=3.5,
            label="Val mAP@0.5 (%)",
        )
    if "val_map50_95" in history:
        axes[1].plot(
            epochs,
            [v * 100.0 for v in history["val_map50_95"]],
            marker="s",
            markersize=3.5,
            label="Val mAP@[0.5:0.95] (%)",
        )
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("mAP (%)")
    axes[1].set_title(f"{exp_name} — Validation mAP")
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_per_class_ap(
    ap_dict: Dict[str, float],
    title: str,
    save_path: str,
) -> None:
    """Vẽ biểu đồ cột AP@0.5 từng lớp."""
    _ensure_parent(save_path)
    if not ap_dict:
        return
    names = list(ap_dict.keys())
    vals = [float(ap_dict[k]) * 100.0 for k in names]

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    bars = ax.bar(names, vals, color=CLASS_COLORS[: len(names)], alpha=0.88)
    for bar, val in zip(bars, vals):
        ax.text(
            bar.get_x() + bar.get_width() * 0.5,
            val + 1.0,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )
    ax.set_ylim(0, max(105.0, max(vals) + 10.0))
    ax.set_ylabel("AP@0.5 (%)")
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_ablation_comparison(
    rows: List[Dict[str, Any]],
    title: str,
    save_path: str,
) -> None:
    """So sánh các cấu hình ablation theo mAP@0.5 và mAP@[0.5:0.95]."""
    _ensure_parent(save_path)
    if not rows:
        return

    labels = [r["label"] for r in rows]
    map50 = [float(r.get("mAP_50", 0.0)) * 100.0 for r in rows]
    map50_95 = [float(r.get("mAP_50_95", 0.0)) * 100.0 for r in rows]

    x = np.arange(len(labels))
    width = 0.36

    fig, ax = plt.subplots(figsize=(max(7.5, 1.5 * len(labels)), 4.6))
    b1 = ax.bar(x - width / 2, map50, width, label="mAP@0.5 (%)", color="#4363d8")
    b2 = ax.bar(x + width / 2, map50_95, width, label="mAP@[0.5:0.95] (%)", color="#f58231")

    for b in list(b1) + list(b2):
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 0.8, f"{h:.1f}", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=18, ha="right")
    ax.set_ylabel("mAP (%)")
    ax.set_ylim(0, max(105.0, max(map50 + [0.0]) + 12.0))
    ax.set_title(title)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_four_model_comparison(summary_rows: List[Dict[str, Any]], save_path: str) -> None:
    """
    Vẽ biểu đồ tổng hợp so sánh 4 model (Faster R-CNN, Mini YOLOv1, YOLOv5n, YOLOv8n):
    - Trái: mAP@0.5, mAP@[0.5:0.95], Small-Obj AP@0.5
    - Phải: Tốc độ suy luận (FPS batch=1) & Số tham số (M)
    """
    _ensure_parent(save_path)
    if not summary_rows:
        return

    names = [r["model_label"] for r in summary_rows]
    m50 = [float(r.get("mAP_50", 0.0)) * 100.0 for r in summary_rows]
    m5095 = [float(r.get("mAP_50_95", 0.0)) * 100.0 for r in summary_rows]
    small = [float(r.get("small_obj_mAP_50", 0.0)) * 100.0 for r in summary_rows]
    fps_vals = [float(r.get("fps", 0.0)) for r in summary_rows]
    params_m = [float(r.get("total_params", 0)) / 1e6 for r in summary_rows]

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    x = np.arange(len(names))
    w = 0.25

    b1 = axes[0].bar(x - w, m50, w, label="mAP@0.5 (%)", color="#4363d8")
    b2 = axes[0].bar(x, m5095, w, label="mAP@[0.5:0.95] (%)", color="#3cb44b")
    b3 = axes[0].bar(x + w, small, w, label="Small-Obj AP@0.5 (%)", color="#e6194B")
    for b in list(b1) + list(b2) + list(b3):
        h = b.get_height()
        axes[0].text(b.get_x() + b.get_width() / 2, h + 0.8, f"{h:.1f}", ha="center", va="bottom", fontsize=7.5)

    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names, rotation=15, ha="right")
    axes[0].set_ylim(0, max(108.0, max(m50 + [0.0]) + 12.0))
    axes[0].set_ylabel("Score (%)")
    axes[0].set_title("Độ chính xác (Test Split) & Object Nhỏ")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.3)

    # Biểu đồ phải: FPS (cột) và Params (chú thích)
    bars_fps = axes[1].bar(x, fps_vals, width=0.45, color="#f58231", alpha=0.9)
    for bar, fval, pm in zip(bars_fps, fps_vals, params_m):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            fval + max(fps_vals + [1.0]) * 0.02,
            f"{fval:.1f} FPS\n({pm:.1f}M)",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(names, rotation=15, ha="right")
    axes[1].set_ylim(0, max(fps_vals + [10.0]) * 1.25)
    axes[1].set_ylabel("FPS (Batch=1)")
    axes[1].set_title("Tốc độ suy luận & Quy mô tham số")
    axes[1].grid(axis="y", alpha=0.3)

    fig.suptitle("So sánh 4 Detector trên African Wildlife (Test Split)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_error_analysis_grid(
    error_samples: List[Dict[str, Any]],
    save_path: str,
    class_names: Sequence[str] = CLASS_NAMES,
    title: str = "Error Analysis: Ground Truth vs Predictions",
) -> None:
    """
    Vẽ lưới so sánh song song Ground Truth (trái) và Dự đoán (phải)
    cho các ảnh có lỗi (bỏ sót object nhỏ, nhầm lớp, hoặc false positive).
    """
    _ensure_parent(save_path)
    n = len(error_samples)
    if n == 0:
        return

    fig, axes = plt.subplots(n, 2, figsize=(9.5, 3.6 * n))
    if n == 1:
        axes = np.expand_dims(axes, axis=0)

    for row_idx, item in enumerate(error_samples):
        draw_boxes_on_ax(
            axes[row_idx, 0],
            image=item["image"],
            boxes=item["gt_boxes"],
            labels=item["gt_labels"],
            scores=None,
            class_names=class_names,
            title=f"GT | {item.get('subtitle', '')}",
        )
        draw_boxes_on_ax(
            axes[row_idx, 1],
            image=item["image"],
            boxes=item["pred_boxes"],
            labels=item["pred_labels"],
            scores=item["pred_scores"],
            class_names=class_names,
            title=f"Pred | {item.get('error_note', '')}",
        )

    fig.suptitle(title, fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_multi_model_inference_grid(
    rows: List[Dict[str, Any]],
    model_names: List[str],
    save_path: str,
    class_names: Sequence[str] = CLASS_NAMES,
    conf_thresh: float = 0.5,
) -> None:
    """
    Ghép bảng so sánh trực quan khi chạy nhiều detector (Faster R-CNN, Mini YOLOv1, YOLOv5n, YOLOv8n)
    trên cùng tập ảnh ngoài bộ dữ liệu.
    `rows`: mỗi phần tử gồm `{"image": PIL/np, "image_name": str, "preds": {model_name: {boxes, scores, labels}}}`
    """
    _ensure_parent(save_path)
    n_imgs = len(rows)
    n_cols = len(model_names)
    if n_imgs == 0 or n_cols == 0:
        return

    fig, axes = plt.subplots(n_imgs, n_cols, figsize=(4.2 * n_cols, 3.4 * n_imgs))
    if n_imgs == 1 and n_cols == 1:
        axes = np.array([[axes]])
    elif n_imgs == 1:
        axes = np.expand_dims(axes, axis=0)
    elif n_cols == 1:
        axes = np.expand_dims(axes, axis=1)

    for r_idx, row in enumerate(rows):
        for c_idx, m_name in enumerate(model_names):
            pred = row["preds"].get(m_name, {})
            boxes = pred.get("boxes", np.zeros((0, 4)))
            labels = pred.get("labels", np.zeros((0,), dtype=np.int64))
            scores = pred.get("scores", np.zeros((0,)))
            title = f"{m_name}" if r_idx > 0 else f"{m_name}\n({row['image_name']})"
            if r_idx > 0 and c_idx == 0:
                title = f"{m_name} ({row['image_name']})"
            draw_boxes_on_ax(
                axes[r_idx, c_idx],
                image=row["image"],
                boxes=boxes,
                labels=labels,
                scores=scores,
                class_names=class_names,
                title=title,
                conf_thresh=conf_thresh,
            )

    fig.suptitle(
        f"So sánh Inference đa model (conf >= {conf_thresh:.2f})",
        fontsize=13,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
