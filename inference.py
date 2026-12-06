import argparse
import math
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

from src.attention_rollout import ViTAttentionRollout, overlay_attention_map
from src.dataset import (
    CIFAR10_CLASSES,
    get_cifar100_class_names,
    get_eval_pil_transform,
)
from src.models import build_model, get_model_norm_stats, is_vit_model
from src.utils import get_device, load_checkpoint, load_config

VALID_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Suy luận (Inference) cho ViT pretrained (Top-5 + Attention Rollout Overlay + đo độ trễ)"
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="File YAML (tự động đọc từ checkpoint nếu có, mặc định configs/p3_vit_b16_ft_100.yaml)",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="outputs/checkpoints/p3_vit_b16_ft_100/best_model.pt",
        help="Đường dẫn tới file checkpoint ViT pretrained tốt nhất",
    )
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Đường dẫn 1 ảnh bất kỳ hoặc thư mục chứa nhiều ảnh (~10 ảnh ngoài bộ dữ liệu)",
    )
    parser.add_argument(
        "--top_k",
        type=int,
        default=5,
        help="Số lớp dự đoán có xác suất cao nhất cần trả về (mặc định: 5 theo lộ trình ViT)",
    )
    parser.add_argument(
        "--head_fusion",
        type=str,
        default="mean",
        choices=["mean", "max", "min"],
        help="Cách gộp các attention head trong Attention Rollout (mặc định: mean)",
    )
    parser.add_argument(
        "--discard_ratio",
        type=float,
        default=0.5,
        help="Tỷ lệ bỏ các trọng số chú ý nhỏ nhất ở mỗi tầng để làm rõ vùng đối tượng",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.5,
        help="Độ đậm của lớp heatmap khi chồng lên ảnh gốc (0.0 -> 1.0)",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=5,
        help="Số lượt chạy làm nóng trước khi đo thời gian suy luận",
    )
    parser.add_argument(
        "--save_result",
        type=str,
        default="outputs/figures/vit_inference_result.png",
        help="Đường dẫn lưu hình ảnh minh họa (Top-5 kèm Attention Map chồng lên ảnh)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        choices=["cpu", "cuda"],
        help="Ép thiết bị suy luận (mặc định tự động chọn CUDA nếu có)",
    )
    return parser.parse_args()


def _resolve_class_names(config: Dict[str, Any]) -> List[str]:
    data_cfg = config.get("data", {})
    if data_cfg.get("class_names"):
        return list(data_cfg["class_names"])
    dataset_name = str(data_cfg.get("dataset", "cifar100")).lower()
    if dataset_name == "cifar10":
        return list(CIFAR10_CLASSES)
    return get_cifar100_class_names(data_dir=data_cfg.get("data_dir", "./data/raw"))


def _collect_image_paths(input_path: str) -> List[str]:
    if os.path.isfile(input_path):
        return [input_path]
    if os.path.isdir(input_path):
        paths = [
            os.path.join(input_path, name)
            for name in sorted(os.listdir(input_path))
            if name.lower().endswith(VALID_EXTENSIONS)
        ]
        if not paths:
            raise FileNotFoundError(
                f"Không tìm thấy file ảnh hợp lệ ({VALID_EXTENSIONS}) trong thư mục: {input_path}"
            )
        return paths
    raise FileNotFoundError(f"Đường dẫn đầu vào không tồn tại: {input_path}")


def preprocess_input(
    input_path: str,
    image_size: int,
    mean: Tuple[float, float, float],
    std: Tuple[float, float, float],
) -> Tuple[torch.Tensor, Image.Image, np.ndarray]:
    """Đọc ảnh ngoài bộ dữ liệu, resize về (image_size, image_size) và chuẩn hóa theo đúng mô hình."""
    orig_img = Image.open(input_path).convert("RGB")
    resized_pil = orig_img.resize((image_size, image_size), Image.Resampling.BICUBIC)
    resized_rgb = np.asarray(resized_pil, dtype=np.float32) / 255.0

    tf = get_eval_pil_transform(image_size=image_size, mean=mean, std=std)
    tensor = tf(orig_img).unsqueeze(0)  # (1, 3, H, W)
    return tensor, orig_img, resized_rgb


def _predict_single(
    model: torch.nn.Module,
    tensor: torch.Tensor,
    device: torch.device,
    class_names: Sequence[str],
    top_k: int = 5,
    rollout: Optional[ViTAttentionRollout] = None,
) -> Tuple[List[Tuple[str, float]], Optional[np.ndarray], float]:
    """
    Đo thời gian suy luận thuần (forward pass) ở batch=1, sau đó trích Top-k và Attention Rollout.
    """
    x = tensor.to(device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    with torch.no_grad():
        logits = model(x)
        probs = F.softmax(logits, dim=-1).squeeze(0)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    latency_ms = (time.perf_counter() - t0) * 1000.0

    attn_mask: Optional[np.ndarray] = None
    if rollout is not None:
        _, masks = rollout(x)
        attn_mask = masks[0]

    k = min(top_k, probs.numel())
    top_probs, top_indices = torch.topk(probs, k=k)
    top_preds = [
        (class_names[int(idx.item())], float(prob.item()) * 100.0)
        for prob, idx in zip(top_probs, top_indices)
    ]
    return top_preds, attn_mask, latency_ms


def _save_single_visualization(
    orig_img: Image.Image,
    resized_rgb: np.ndarray,
    top_preds: List[Tuple[str, float]],
    attn_mask: Optional[np.ndarray],
    latency_ms: float,
    alpha: float,
    save_path: str,
) -> None:
    dir_name = os.path.dirname(save_path)
    if dir_name:
        Path(dir_name).mkdir(parents=True, exist_ok=True)

    labels = [cls_name for cls_name, _ in top_preds][::-1]
    scores = [score for _, score in top_preds][::-1]
    colors = ["steelblue"] * (len(labels) - 1) + ["tab:green"]

    if attn_mask is not None:
        overlay = overlay_attention_map(resized_rgb, attn_mask, alpha=alpha, cmap_name="jet")
        fig, axes = plt.subplots(1, 4, figsize=(16.5, 4.2))

        axes[0].imshow(orig_img)
        axes[0].set_title(f"Ảnh gốc ({orig_img.width}×{orig_img.height})")
        axes[0].axis("off")

        axes[1].imshow(attn_mask, cmap="jet", vmin=0.0, vmax=1.0)
        axes[1].set_title("Attention Rollout Map")
        axes[1].axis("off")

        axes[2].imshow(overlay)
        axes[2].set_title("Attention Overlay")
        axes[2].axis("off")

        bar_ax = axes[3]
    else:
        fig, axes = plt.subplots(1, 3, figsize=(13, 4.0))
        axes[0].imshow(orig_img)
        axes[0].set_title(f"Ảnh gốc ({orig_img.width}×{orig_img.height})")
        axes[0].axis("off")

        axes[1].imshow(resized_rgb)
        axes[1].set_title(f"Đầu vào ({resized_rgb.shape[1]}×{resized_rgb.shape[0]})")
        axes[1].axis("off")

        bar_ax = axes[2]

    bars = bar_ax.barh(labels, scores, color=colors, edgecolor="black")
    for bar, score in zip(bars, scores):
        bar_ax.text(
            score + 1.5,
            bar.get_y() + bar.get_height() / 2.0,
            f"{score:.1f}%",
            va="center",
            fontsize=9,
        )
    bar_ax.set_xlim(0, 114)
    bar_ax.set_xlabel("Xác suất (%)")
    bar_ax.set_title(f"Top-{len(top_preds)} Dự đoán ({latency_ms:.2f} ms)")
    bar_ax.grid(axis="x", linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def _save_batch_visualization(
    results: List[Dict[str, Any]],
    alpha: float,
    save_path: str,
    max_display: int = 12,
) -> None:
    """Hiển thị lưới kết quả cho thư mục (~10 ảnh): mỗi ảnh gồm Ảnh gốc + Attention Overlay + Top-5."""
    dir_name = os.path.dirname(save_path)
    if dir_name:
        Path(dir_name).mkdir(parents=True, exist_ok=True)

    items = results[:max_display]
    n = len(items)
    has_attn = any(item["attn_mask"] is not None for item in items)

    if has_attn:
        # 2 mẫu trên mỗi hàng, mỗi mẫu 2 cột (Ảnh gốc | Attention Overlay) -> tổng 4 cột
        cols_per_item = 2
        items_per_row = min(2, n)
        rows = math.ceil(n / items_per_row)
        total_cols = items_per_row * cols_per_item

        fig, axes = plt.subplots(rows, total_cols, figsize=(total_cols * 3.8, rows * 4.1))
        axes_2d = np.atleast_2d(axes)
        if axes_2d.shape != (rows, total_cols):
            axes_2d = axes_2d.reshape(rows, total_cols)

        for r in range(rows):
            for c_item in range(items_per_row):
                idx = r * items_per_row + c_item
                ax_orig = axes_2d[r, c_item * 2]
                ax_over = axes_2d[r, c_item * 2 + 1]
                if idx < n:
                    item = items[idx]
                    top_lines = "\n".join(
                        f"{rank}. {cls}: {prob:.1f}%"
                        for rank, (cls, prob) in enumerate(item["top_preds"], 1)
                    )
                    ax_orig.imshow(item["resized_rgb"])
                    ax_orig.set_title(f"{item['filename']} ({item['latency_ms']:.1f} ms)", fontsize=9)

                    overlay = overlay_attention_map(
                        item["resized_rgb"], item["attn_mask"], alpha=alpha, cmap_name="jet"
                    )
                    ax_over.imshow(overlay)
                    ax_over.set_title(top_lines, fontsize=8, loc="left")
                ax_orig.axis("off")
                ax_over.axis("off")

        fig.suptitle(f"ViT External Inference — Top-5 & Attention Rollout ({n} images)", fontsize=13)
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return

    cols = min(5, n)
    rows = math.ceil(n / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.2, rows * 3.6))
    axes_flat = np.atleast_1d(axes).ravel()

    for idx in range(rows * cols):
        ax = axes_flat[idx]
        if idx < n:
            item = items[idx]
            ax.imshow(item["orig_img"])
            top_lines = "\n".join(
                f"{rank}. {cls}: {prob:.1f}%"
                for rank, (cls, prob) in enumerate(item["top_preds"], 1)
            )
            ax.set_title(f"{item['filename']}\n{top_lines}", fontsize=8)
        ax.axis("off")

    fig.suptitle(f"External Inference — Top-{len(items[0]['top_preds'])} ({n} images)", fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def main():
    args = parse_args()
    device = torch.device(args.device) if args.device else get_device()

    ckpt_raw = torch.load(args.checkpoint, map_location=device, weights_only=False)
    if args.config:
        config = load_config(args.config)
    elif isinstance(ckpt_raw, dict) and ckpt_raw.get("config"):
        config = ckpt_raw["config"]
    else:
        config = load_config("configs/p3_vit_b16_ft_100.yaml")

    model = build_model(config).to(device)
    load_checkpoint(model, args.checkpoint, device)
    model.eval()

    class_names = _resolve_class_names(config)
    norm_mean, norm_std = get_model_norm_stats(model, config)
    image_size = int(config.get("data", {}).get("image_size", 224))
    image_paths = _collect_image_paths(args.input)

    rollout: Optional[ViTAttentionRollout] = None
    if is_vit_model(model, config.get("model", {}).get("name")):
        rollout = ViTAttentionRollout(
            model=model,
            head_fusion=args.head_fusion,
            discard_ratio=args.discard_ratio,
        )

    # Làm nóng GPU/CPU trước khi đo thời gian suy luận chính xác
    dummy = torch.zeros(1, 3, image_size, image_size, device=device)
    with torch.no_grad():
        for _ in range(max(1, args.warmup)):
            _ = model(dummy)
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    results: List[Dict[str, Any]] = []
    latencies: List[float] = []

    print("\n================ KẾT QUẢ SUY LUẬN (INFERENCE p3-visionTrans) ================")
    print(f"Checkpoint : {args.checkpoint}")
    print(
        f"Mô hình    : {config['model']['name']} ({image_size}x{image_size}) | "
        f"Thiết bị: {device} | Attention Rollout: {'Bật' if rollout is not None else 'Tắt'} | "
        f"Số ảnh: {len(image_paths)}"
    )
    print("-----------------------------------------------------------------------------")

    for img_path in tqdm(image_paths, desc="Inference", dynamic_ncols=True):
        tensor, orig_img, resized_rgb = preprocess_input(img_path, image_size, norm_mean, norm_std)
        top_preds, attn_mask, latency_ms = _predict_single(
            model=model,
            tensor=tensor,
            device=device,
            class_names=class_names,
            top_k=args.top_k,
            rollout=rollout,
        )
        latencies.append(latency_ms)

        filename = os.path.basename(img_path)
        top_str = " | ".join(
            f"{rank}. {cls} ({prob:.1f}%)" for rank, (cls, prob) in enumerate(top_preds, 1)
        )
        tqdm.write(f"[{filename}] ({latency_ms:.2f} ms) -> {top_str}")

        results.append(
            {
                "filename": filename,
                "path": img_path,
                "orig_img": orig_img,
                "resized_rgb": resized_rgb,
                "top_preds": top_preds,
                "attn_mask": attn_mask,
                "latency_ms": latency_ms,
            }
        )

    lat_arr = np.asarray(latencies, dtype=np.float64)
    print("-----------------------------------------------------------------------------")
    print(
        f"Thời gian suy luận trung bình: {lat_arr.mean():.2f} ± {lat_arr.std():.2f} ms/ảnh "
        f"(~{1000.0 / max(lat_arr.mean(), 1e-6):.1f} FPS ở batch=1)"
    )
    print("=============================================================================\n")

    if args.save_result:
        if len(results) == 1:
            r = results[0]
            _save_single_visualization(
                orig_img=r["orig_img"],
                resized_rgb=r["resized_rgb"],
                top_preds=r["top_preds"],
                attn_mask=r["attn_mask"],
                latency_ms=r["latency_ms"],
                alpha=args.alpha,
                save_path=args.save_result,
            )
        else:
            _save_batch_visualization(results, alpha=args.alpha, save_path=args.save_result)
        print(f"Đã lưu hình ảnh minh họa suy luận (Top-{args.top_k} + Attention Map) tại: {args.save_result}")


if __name__ == "__main__":
    main()
