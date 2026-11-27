import argparse
import math
import os
from pathlib import Path
import time
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torchvision import transforms

from src.dataset import CIFAR10_CLASSES, CIFAR10_MEAN, CIFAR10_STD
from src.models import build_model
from src.utils import get_device, load_checkpoint, load_config

VALID_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Chạy suy luận (Inference) P2 trên 1 ảnh hoặc thư mục (~20 ảnh ngoài CIFAR-10)"
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="File cấu hình YAML (tự động đọc từ checkpoint nếu có, mặc định dùng configs/default.yaml)",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="outputs/checkpoints/p2_resnet18_baseline/best_model.pt",
        help="Đường dẫn tới file checkpoint tốt nhất",
    )
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Đường dẫn 1 ảnh bất kỳ hoặc thư mục chứa nhiều ảnh (VD: ~20 ảnh ngoài CIFAR-10)",
    )
    parser.add_argument(
        "--top_k",
        type=int,
        default=3,
        help="Số lớp dự đoán có xác suất cao nhất cần hiển thị (mặc định: 3)",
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
        default="outputs/figures/inference_result.png",
        help="Đường dẫn lưu hình ảnh minh họa kết quả suy luận",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        choices=["cpu", "cuda"],
        help="Ép thiết bị suy luận (mặc định tự động chọn CUDA nếu có)",
    )
    return parser.parse_args()


def preprocess_input(input_path: str) -> Tuple[torch.Tensor, Image.Image, Image.Image]:
    """
    Tiền xử lý ảnh bất kỳ ngoài bộ dữ liệu về chuẩn CIFAR-10 (3x32x32):
    1. Đọc ảnh và chuyển sang không gian màu RGB.
    2. Resize về 32x32 bằng bộ lọc LANCZOS.
    3. Chuyển sang Tensor [0, 1] và Normalize bằng CIFAR10_MEAN, CIFAR10_STD.
    """
    orig_img = Image.open(input_path).convert("RGB")
    resized_img = orig_img.resize((32, 32), Image.Resampling.LANCZOS)

    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ]
    )
    tensor = transform(resized_img).unsqueeze(0)  # [1, 3, 32, 32]
    return tensor, orig_img, resized_img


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


def _predict_single(
    model: torch.nn.Module,
    tensor: torch.Tensor,
    device: torch.device,
    top_k: int = 3,
) -> Tuple[List[Tuple[str, float]], float]:
    x = tensor.to(device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start_time = time.perf_counter()
    with torch.no_grad():
        logits = model(x)
        probs = F.softmax(logits, dim=-1).squeeze(0)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    latency_ms = (time.perf_counter() - start_time) * 1000.0

    k = min(top_k, probs.numel())
    top_probs, top_indices = torch.topk(probs, k=k)
    top_predictions = [
        (CIFAR10_CLASSES[int(idx.item())], float(prob.item()) * 100.0)
        for prob, idx in zip(top_probs, top_indices)
    ]
    return top_predictions, latency_ms


def _save_single_visualization(
    orig_img: Image.Image,
    resized_img: Image.Image,
    top_preds: List[Tuple[str, float]],
    latency_ms: float,
    save_path: str,
) -> None:
    dir_name = os.path.dirname(save_path)
    if dir_name:
        Path(dir_name).mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    axes[0].imshow(orig_img)
    axes[0].set_title(f"Ảnh gốc ({orig_img.width}×{orig_img.height})")
    axes[0].axis("off")

    axes[1].imshow(resized_img)
    axes[1].set_title("Đầu vào mô hình (32×32)")
    axes[1].axis("off")

    labels = [cls_name for cls_name, _ in top_preds][::-1]
    scores = [score for _, score in top_preds][::-1]
    colors = ["steelblue"] * (len(labels) - 1) + ["tab:green"]
    bars = axes[2].barh(labels, scores, color=colors, edgecolor="black")
    for bar, score in zip(bars, scores):
        axes[2].text(score + 1.5, bar.get_y() + bar.get_height() / 2.0, f"{score:.1f}%", va="center", fontsize=9)
    axes[2].set_xlim(0, 112)
    axes[2].set_xlabel("Xác suất (%)")
    axes[2].set_title(f"Top-{len(top_preds)} Dự đoán ({latency_ms:.2f} ms)")
    axes[2].grid(axis="x", linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def _save_batch_visualization(
    results: List[Dict],
    save_path: str,
    max_display: int = 20,
) -> None:
    dir_name = os.path.dirname(save_path)
    if dir_name:
        Path(dir_name).mkdir(parents=True, exist_ok=True)

    items = results[:max_display]
    n = len(items)
    cols = min(5, n)
    rows = math.ceil(n / cols)

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.1, rows * 3.4))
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

    fig.suptitle(f"CIFAR-10 External Inference (Top-3 Predictions, {n} images)", fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def main():
    args = parse_args()
    device = torch.device(args.device) if args.device else get_device()

    # Tự động đọc config nhúng trong checkpoint nếu không truyền --config tường minh
    ckpt_raw = torch.load(args.checkpoint, map_location=device, weights_only=False)
    if args.config:
        config = load_config(args.config)
    elif isinstance(ckpt_raw, dict) and ckpt_raw.get("config"):
        config = ckpt_raw["config"]
    else:
        config = load_config("configs/default.yaml")

    model = build_model(config).to(device)
    load_checkpoint(model, args.checkpoint, device)
    model.eval()

    image_paths = _collect_image_paths(args.input)

    # Làm nóng (warmup) trước khi đo thời gian suy luận chính xác
    dummy = torch.zeros(1, 3, 32, 32, device=device)
    with torch.no_grad():
        for _ in range(max(1, args.warmup)):
            _ = model(dummy)
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    results = []
    latencies: List[float] = []

    print("\n==================== KẾT QUẢ SUY LUẬN (INFERENCE P2) ====================")
    print(f"Checkpoint : {args.checkpoint}")
    print(f"Mô hình    : {config['model']['name']} | Thiết bị: {device} | Số ảnh: {len(image_paths)}")
    print("-------------------------------------------------------------------------")

    for img_path in image_paths:
        tensor, orig_img, resized_img = preprocess_input(img_path)
        top_preds, latency_ms = _predict_single(model, tensor, device, top_k=args.top_k)
        latencies.append(latency_ms)

        filename = os.path.basename(img_path)
        top_str = " | ".join(f"{rank}. {cls} ({prob:.2f}%)" for rank, (cls, prob) in enumerate(top_preds, 1))
        print(f"[{filename}] ({latency_ms:.2f} ms) -> {top_str}")

        results.append(
            {
                "filename": filename,
                "path": img_path,
                "orig_img": orig_img,
                "resized_img": resized_img,
                "top_preds": top_preds,
                "latency_ms": latency_ms,
            }
        )

    lat_arr = np.asarray(latencies, dtype=np.float64)
    print("-------------------------------------------------------------------------")
    print(
        f"Thời gian suy luận trung bình: {lat_arr.mean():.2f} ± {lat_arr.std():.2f} ms/ảnh "
        f"(~{1000.0 / max(lat_arr.mean(), 1e-6):.1f} FPS ở batch=1)"
    )
    print("=========================================================================\n")

    if args.save_result:
        if len(results) == 1:
            r = results[0]
            _save_single_visualization(
                r["orig_img"], r["resized_img"], r["top_preds"], r["latency_ms"], args.save_result
            )
        else:
            _save_batch_visualization(results, args.save_result)
        print(f"Đã lưu hình ảnh minh họa suy luận tại: {args.save_result}")


if __name__ == "__main__":
    main()
