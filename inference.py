import argparse
import json
import math
import os
from pathlib import Path
import time
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F
from torchvision import transforms

from src.dataset import CIFAR10_CLASSES, CIFAR10_MEAN, CIFAR10_STD
from src.models import build_model
from src.utils import get_device, load_checkpoint, load_config, save_json

VALID_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

# 10 ảnh mẫu công khai ngoài CIFAR-10 đại diện 10 lớp (Wikimedia Commons / GitHub công khai)
EXTERNAL_SAMPLE_URLS: Dict[str, str] = {
    "airplane": "https://upload.wikimedia.org/wikipedia/commons/thumb/e/e0/Airbus_A320_Lufthansa_D-AIZC.jpg/320px-Airbus_A320_Lufthansa_D-AIZC.jpg",
    "automobile": "https://upload.wikimedia.org/wikipedia/commons/thumb/1/18/2018_Toyota_Corolla_%28ZRE172R%29_Ascent_sedan_%282018-09-17%29_01.jpg/320px-2018_Toyota_Corolla_%28ZRE172R%29_Ascent_sedan_%282018-09-17%29_01.jpg",
    "bird": "https://upload.wikimedia.org/wikipedia/commons/thumb/3/32/House_sparrow04.jpg/320px-House_sparrow04.jpg",
    "cat": "https://upload.wikimedia.org/wikipedia/commons/thumb/3/3a/Cat03.jpg/320px-Cat03.jpg",
    "deer": "https://upload.wikimedia.org/wikipedia/commons/thumb/6/6b/White-tailed_deer.jpg/320px-White-tailed_deer.jpg",
    "dog": "https://upload.wikimedia.org/wikipedia/commons/thumb/2/26/YellowLabradorLooking_new.jpg/320px-YellowLabradorLooking_new.jpg",
    "frog": "https://upload.wikimedia.org/wikipedia/commons/thumb/5/55/Atelopus_zeteki1.jpg/320px-Atelopus_zeteki1.jpg",
    "horse": "https://upload.wikimedia.org/wikipedia/commons/thumb/d/de/Nokota_Horses_cropped.jpg/320px-Nokota_Horses_cropped.jpg",
    "ship": "https://upload.wikimedia.org/wikipedia/commons/thumb/2/2d/Container_ship_MSC_Oscar.jpg/320px-Container_ship_MSC_Oscar.jpg",
    "truck": "https://upload.wikimedia.org/wikipedia/commons/thumb/1/11/Freightliner_M2_106_6x4_heavy_dump_truck.jpg/320px-Freightliner_M2_106_6x4_heavy_dump_truck.jpg",
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Suy luận P9 (1 model hoặc so sánh No-Cutout vs Cutout trên ảnh ngoài CIFAR-10 & ảnh bị che khuất)"
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="File cấu hình YAML (tự động đọc từ checkpoint nếu có, mặc định dùng configs/default.yaml)",
    )
    parser.add_argument(
        "--checkpoint",
        "--checkpoint_no_cutout",
        dest="checkpoint",
        type=str,
        default="outputs/checkpoints/p9_cutout_len0/best_model.pt",
        help="Checkpoint chính (hoặc model KHÔNG Cutout khi dùng chế độ so sánh)",
    )
    parser.add_argument(
        "--checkpoint_cutout",
        type=str,
        default=None,
        help="Checkpoint model CÓ Cutout (bật chế độ so sánh trực tiếp No-Cutout vs Cutout)",
    )
    parser.add_argument(
        "--input",
        type=str,
        default="./data/external_p9",
        help="Đường dẫn 1 ảnh bất kỳ hoặc thư mục ảnh ngoài CIFAR-10",
    )
    parser.add_argument(
        "--prepare_demo_external",
        action="store_true",
        help="Tự động chuẩn bị 20 ảnh ngoài CIFAR-10 (10 ảnh sạch + 10 ảnh bị che khuất một phần) vào --input",
    )
    parser.add_argument(
        "--generate_occluded_variants",
        action="store_true",
        help="Sinh thêm bản che khuất một phần cho các ảnh trong --input nếu chưa có",
    )
    parser.add_argument("--top_k", type=int, default=3, help="Số lớp top-k cần trả về (mặc định: 3)")
    parser.add_argument("--warmup", type=int, default=5, help="Số lượt làm nóng GPU trước khi đo latency")
    parser.add_argument(
        "--save_result",
        type=str,
        default="outputs/figures/p9_inference_comparison.png",
        help="Đường dẫn lưu hình minh họa kết quả suy luận",
    )
    parser.add_argument(
        "--save_summary",
        type=str,
        default="outputs/results/p9_inference_comparison.json",
        help="Đường dẫn lưu báo cáo JSON khi chạy chế độ so sánh 2 model",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        choices=["cpu", "cuda"],
        help="Ép thiết bị suy luận (mặc định tự động chọn CUDA nếu có)",
    )
    return parser.parse_args()


def _draw_fallback_object(cls_name: str, size: int = 256) -> Image.Image:
    """Tạo ảnh tổng hợp độ phân giải cao dự phòng khi môi trường ngoại tuyến không tải được URL."""
    img = Image.new("RGB", (size, size), (175, 208, 235))
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, size // 2, size, size], fill=(110, 155, 95))

    if cls_name == "airplane":
        draw.polygon([(40, 125), (215, 110), (190, 138), (55, 145)], fill=(235, 238, 242))
        draw.polygon([(115, 70), (145, 70), (130, 175), (105, 175)], fill=(205, 212, 222))
    elif cls_name == "automobile":
        draw.rectangle([40, 140, 215, 185], fill=(200, 45, 45))
        draw.polygon([(70, 140), (100, 102), (165, 102), (190, 140)], fill=(220, 65, 65))
        draw.ellipse([60, 170, 96, 206], fill=(30, 30, 35))
        draw.ellipse([160, 170, 196, 206], fill=(30, 30, 35))
    elif cls_name == "bird":
        draw.ellipse([85, 105, 175, 165], fill=(135, 95, 60))
        draw.ellipse([155, 82, 195, 120], fill=(150, 105, 70))
        draw.polygon([(192, 95), (220, 104), (192, 112)], fill=(230, 175, 40))
    elif cls_name == "cat":
        draw.ellipse([78, 95, 178, 195], fill=(215, 145, 75))
        draw.polygon([(85, 105), (96, 62), (120, 96)], fill=(215, 145, 75))
        draw.polygon([(171, 105), (160, 62), (136, 96)], fill=(215, 145, 75))
    elif cls_name == "deer":
        draw.rectangle([75, 128, 175, 175], fill=(165, 110, 60))
        draw.rectangle([155, 85, 176, 135], fill=(165, 110, 60))
        draw.line([(165, 85), (150, 50), (140, 62)], fill=(95, 65, 35), width=4)
        draw.line([(170, 85), (186, 50), (196, 62)], fill=(95, 65, 35), width=4)
    elif cls_name == "dog":
        draw.ellipse([75, 95, 185, 188], fill=(210, 175, 115))
        draw.ellipse([66, 98, 98, 152], fill=(155, 115, 65))
        draw.ellipse([162, 98, 194, 152], fill=(155, 115, 65))
    elif cls_name == "frog":
        draw.ellipse([75, 110, 185, 188], fill=(65, 165, 65))
        draw.ellipse([90, 92, 118, 120], fill=(235, 215, 60))
        draw.ellipse([142, 92, 170, 120], fill=(235, 215, 60))
    elif cls_name == "horse":
        draw.rectangle([70, 120, 175, 172], fill=(115, 65, 38))
        draw.polygon([(155, 130), (182, 72), (204, 88), (185, 138)], fill=(115, 65, 38))
    elif cls_name == "ship":
        draw.rectangle([0, 135, size, size], fill=(35, 105, 170))
        draw.polygon([(40, 145), (215, 145), (190, 185), (65, 185)], fill=(180, 48, 42))
        draw.rectangle([85, 102, 165, 145], fill=(235, 235, 240))
    else:  # truck
        draw.rectangle([38, 102, 160, 180], fill=(70, 115, 180))
        draw.rectangle([160, 122, 216, 180], fill=(220, 225, 232))
        draw.ellipse([58, 170, 92, 204], fill=(25, 25, 30))
        draw.ellipse([166, 170, 200, 204], fill=(25, 25, 30))

    return img


def apply_partial_occlusion(img: Image.Image, seed_offset: int = 0) -> Image.Image:
    """
    Tạo phiên bản ảnh bị che khuất một phần (mô phỏng vật cản thực tế trước vật thể:
    thanh chắn, lá cây hoặc hộp che ~28-32% vùng trung tâm/lệch tâm của đối tượng).
    """
    out = img.copy()
    w, h = out.size
    rng = np.random.default_rng(900 + seed_offset)

    occ_w = int(w * rng.uniform(0.32, 0.42))
    occ_h = int(h * rng.uniform(0.34, 0.46))
    cx = int(w * rng.uniform(0.38, 0.62))
    cy = int(h * rng.uniform(0.38, 0.62))

    x1 = max(0, cx - occ_w // 2)
    y1 = max(0, cy - occ_h // 2)
    x2 = min(w, x1 + occ_w)
    y2 = min(h, y1 + occ_h)

    draw = ImageDraw.Draw(out)
    # Vật cản màu tự nhiên gần vùng tối/xám hoặc sọc chéo
    fill_color = (42, 46, 52) if seed_offset % 2 == 0 else (78, 86, 72)
    draw.rectangle([x1, y1, x2, y2], fill=fill_color)
    return out


def prepare_external_demo_images(out_dir: str = "./data/external_p9") -> List[Dict[str, Any]]:
    """
    Chuẩn bị 20 ảnh ngoài CIFAR-10 gồm:
    - 10 ảnh gốc (1 ảnh mỗi lớp của CIFAR-10).
    - 10 ảnh bị che khuất một phần tương ứng.
    Tự động tải ảnh thật từ URL công khai; nếu không có mạng sẽ dùng ảnh dự phòng.
    """
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    manifest: List[Dict[str, Any]] = []

    for idx, cls_name in enumerate(CIFAR10_CLASSES):
        clean_name = f"{idx + 1:02d}_{cls_name}_clean.png"
        occ_name = f"{idx + 11:02d}_{cls_name}_occluded.png"
        clean_file = out_path / clean_name
        occ_file = out_path / occ_name

        source = "existing"
        if not clean_file.exists():
            url = EXTERNAL_SAMPLE_URLS.get(cls_name)
            loaded_img: Optional[Image.Image] = None
            if url:
                try:
                    req = urllib.request.Request(
                        url,
                        headers={"User-Agent": "Mozilla/5.0 (DL-Training-P9-Research)"},
                    )
                    with urllib.request.urlopen(req, timeout=8) as resp:
                        from io import BytesIO

                        loaded_img = Image.open(BytesIO(resp.read())).convert("RGB")
                        source = "wikimedia"
                except Exception:
                    loaded_img = None

            if loaded_img is None:
                loaded_img = _draw_fallback_object(cls_name)
                source = "synthetic_fallback"

            loaded_img.save(clean_file)
        else:
            loaded_img = Image.open(clean_file).convert("RGB")

        if not occ_file.exists():
            occ_img = apply_partial_occlusion(loaded_img, seed_offset=idx)
            occ_img.save(occ_file)

        manifest.append(
            {
                "filename": clean_name,
                "true_label": cls_name,
                "condition": "clean",
                "source": source,
            }
        )
        manifest.append(
            {
                "filename": occ_name,
                "true_label": cls_name,
                "condition": "occluded",
                "source": source,
            }
        )

    save_json({"images": manifest}, str(out_path / "manifest.json"))
    return manifest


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
    tensor = transform(resized_img).unsqueeze(0)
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


def _infer_metadata_from_filename(
    filename: str,
    manifest_map: Dict[str, Dict[str, Any]],
) -> Tuple[Optional[str], str]:
    if filename in manifest_map:
        item = manifest_map[filename]
        return item.get("true_label"), str(item.get("condition", "unknown"))

    lower = filename.lower()
    condition = "occluded" if ("occlud" in lower or "masked" in lower or "cut" in lower) else "clean"
    true_label = None
    for cls_name in CIFAR10_CLASSES:
        if cls_name in lower:
            true_label = cls_name
            break
    return true_label, condition


def _load_model_from_checkpoint(
    checkpoint_path: str,
    config_override: Optional[str],
    device: torch.device,
) -> Tuple[torch.nn.Module, Dict[str, Any]]:
    ckpt_raw = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if config_override:
        config = load_config(config_override)
    elif isinstance(ckpt_raw, dict) and ckpt_raw.get("config"):
        config = ckpt_raw["config"]
    else:
        config = load_config("configs/default.yaml")

    model = build_model(config).to(device)
    load_checkpoint(model, checkpoint_path, device)
    model.eval()
    return model, config


def _predict_single(
    model: torch.nn.Module,
    tensor: torch.Tensor,
    device: torch.device,
    top_k: int = 3,
) -> Tuple[List[Tuple[str, float]], torch.Tensor, float]:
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
    return top_predictions, probs.detach().cpu(), latency_ms


def _warmup_model(model: torch.nn.Module, device: torch.device, warmup: int) -> None:
    dummy = torch.zeros(1, 3, 32, 32, device=device)
    with torch.no_grad():
        for _ in range(max(1, warmup)):
            _ = model(dummy)
    if device.type == "cuda":
        torch.cuda.synchronize(device)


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
    results: List[Dict[str, Any]],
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


def _save_dual_comparison_visualization(
    results: List[Dict[str, Any]],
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

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.5, rows * 4.0))
    axes_flat = np.atleast_1d(axes).ravel()

    for idx in range(rows * cols):
        ax = axes_flat[idx]
        if idx < n:
            item = items[idx]
            ax.imshow(item["orig_img"])
            no_top1, no_p1 = item["no_cutout_top"][0]
            cut_top1, cut_p1 = item["cutout_top"][0]
            cond_tag = "OCC" if item["condition"] == "occluded" else "CLN"
            true_str = f"GT:{item['true_label']} | " if item["true_label"] else ""
            ax.set_title(
                f"[{cond_tag}] {true_str}{item['filename']}\n"
                f"NoCut: {no_top1} ({no_p1:.1f}%)\n"
                f"Cut16: {cut_top1} ({cut_p1:.1f}%)",
                fontsize=7.8,
            )
        ax.axis("off")

    fig.suptitle(
        f"P9 External & Occluded Inference: No-Cutout vs Cutout L=16 ({n} images)",
        fontsize=12.5,
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def _run_single_mode(args, device: torch.device, image_paths: List[str]) -> None:
    model, config = _load_model_from_checkpoint(args.checkpoint, args.config, device)
    _warmup_model(model, device, args.warmup)

    results = []
    latencies: List[float] = []

    print("\n==================== KẾT QUẢ SUY LUẬN (INFERENCE P9) ====================")
    print(f"Checkpoint : {args.checkpoint}")
    print(f"Mô hình    : {config['model']['name']} | Thiết bị: {device} | Số ảnh: {len(image_paths)}")
    print("-------------------------------------------------------------------------")

    for img_path in image_paths:
        tensor, orig_img, resized_img = preprocess_input(img_path)
        top_preds, _, latency_ms = _predict_single(model, tensor, device, top_k=args.top_k)
        latencies.append(latency_ms)

        filename = os.path.basename(img_path)
        top_str = " | ".join(
            f"{rank}. {cls} ({prob:.2f}%)" for rank, (cls, prob) in enumerate(top_preds, 1)
        )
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


def _run_dual_comparison_mode(
    args,
    device: torch.device,
    image_paths: List[str],
    manifest_map: Dict[str, Dict[str, Any]],
) -> None:
    model_nocut, cfg_nocut = _load_model_from_checkpoint(args.checkpoint, args.config, device)
    model_cut, cfg_cut = _load_model_from_checkpoint(args.checkpoint_cutout, None, device)

    _warmup_model(model_nocut, device, args.warmup)
    _warmup_model(model_cut, device, args.warmup)

    records: List[Dict[str, Any]] = []
    vis_items: List[Dict[str, Any]] = []
    lat_nocut: List[float] = []
    lat_cut: List[float] = []

    print("\n================ SO SÁNH SUY LUẬN P9: NO-CUTOUT vs CUTOUT ================")
    print(f"No-Cutout Ckpt : {args.checkpoint} ({cfg_nocut['project_name']})")
    print(f"Cutout Ckpt    : {args.checkpoint_cutout} ({cfg_cut['project_name']})")
    print(f"Thiết bị       : {device} | Số ảnh: {len(image_paths)}")
    print("--------------------------------------------------------------------------")

    for img_path in image_paths:
        filename = os.path.basename(img_path)
        true_label, condition = _infer_metadata_from_filename(filename, manifest_map)
        tensor, orig_img, resized_img = preprocess_input(img_path)

        no_top, no_probs, t_no = _predict_single(model_nocut, tensor, device, top_k=args.top_k)
        cut_top, cut_probs, t_cut = _predict_single(model_cut, tensor, device, top_k=args.top_k)
        lat_nocut.append(t_no)
        lat_cut.append(t_cut)

        no_true_prob = (
            float(no_probs[CIFAR10_CLASSES.index(true_label)].item() * 100.0)
            if true_label in CIFAR10_CLASSES
            else None
        )
        cut_true_prob = (
            float(cut_probs[CIFAR10_CLASSES.index(true_label)].item() * 100.0)
            if true_label in CIFAR10_CLASSES
            else None
        )

        no_str = " | ".join(f"{c} ({p:.1f}%)" for c, p in no_top)
        cut_str = " | ".join(f"{c} ({p:.1f}%)" for c, p in cut_top)
        gt_tag = f"GT={true_label}" if true_label else "GT=?"
        print(f"[{condition.upper():8s}] {filename} ({gt_tag})")
        print(f"  No-Cutout ({t_no:.2f} ms): {no_str}")
        print(f"  Cutout    ({t_cut:.2f} ms): {cut_str}")

        records.append(
            {
                "filename": filename,
                "condition": condition,
                "true_label": true_label,
                "no_cutout_top1": no_top[0][0],
                "no_cutout_conf": round(no_top[0][1], 2),
                "no_cutout_top3": [[c, round(p, 2)] for c, p in no_top],
                "no_cutout_true_prob": round(no_true_prob, 2) if no_true_prob is not None else None,
                "cutout_top1": cut_top[0][0],
                "cutout_conf": round(cut_top[0][1], 2),
                "cutout_top3": [[c, round(p, 2)] for c, p in cut_top],
                "cutout_true_prob": round(cut_true_prob, 2) if cut_true_prob is not None else None,
                "disagree_top1": bool(no_top[0][0] != cut_top[0][0]),
            }
        )
        vis_items.append(
            {
                "filename": filename,
                "condition": condition,
                "true_label": true_label,
                "orig_img": orig_img,
                "resized_img": resized_img,
                "no_cutout_top": no_top,
                "cutout_top": cut_top,
            }
        )

    def _subset_metrics(items: List[Dict[str, Any]]) -> Dict[str, Any]:
        labeled = [r for r in items if r["true_label"] in CIFAR10_CLASSES]
        if not labeled:
            return {"count": len(items), "labeled": 0}
        no_top1_acc = sum(r["no_cutout_top1"] == r["true_label"] for r in labeled) / len(labeled) * 100.0
        cut_top1_acc = sum(r["cutout_top1"] == r["true_label"] for r in labeled) / len(labeled) * 100.0
        no_top3_acc = (
            sum(r["true_label"] in [c for c, _ in r["no_cutout_top3"]] for r in labeled)
            / len(labeled)
            * 100.0
        )
        cut_top3_acc = (
            sum(r["true_label"] in [c for c, _ in r["cutout_top3"]] for r in labeled)
            / len(labeled)
            * 100.0
        )
        no_mean_p = float(np.mean([r["no_cutout_true_prob"] for r in labeled]))
        cut_mean_p = float(np.mean([r["cutout_true_prob"] for r in labeled]))
        return {
            "count": len(items),
            "labeled": len(labeled),
            "no_cutout_top1_acc": round(no_top1_acc, 2),
            "cutout_top1_acc": round(cut_top1_acc, 2),
            "no_cutout_top3_acc": round(no_top3_acc, 2),
            "cutout_top3_acc": round(cut_top3_acc, 2),
            "no_cutout_mean_true_prob": round(no_mean_p, 2),
            "cutout_mean_true_prob": round(cut_mean_p, 2),
        }

    clean_items = [r for r in records if r["condition"] == "clean"]
    occ_items = [r for r in records if r["condition"] == "occluded"]
    disagreements = sum(r["disagree_top1"] for r in records)

    lat_no_arr = np.asarray(lat_nocut, dtype=np.float64)
    lat_cut_arr = np.asarray(lat_cut, dtype=np.float64)

    summary = {
        "checkpoint_no_cutout": args.checkpoint,
        "checkpoint_cutout": args.checkpoint_cutout,
        "num_images": len(records),
        "top1_disagreements": disagreements,
        "latency_ms": {
            "no_cutout_mean": round(float(lat_no_arr.mean()), 3),
            "no_cutout_std": round(float(lat_no_arr.std()), 3),
            "cutout_mean": round(float(lat_cut_arr.mean()), 3),
            "cutout_std": round(float(lat_cut_arr.std()), 3),
        },
        "overall": _subset_metrics(records),
        "clean_subset": _subset_metrics(clean_items),
        "occluded_subset": _subset_metrics(occ_items),
        "per_image": records,
    }

    print("--------------------------------------------------------------------------")
    print(
        f"Latency batch=1 | No-Cutout: {lat_no_arr.mean():.2f}±{lat_no_arr.std():.2f} ms | "
        f"Cutout: {lat_cut_arr.mean():.2f}±{lat_cut_arr.std():.2f} ms"
    )
    print(f"Khác biệt Top-1 giữa 2 model: {disagreements}/{len(records)} ảnh")
    if summary["clean_subset"].get("labeled", 0) > 0:
        cs = summary["clean_subset"]
        print(
            f"[Ảnh sạch ({cs['labeled']} ảnh)] Top-1: No-Cutout={cs['no_cutout_top1_acc']:.1f}% vs "
            f"Cutout={cs['cutout_top1_acc']:.1f}% | Mean True Prob: {cs['no_cutout_mean_true_prob']:.1f}% -> {cs['cutout_mean_true_prob']:.1f}%"
        )
    if summary["occluded_subset"].get("labeled", 0) > 0:
        os_m = summary["occluded_subset"]
        print(
            f"[Ảnh che khuất ({os_m['labeled']} ảnh)] Top-1: No-Cutout={os_m['no_cutout_top1_acc']:.1f}% vs "
            f"Cutout={os_m['cutout_top1_acc']:.1f}% | Mean True Prob: {os_m['no_cutout_mean_true_prob']:.1f}% -> {os_m['cutout_mean_true_prob']:.1f}%"
        )
    print("==========================================================================\n")

    if args.save_result:
        _save_dual_comparison_visualization(vis_items, args.save_result)
        print(f"Đã lưu hình so sánh suy luận tại: {args.save_result}")
    if args.save_summary:
        save_json(summary, args.save_summary)
        print(f"Đã lưu kết quả chi tiết JSON tại: {args.save_summary}")


def main():
    args = parse_args()
    device = torch.device(args.device) if args.device else get_device()

    manifest_map: Dict[str, Dict[str, Any]] = {}
    if args.prepare_demo_external:
        manifest = prepare_external_demo_images(args.input)
        manifest_map = {item["filename"]: item for item in manifest}
    else:
        manifest_file = os.path.join(args.input, "manifest.json") if os.path.isdir(args.input) else None
        if manifest_file and os.path.exists(manifest_file):
            with open(manifest_file, "r", encoding="utf-8") as f:
                raw_m = json.load(f)
            for item in raw_m.get("images", []):
                manifest_map[item["filename"]] = item

    image_paths = _collect_image_paths(args.input)

    if args.generate_occluded_variants and os.path.isdir(args.input):
        generated = False
        for idx, p in enumerate(list(image_paths)):
            fname = os.path.basename(p)
            stem, ext = os.path.splitext(fname)
            if "occlud" in stem.lower():
                continue
            occ_path = os.path.join(args.input, f"{stem}_occluded{ext}")
            if not os.path.exists(occ_path):
                img = Image.open(p).convert("RGB")
                apply_partial_occlusion(img, seed_offset=idx).save(occ_path)
                generated = True
        if generated:
            image_paths = _collect_image_paths(args.input)

    if args.checkpoint_cutout:
        _run_dual_comparison_mode(args, device, image_paths, manifest_map)
    else:
        _run_single_mode(args, device, image_paths)


if __name__ == "__main__":
    main()
