import argparse
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
import torch
import torchvision.transforms.functional as TF

from src.dataset import CLASS_NAMES, IMAGE_EXTENSIONS, IMAGENET_MEAN, IMAGENET_STD
from src.models import build_model, decode_yolov1_predictions
from src.utils import get_device, load_config
from src.visualize import draw_boxes_on_ax, plot_multi_model_inference_grid


def parse_args():
    parser = argparse.ArgumentParser(
        description="Inference Detection trên ảnh ngoài bộ dữ liệu (hỗ trợ từng model hoặc ghép bảng so sánh 4 model)"
    )
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Đường dẫn tới 1 ảnh hoặc 1 thư mục ảnh ngoài bộ dữ liệu (~20 ảnh)",
    )
    parser.add_argument(
        "--model_type",
        type=str,
        default="faster_rcnn",
        choices=["faster_rcnn", "mini_yolov1", "yolov5n", "yolov8n"],
        help="Loại model khi chạy đơn lẻ (bỏ qua nếu bật --compare_all)",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Đường dẫn checkpoint model đơn lẻ",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="File YAML cấu hình (tùy chọn, dùng cho faster_rcnn hoặc mini_yolov1)",
    )
    parser.add_argument(
        "--compare_all",
        action="store_true",
        help="Chạy cả 4 model (Faster R-CNN, Mini YOLOv1, YOLOv5n, YOLOv8n) trên cùng ảnh và ghép bảng so sánh",
    )
    parser.add_argument(
        "--frcnn_ckpt",
        type=str,
        default="outputs/checkpoints/p3_frcnn_mobilenetv3_baseline/best_model.pt",
        help="Checkpoint Faster R-CNN",
    )
    parser.add_argument(
        "--yolov1_ckpt",
        type=str,
        default="outputs/checkpoints/p4_mini_yolov1_baseline/best_model.pt",
        help="Checkpoint Mini YOLOv1",
    )
    parser.add_argument(
        "--yolov5n_ckpt",
        type=str,
        default="outputs/checkpoints/p4_yolov5n/best.pt",
        help="Checkpoint Ultralytics YOLOv5n",
    )
    parser.add_argument(
        "--yolov8n_ckpt",
        type=str,
        default="outputs/checkpoints/p4_yolov8n/best.pt",
        help="Checkpoint Ultralytics YOLOv8n",
    )
    parser.add_argument("--conf_thresh", type=float, default=0.5, help="Ngưỡng điểm tin cậy (mặc định: 0.5)")
    parser.add_argument("--nms_thresh", type=float, default=0.5, help="Ngưỡng NMS IoU (mặc định: 0.5)")
    parser.add_argument("--imgsz", type=int, default=512, help="Kích thước suy luận cho Ultralytics")
    parser.add_argument(
        "--save_dir",
        type=str,
        default="outputs/inference",
        help="Thư mục lưu ảnh xuất và bảng so sánh trực quan",
    )
    return parser.parse_args()


def _collect_image_paths(input_path: str) -> List[Path]:
    p = Path(input_path)
    if p.is_file():
        return [p]
    if p.is_dir():
        imgs = sorted(
            [
                f
                for f in p.iterdir()
                if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS
            ],
            key=lambda x: x.name,
        )
        if not imgs:
            raise FileNotFoundError(f"Không tìm thấy file ảnh hợp lệ trong {input_path}")
        return imgs
    raise FileNotFoundError(f"Đường dẫn không tồn tại: {input_path}")


class _FasterRCNNPredictor:
    def __init__(self, ckpt_path: str, cfg_path: Optional[str], device: torch.device, nms_thresh: float):
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        cfg = ckpt.get("config") or (load_config(cfg_path) if cfg_path else {"model": {"name": "faster_rcnn_mobilenet_v3", "pretrained": False}, "data": {"num_classes": 4}})
        cfg["model"]["pretrained"] = False
        self.model = build_model(cfg).to(device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.roi_heads.nms_thresh = float(nms_thresh)
        self.model.eval()
        self.device = device

    @torch.no_grad()
    def predict(self, pil_img: Image.Image, conf_thresh: float) -> Tuple[Dict[str, torch.Tensor], float]:
        img_t = TF.to_tensor(pil_img).to(self.device)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()
        out = self.model([img_t])[0]
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        dt_ms = (time.perf_counter() - t0) * 1000.0

        scores = out["scores"].detach().cpu()
        keep = scores >= conf_thresh
        return (
            {
                "boxes": out["boxes"].detach().cpu()[keep],
                "scores": scores[keep],
                "labels": (out["labels"].detach().cpu()[keep] - 1).clamp(min=0),
            },
            dt_ms,
        )


class _MiniYOLOv1Predictor:
    def __init__(self, ckpt_path: str, cfg_path: Optional[str], device: torch.device, nms_thresh: float):
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        cfg = ckpt.get("config") or (load_config(cfg_path) if cfg_path else load_config("configs/p4_mini_yolov1.yaml"))
        cfg["model"]["pretrained"] = False
        self.model = build_model(cfg).to(device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()
        self.device = device
        self.img_size = int(cfg.get("data", {}).get("img_size", 448))
        self.grid_size = int(cfg.get("model", {}).get("grid_size", 7))
        self.num_boxes = int(cfg.get("model", {}).get("num_boxes", 2))
        self.nms_thresh = float(nms_thresh)

    @torch.no_grad()
    def predict(self, pil_img: Image.Image, conf_thresh: float) -> Tuple[Dict[str, torch.Tensor], float]:
        orig_w, orig_h = pil_img.size
        resized = pil_img.resize((self.img_size, self.img_size), Image.BILINEAR)
        t_img = TF.normalize(TF.to_tensor(resized), mean=IMAGENET_MEAN, std=IMAGENET_STD).unsqueeze(0).to(self.device)

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()
        raw = self.model(t_img)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        dt_ms = (time.perf_counter() - t0) * 1000.0

        dec = decode_yolov1_predictions(
            preds=raw,
            orig_sizes=[(orig_h, orig_w)],
            grid_size=self.grid_size,
            num_boxes=self.num_boxes,
            conf_thresh=conf_thresh,
            nms_thresh=self.nms_thresh,
        )[0]
        return dec, dt_ms


class _UltralyticsPredictor:
    def __init__(self, ckpt_path: str, imgsz: int, nms_thresh: float, device: torch.device):
        from ultralytics import YOLO

        self.model = YOLO(ckpt_path)
        self.imgsz = int(imgsz)
        self.nms_thresh = float(nms_thresh)
        self.device = device
        self.dev_arg = "0" if device.type == "cuda" else "cpu"

    def predict(self, pil_img: Image.Image, conf_thresh: float) -> Tuple[Dict[str, torch.Tensor], float]:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()
        res = self.model.predict(
            source=pil_img,
            imgsz=self.imgsz,
            conf=conf_thresh,
            iou=self.nms_thresh,
            device=self.dev_arg,
            verbose=False,
        )[0]
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        dt_ms = (time.perf_counter() - t0) * 1000.0

        if res.boxes is not None and len(res.boxes) > 0:
            return (
                {
                    "boxes": res.boxes.xyxy.detach().cpu().float(),
                    "scores": res.boxes.conf.detach().cpu().float(),
                    "labels": res.boxes.cls.detach().cpu().long(),
                },
                dt_ms,
            )
        return (
            {
                "boxes": torch.zeros((0, 4), dtype=torch.float32),
                "scores": torch.zeros((0,), dtype=torch.float32),
                "labels": torch.zeros((0,), dtype=torch.int64),
            },
            dt_ms,
        )


def _save_single_annotated(
    pil_img: Image.Image,
    pred: Dict[str, torch.Tensor],
    save_path: Path,
    title: str,
    conf_thresh: float,
) -> None:
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.5, 5.2))
    draw_boxes_on_ax(
        ax,
        image=pil_img,
        boxes=pred["boxes"],
        labels=pred["labels"],
        scores=pred["scores"],
        class_names=CLASS_NAMES,
        title=title,
        conf_thresh=conf_thresh,
    )
    plt.tight_layout()
    plt.savefig(str(save_path), dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    device = get_device()
    img_paths = _collect_image_paths(args.input)
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    if args.compare_all:
        predictors: Dict[str, Any] = {}
        candidates = [
            ("Faster R-CNN", args.frcnn_ckpt, lambda p: _FasterRCNNPredictor(p, args.config, device, args.nms_thresh)),
            ("Mini YOLOv1", args.yolov1_ckpt, lambda p: _MiniYOLOv1Predictor(p, args.config, device, args.nms_thresh)),
            ("YOLOv5n", args.yolov5n_ckpt, lambda p: _UltralyticsPredictor(p, args.imgsz, args.nms_thresh, device)),
            ("YOLOv8n", args.yolov8n_ckpt, lambda p: _UltralyticsPredictor(p, args.imgsz, args.nms_thresh, device)),
        ]
        for name, ckpt_p, factory in candidates:
            if ckpt_p and os.path.exists(ckpt_p):
                predictors[name] = factory(ckpt_p)
            else:
                print(f"[Cảnh báo] Bỏ qua '{name}' vì chưa có checkpoint tại: {ckpt_p}")

        if not predictors:
            raise FileNotFoundError("Không tìm thấy checkpoint nào để chạy --compare_all!")

        model_names = list(predictors.keys())
        # Warm-up 1 lượt trên ảnh đầu tiên
        with Image.open(img_paths[0]) as im0:
            warm_im = im0.convert("RGB")
            for pred_obj in predictors.values():
                pred_obj.predict(warm_im, args.conf_thresh)

        timings: Dict[str, List[float]] = {m: [] for m in model_names}
        grid_rows: List[Dict[str, Any]] = []

        for img_p in img_paths:
            with Image.open(img_p) as im:
                pil_im = im.convert("RGB")
            preds_map: Dict[str, Any] = {}
            for m_name, pred_obj in predictors.items():
                pred, dt_ms = pred_obj.predict(pil_im, args.conf_thresh)
                preds_map[m_name] = pred
                timings[m_name].append(dt_ms)
            grid_rows.append(
                {
                    "image": pil_im,
                    "image_name": img_p.name,
                    "preds": preds_map,
                }
            )

        grid_path = save_dir / "inference_4models_comparison.png"
        plot_multi_model_inference_grid(
            rows=grid_rows[:12],
            model_names=model_names,
            save_path=str(grid_path),
            class_names=CLASS_NAMES,
            conf_thresh=args.conf_thresh,
        )
        print(f"\n[Inference 4 Models] Đã lưu bảng so sánh trực quan tại: {grid_path}")
        for m_name, ms_list in timings.items():
            avg_ms = sum(ms_list) / max(len(ms_list), 1)
            fps = 1000.0 / max(avg_ms, 1e-6)
            print(f"  - {m_name:14s}: {avg_ms:.2f} ms/ảnh | {fps:.1f} FPS (batch=1, {len(ms_list)} ảnh)")
        return

    # Chế độ 1 model đơn lẻ
    default_ckpts = {
        "faster_rcnn": args.frcnn_ckpt,
        "mini_yolov1": args.yolov1_ckpt,
        "yolov5n": args.yolov5n_ckpt,
        "yolov8n": args.yolov8n_ckpt,
    }
    ckpt_path = args.checkpoint or default_ckpts[args.model_type]
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Không tìm thấy checkpoint: {ckpt_path}")

    if args.model_type == "faster_rcnn":
        predictor = _FasterRCNNPredictor(ckpt_path, args.config, device, args.nms_thresh)
    elif args.model_type == "mini_yolov1":
        predictor = _MiniYOLOv1Predictor(ckpt_path, args.config, device, args.nms_thresh)
    else:
        predictor = _UltralyticsPredictor(ckpt_path, args.imgsz, args.nms_thresh, device)

    # Warm-up
    with Image.open(img_paths[0]) as im0:
        predictor.predict(im0.convert("RGB"), args.conf_thresh)

    times_ms: List[float] = []
    for img_p in img_paths:
        with Image.open(img_p) as im:
            pil_im = im.convert("RGB")
        pred, dt_ms = predictor.predict(pil_im, args.conf_thresh)
        times_ms.append(dt_ms)

        det_summary = [
            f"{CLASS_NAMES[int(l)]}:{float(s):.2f}"
            for l, s in zip(pred["labels"].tolist(), pred["scores"].tolist())
        ]
        print(f"  [{img_p.name}] ({dt_ms:.1f} ms) -> {det_summary if det_summary else 'Không phát hiện'}")
        out_file = save_dir / f"{args.model_type}_{img_p.stem}.png"
        _save_single_annotated(
            pil_img=pil_im,
            pred=pred,
            save_path=out_file,
            title=f"{args.model_type} | {img_p.name} ({dt_ms:.1f} ms)",
            conf_thresh=args.conf_thresh,
        )

    avg_ms = sum(times_ms) / max(len(times_ms), 1)
    fps = 1000.0 / max(avg_ms, 1e-6)
    print(f"\n[Inference {args.model_type}] Trung bình: {avg_ms:.2f} ms/ảnh | {fps:.1f} FPS | Ảnh lưu tại: {save_dir}")


if __name__ == "__main__":
    main()
