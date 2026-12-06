"""
Script tách riêng hoàn toàn cho Ultralytics (YOLOv5n & YOLOv8n) trên bộ dữ liệu African Wildlife.
Chạy độc lập với `main.py` (Faster R-CNN & Mini YOLOv1), mặc định dùng ít epoch (`epochs=20, patience=5`)
và FP32 (`amp=False`) theo đúng lộ trình.

Ví dụ chạy:
    python train_ultralytics.py --config configs/p4_yolov5n.yaml
    python train_ultralytics.py --config configs/p4_yolov8n.yaml --epochs 20
"""

import argparse
from pathlib import Path
import shutil
import time
from typing import Any, Dict, List

from PIL import Image
import torch

from src.dataset import (
    CLASS_NAMES,
    IMAGE_EXTENSIONS,
    NUM_CLASSES,
    download_african_wildlife,
    parse_yolo_label_file,
    write_african_wildlife_yaml,
)
from src.engine import measure_fps
from src.metrics import evaluate_detections
from src.utils import load_config, save_json, set_seed
from src.visualize import plot_error_analysis_grid, plot_per_class_ap


def parse_args():
    parser = argparse.ArgumentParser(
        description="Huấn luyện & đánh giá tách riêng Ultralytics YOLOv5n / YOLOv8n (ít epoch)"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/p4_yolov8n.yaml",
        help="File YAML cấu hình (configs/p4_yolov5n.yaml hoặc configs/p4_yolov8n.yaml)",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Ghi đè số epoch (mặc định 20)")
    parser.add_argument("--patience", type=int, default=None, help="Ghi đè patience early stopping")
    parser.add_argument("--batch_size", type=int, default=None, help="Ghi đè batch size")
    parser.add_argument("--imgsz", type=int, default=None, help="Ghi đè kích thước ảnh Ultralytics")
    parser.add_argument("--data_dir", type=str, default=None, help="Ghi đè thư mục dữ liệu")
    parser.add_argument("--device", type=str, default=None, help="Thiết bị GPU/CPU (ví dụ '0', '1', 'cpu')")
    parser.add_argument("--seed", type=int, default=None, help="Ghi đè seed")
    return parser.parse_args()


def _extract_key_ultralytics_params(args_yaml_path: Path) -> Dict[str, Any]:
    """Đọc file `args.yaml` do Ultralytics lưu ra để ghi lại các tham số train chính."""
    if not args_yaml_path.exists():
        return {}
    raw = load_config(str(args_yaml_path)) or {}
    keys = [
        "model",
        "epochs",
        "patience",
        "batch",
        "imgsz",
        "optimizer",
        "lr0",
        "lrf",
        "momentum",
        "weight_decay",
        "warmup_epochs",
        "cos_lr",
        "mosaic",
        "mixup",
        "fliplr",
        "hsv_h",
        "hsv_s",
        "hsv_v",
        "amp",
        "seed",
    ]
    return {k: raw.get(k) for k in keys if k in raw}


def run_ultralytics_experiment(
    cfg: Dict[str, Any],
    device_arg: str = None,
) -> Dict[str, Any]:
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise ImportError(
            "Chưa cài đặt `ultralytics`. Hãy chạy: pip install ultralytics>=8.2.0"
        ) from exc

    project_name = str(cfg.get("project_name", "p4_ultralytics"))
    data_cfg = cfg.get("data", {})
    model_cfg = cfg.get("model", {})
    train_cfg = cfg.get("train", {})
    out_cfg = cfg.get("output", {})

    data_dir = str(data_cfg.get("data_dir", "./data/african-wildlife"))
    imgsz = int(data_cfg.get("imgsz", 512))
    batch = int(data_cfg.get("batch", 16))
    workers = int(data_cfg.get("workers", 2))

    weights_name = str(model_cfg.get("weights", "yolov8n.pt"))
    model_family = str(model_cfg.get("family", project_name))
    conf_eval = float(model_cfg.get("conf_eval", 0.001))
    iou_nms = float(model_cfg.get("iou_nms", 0.6))

    seed = int(train_cfg.get("seed", 42))
    epochs = int(train_cfg.get("epochs", 20))
    patience = int(train_cfg.get("patience", 5))
    amp = bool(train_cfg.get("amp", False))

    project_dir = str(out_cfg.get("project_dir", "./outputs/ultralytics"))
    ckpt_dir = Path(out_cfg.get("checkpoint_dir", "./outputs/checkpoints")) / project_name
    fig_dir = Path(out_cfg.get("figure_dir", "./outputs/figures"))
    res_dir = Path(out_cfg.get("result_dir", "./outputs/results"))
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)

    set_seed(seed)
    dataset_root = download_african_wildlife(data_dir)
    yaml_path = write_african_wildlife_yaml(dataset_root)

    if device_arg is not None:
        dev = device_arg
    elif torch.cuda.is_available():
        dev = "0"
    else:
        dev = "cpu"

    print("=" * 72)
    print(
        f"ULTRALYTICS SEPARATED RUN: {project_name} ({weights_name}) | "
        f"epochs={epochs}, patience={patience}, imgsz={imgsz}, amp={amp}, device={dev}"
    )
    print("=" * 72)

    yolo_model = YOLO(weights_name)
    total_params = sum(p.numel() for p in yolo_model.model.parameters())
    num_layers = len(list(yolo_model.model.modules()))
    print(f"[{project_name}] Pretrained weights={weights_name} | Params={total_params:,} | Modules={num_layers}")

    t_start = time.perf_counter()
    train_results = yolo_model.train(
        data=str(yaml_path),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        patience=patience,
        seed=seed,
        amp=amp,
        device=dev,
        workers=workers,
        project=project_dir,
        name=project_name,
        exist_ok=True,
    )
    total_train_time = time.perf_counter() - t_start

    save_dir = Path(train_results.save_dir)
    best_pt = save_dir / "weights" / "best.pt"
    if not best_pt.exists():
        best_pt = save_dir / "weights" / "last.pt"
    stable_ckpt = ckpt_dir / "best.pt"
    shutil.copy2(str(best_pt), str(stable_ckpt))

    hyperparams_used = _extract_key_ultralytics_params(save_dir / "args.yaml")

    # Nạp best checkpoint để đánh giá trên tập Test
    best_model = YOLO(str(stable_ckpt))
    native_val = best_model.val(
        data=str(yaml_path),
        split="test",
        imgsz=imgsz,
        batch=batch,
        device=dev,
        plots=True,
        verbose=False,
    )
    native_metrics = {
        k: float(v) for k, v in getattr(native_val, "results_dict", {}).items()
    }

    # Đánh giá thống nhất bằng `evaluate_detections` (từ src/metrics.py) để so sánh công bằng với FRCNN & Mini YOLOv1
    test_img_dir = dataset_root / "images" / "test"
    test_lbl_dir = dataset_root / "labels" / "test"
    test_img_paths = sorted(
        [
            p
            for p in test_img_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        ],
        key=lambda p: p.name,
    )

    predictions: List[Dict[str, Any]] = []
    ground_truths: List[Dict[str, Any]] = []
    sample_pil_images: List[Image.Image] = []

    for idx, img_path in enumerate(test_img_paths):
        with Image.open(img_path) as im:
            pil_im = im.convert("RGB")
            orig_w, orig_h = pil_im.size
        if len(sample_pil_images) < 20:
            sample_pil_images.append(pil_im)

        gt_xyxy, _, gt_labels = parse_yolo_label_file(
            test_lbl_dir / f"{img_path.stem}.txt", orig_w, orig_h
        )
        ground_truths.append(
            {
                "image_id": idx,
                "boxes": torch.as_tensor(gt_xyxy, dtype=torch.float32),
                "labels": torch.as_tensor(gt_labels, dtype=torch.int64),
                "orig_size": (orig_h, orig_w),
                "image_path": str(img_path),
            }
        )

        pred_res = best_model.predict(
            source=pil_im,
            imgsz=imgsz,
            conf=conf_eval,
            iou=iou_nms,
            device=dev,
            verbose=False,
        )[0]
        if pred_res.boxes is not None and len(pred_res.boxes) > 0:
            p_boxes = pred_res.boxes.xyxy.detach().cpu().float()
            p_scores = pred_res.boxes.conf.detach().cpu().float()
            p_labels = pred_res.boxes.cls.detach().cpu().long()
        else:
            p_boxes = torch.zeros((0, 4), dtype=torch.float32)
            p_scores = torch.zeros((0,), dtype=torch.float32)
            p_labels = torch.zeros((0,), dtype=torch.int64)

        predictions.append(
            {
                "image_id": idx,
                "boxes": p_boxes,
                "scores": p_scores,
                "labels": p_labels,
            }
        )

    unified_metrics = evaluate_detections(
        predictions=predictions,
        ground_truths=ground_truths,
        num_classes=NUM_CLASSES,
        class_names=CLASS_NAMES,
        conf_thresh=0.25,
    )

    fps_device = torch.device("cuda" if dev != "cpu" and torch.cuda.is_available() else "cpu")
    fps_info = measure_fps(
        predict_one_fn=lambda im: best_model.predict(
            source=im, imgsz=imgsz, conf=0.25, iou=iou_nms, device=dev, verbose=False
        ),
        sample_inputs=sample_pil_images,
        device=fps_device,
    )

    trainable_params = sum(
        p.numel() for p in best_model.model.parameters() if p.requires_grad
    )
    total_params_best = sum(p.numel() for p in best_model.model.parameters())

    print(
        f"\n[TEST RESULT - {project_name}] "
        f"Unified mAP@0.5={unified_metrics['mAP_50']*100:.2f}% | "
        f"mAP@[0.5:0.95]={unified_metrics['mAP_50_95']*100:.2f}% | "
        f"Small-Obj AP@0.5={unified_metrics['small_obj_mAP_50']*100:.2f}% | "
        f"FPS={fps_info['fps']:.1f} ({fps_info['latency_ms']:.1f} ms/img)"
    )
    print(f"  Ultralytics native test val: {native_metrics}")
    print(f"  Per-class AP@0.5: {unified_metrics['ap50_per_class']}")

    plot_per_class_ap(
        unified_metrics["ap50_per_class"],
        title=f"{project_name} — Per-Class AP@0.5 (Test)",
        save_path=str(fig_dir / f"{project_name}_per_class_ap.png"),
    )

    # Vẽ vài ca dự đoán/lỗi từ test split
    err_samples: List[Dict[str, Any]] = []
    for pred, gt in list(zip(predictions, ground_truths))[:6]:
        keep_mask = pred["scores"] >= 0.25
        with Image.open(gt["image_path"]) as im:
            pil_im = im.convert("RGB")
        err_samples.append(
            {
                "image": pil_im,
                "gt_boxes": gt["boxes"],
                "gt_labels": gt["labels"],
                "pred_boxes": pred["boxes"][keep_mask],
                "pred_scores": pred["scores"][keep_mask],
                "pred_labels": pred["labels"][keep_mask],
                "subtitle": f"GT={len(gt['boxes'])}",
                "error_note": f"Pred={int(keep_mask.sum().item())}",
            }
        )
    if err_samples:
        plot_error_analysis_grid(
            err_samples,
            save_path=str(fig_dir / f"{project_name}_error_analysis.png"),
            title=f"{project_name} — Test Samples (GT vs Pred)",
        )

    summary = {
        "project_name": project_name,
        "description": cfg.get("description", ""),
        "model_name": model_family,
        "weights": weights_name,
        "total_params": int(total_params_best),
        "trainable_params": int(trainable_params),
        "epochs_configured": epochs,
        "patience": patience,
        "total_train_time_sec": float(total_train_time),
        "hyperparams_used": hyperparams_used,
        "ultralytics_native_test_metrics": native_metrics,
        "test_metrics": unified_metrics,
        "fps": fps_info["fps"],
        "latency_ms": fps_info["latency_ms"],
        "checkpoint_path": str(stable_ckpt),
        "ultralytics_run_dir": str(save_dir),
    }
    save_json(summary, str(res_dir / f"{project_name}_summary.json"))
    return summary


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    if args.epochs is not None:
        cfg.setdefault("train", {})["epochs"] = args.epochs
    if args.patience is not None:
        cfg.setdefault("train", {})["patience"] = args.patience
    if args.batch_size is not None:
        cfg.setdefault("data", {})["batch"] = args.batch_size
    if args.imgsz is not None:
        cfg.setdefault("data", {})["imgsz"] = args.imgsz
    if args.data_dir is not None:
        cfg.setdefault("data", {})["data_dir"] = args.data_dir
    if args.seed is not None:
        cfg.setdefault("train", {})["seed"] = args.seed

    run_ultralytics_experiment(cfg, device_arg=args.device)


if __name__ == "__main__":
    main()
