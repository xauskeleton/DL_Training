import os
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from src.dataset import CLASS_NAMES, NUM_CLASSES
from src.metrics import evaluate_detections
from src.models import YOLOv1Loss, decode_yolov1_predictions
from src.utils import EarlyStopping


def _move_frcnn_targets(
    targets: List[Dict[str, Any]], device: torch.device
) -> List[Dict[str, torch.Tensor]]:
    """Chuyển các tensor trong target Faster R-CNN sang device."""
    moved: List[Dict[str, torch.Tensor]] = []
    for t in targets:
        item: Dict[str, torch.Tensor] = {}
        for k, v in t.items():
            if isinstance(v, torch.Tensor):
                item[k] = v.to(device)
        moved.append(item)
    return moved


def train_one_epoch_faster_rcnn(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    grad_clip: float = 10.0,
) -> Dict[str, float]:
    """Train 1 epoch cho Faster R-CNN trên FP32."""
    model.train()
    total_loss = 0.0
    comp_sums: Dict[str, float] = {}
    steps = 0

    for images, targets in tqdm(loader, desc="Train FRCNN", leave=False):
        images_dev = [img.to(device) for img in images]
        targets_dev = _move_frcnn_targets(targets, device)

        optimizer.zero_grad()
        loss_dict = model(images_dev, targets_dev)
        losses = sum(loss_dict.values())

        if not torch.isfinite(losses):
            print(f"[Cảnh báo] Phát hiện loss không hữu hạn ({losses.item()}), bỏ qua batch.")
            continue

        losses.backward()
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], max_norm=grad_clip
            )
        optimizer.step()

        total_loss += float(losses.item())
        for k, v in loss_dict.items():
            comp_sums[k] = comp_sums.get(k, 0.0) + float(v.item())
        steps += 1

    denom = max(steps, 1)
    out = {"train_loss": total_loss / denom}
    for k, v in comp_sums.items():
        out[k] = v / denom
    return out


@torch.no_grad()
def evaluate_faster_rcnn(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    conf_thresh: float = 0.25,
    collect_samples: bool = False,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Đánh giá Faster R-CNN trên tập Val hoặc Test (chuyển nhãn 1..4 về 0..3
    để dùng chung `evaluate_detections` với YOLO).
    """
    model.eval()
    predictions: List[Dict[str, Any]] = []
    ground_truths: List[Dict[str, Any]] = []

    for images, targets in tqdm(loader, desc="Eval FRCNN", leave=False):
        images_dev = [img.to(device) for img in images]
        outputs = model(images_dev)

        for out, tgt in zip(outputs, targets):
            img_id = int(tgt["image_id"].item())
            orig_sz = tuple(int(x) for x in tgt["orig_size"].tolist())

            pred_labels_0 = (out["labels"].detach().cpu() - 1).clamp(min=0)
            gt_labels_0 = (tgt["labels"].detach().cpu() - 1).clamp(min=0)

            predictions.append(
                {
                    "image_id": img_id,
                    "boxes": out["boxes"].detach().cpu(),
                    "scores": out["scores"].detach().cpu(),
                    "labels": pred_labels_0,
                }
            )
            gt_entry: Dict[str, Any] = {
                "image_id": img_id,
                "boxes": tgt["boxes"].detach().cpu(),
                "labels": gt_labels_0,
                "orig_size": orig_sz,
            }
            if collect_samples:
                gt_entry["image_path"] = tgt.get("image_path")
            ground_truths.append(gt_entry)

    metrics = evaluate_detections(
        predictions=predictions,
        ground_truths=ground_truths,
        num_classes=NUM_CLASSES,
        class_names=CLASS_NAMES,
        conf_thresh=conf_thresh,
    )
    return metrics, predictions, ground_truths


def train_one_epoch_yolov1(
    model: nn.Module,
    loader: DataLoader,
    criterion: YOLOv1Loss,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    grad_clip: float = 10.0,
) -> Dict[str, float]:
    """Train 1 epoch cho Mini YOLOv1 trên FP32."""
    model.train()
    total_loss = 0.0
    comp_sums: Dict[str, float] = {}
    steps = 0

    for images, grid_targets, _ in tqdm(loader, desc="Train YOLOv1", leave=False):
        images = images.to(device, non_blocking=True)
        grid_targets = grid_targets.to(device, non_blocking=True)

        optimizer.zero_grad()
        preds = model(images)
        loss, stats = criterion(preds, grid_targets)

        if not torch.isfinite(loss):
            print(f"[Cảnh báo] Phát hiện loss không hữu hạn ({loss.item()}), bỏ qua batch.")
            continue

        loss.backward()
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], max_norm=grad_clip
            )
        optimizer.step()

        total_loss += float(loss.item())
        for k, v in stats.items():
            comp_sums[k] = comp_sums.get(k, 0.0) + float(v)
        steps += 1

    denom = max(steps, 1)
    out = {"train_loss": total_loss / denom}
    for k, v in comp_sums.items():
        if k != "loss_total":
            out[k] = v / denom
    return out


@torch.no_grad()
def evaluate_yolov1(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    grid_size: int = 7,
    num_boxes: int = 2,
    decode_conf_thresh: float = 0.05,
    eval_conf_thresh: float = 0.25,
    nms_thresh: float = 0.5,
    collect_samples: bool = False,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Đánh giá Mini YOLOv1 bằng bộ evaluator chuẩn của P3 trên hệ pixel ảnh gốc."""
    model.eval()
    predictions: List[Dict[str, Any]] = []
    ground_truths: List[Dict[str, Any]] = []

    for images, _, metas in tqdm(loader, desc="Eval YOLOv1", leave=False):
        images = images.to(device, non_blocking=True)
        preds = model(images)
        orig_sizes = [m["orig_size"] for m in metas]
        decoded = decode_yolov1_predictions(
            preds=preds,
            orig_sizes=orig_sizes,
            grid_size=grid_size,
            num_boxes=num_boxes,
            num_classes=NUM_CLASSES,
            conf_thresh=decode_conf_thresh,
            nms_thresh=nms_thresh,
        )

        for dec, meta in zip(decoded, metas):
            img_id = meta["image_id"]
            predictions.append(
                {
                    "image_id": img_id,
                    "boxes": dec["boxes"],
                    "scores": dec["scores"],
                    "labels": dec["labels"],
                }
            )
            gt_entry: Dict[str, Any] = {
                "image_id": img_id,
                "boxes": meta["gt_boxes_xyxy"],
                "labels": meta["gt_labels"],
                "orig_size": meta["orig_size"],
            }
            if collect_samples:
                gt_entry["image_path"] = meta.get("image_path")
            ground_truths.append(gt_entry)

    metrics = evaluate_detections(
        predictions=predictions,
        ground_truths=ground_truths,
        num_classes=NUM_CLASSES,
        class_names=CLASS_NAMES,
        conf_thresh=eval_conf_thresh,
    )
    return metrics, predictions, ground_truths


def fit_detection(
    model: nn.Module,
    model_family: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[torch.optim.lr_scheduler.LRScheduler],
    device: torch.device,
    epochs: int,
    patience: int,
    checkpoint_path: str,
    log_dir: str,
    config: Dict[str, Any],
    criterion: Optional[YOLOv1Loss] = None,
) -> Dict[str, Any]:
    """
    Vòng lặp huấn luyện chuẩn (FP32) cho cả Faster R-CNN và Mini YOLOv1:
    - Early stopping theo Validation `mAP@0.5` (không bao giờ dùng tập Test).
    - Log TensorBoard đầy đủ: train loss, val mAP@0.5, val mAP@[0.5:0.95], LR.
    - Trả về history và thông tin epoch dừng / epoch tốt nhất.
    """
    family = str(model_family).lower()
    is_frcnn = "faster" in family or "frcnn" in family

    model_cfg = config.get("model", {})
    grid_size = int(model_cfg.get("grid_size", 7))
    num_boxes = int(model_cfg.get("num_boxes", 2))
    nms_thresh = float(model_cfg.get("box_nms_thresh", 0.5))
    grad_clip = float(config.get("train", {}).get("grad_clip", 10.0))

    writer = SummaryWriter(log_dir=log_dir)
    early_stopping = EarlyStopping(
        patience=patience,
        mode="max",
        save_path=checkpoint_path,
        verbose=True,
        defer_save=False,
    )

    history: Dict[str, List[float]] = {
        "train_loss": [],
        "val_map50": [],
        "val_map50_95": [],
        "lr": [],
    }
    epoch_times: List[float] = []
    stopped_epoch = epochs

    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter()
        current_lr = optimizer.param_groups[0]["lr"]

        if is_frcnn:
            train_stats = train_one_epoch_faster_rcnn(
                model=model,
                loader=train_loader,
                optimizer=optimizer,
                device=device,
                grad_clip=grad_clip,
            )
            val_metrics, _, _ = evaluate_faster_rcnn(
                model=model,
                loader=val_loader,
                device=device,
            )
        else:
            assert criterion is not None
            train_stats = train_one_epoch_yolov1(
                model=model,
                loader=train_loader,
                criterion=criterion,
                optimizer=optimizer,
                device=device,
                grad_clip=grad_clip,
            )
            val_metrics, _, _ = evaluate_yolov1(
                model=model,
                loader=val_loader,
                device=device,
                grid_size=grid_size,
                num_boxes=num_boxes,
                nms_thresh=nms_thresh,
            )

        if scheduler is not None:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(val_metrics["mAP_50"])
            else:
                scheduler.step()

        dt = time.perf_counter() - t0
        epoch_times.append(dt)

        t_loss = float(train_stats["train_loss"])
        v_map50 = float(val_metrics["mAP_50"])
        v_map5095 = float(val_metrics["mAP_50_95"])

        history["train_loss"].append(t_loss)
        history["val_map50"].append(v_map50)
        history["val_map50_95"].append(v_map5095)
        history["lr"].append(float(current_lr))

        writer.add_scalar("Loss/train", t_loss, epoch)
        writer.add_scalar("Val/mAP_50", v_map50, epoch)
        writer.add_scalar("Val/mAP_50_95", v_map5095, epoch)
        writer.add_scalar("Val/Precision", float(val_metrics["precision"]), epoch)
        writer.add_scalar("Val/Recall", float(val_metrics["recall"]), epoch)
        writer.add_scalar("LR", current_lr, epoch)

        print(
            f"[Epoch {epoch:02d}/{epochs:02d}] ({dt:.1f}s) lr={current_lr:.6f} | "
            f"train_loss={t_loss:.4f} | val_mAP@0.5={v_map50 * 100:.2f}% | "
            f"val_mAP@[0.5:0.95]={v_map5095 * 100:.2f}%"
        )

        should_stop = early_stopping.step(
            current_score=v_map50,
            epoch=epoch,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            config=config,
        )
        if should_stop:
            stopped_epoch = epoch
            print(
                f"  -> Early stopping kích hoạt tại epoch {epoch}. "
                f"Best val mAP@0.5 = {early_stopping.best_score * 100:.2f}% @ epoch {early_stopping.best_epoch}"
            )
            break

    writer.close()
    return {
        "history": history,
        "best_epoch": int(early_stopping.best_epoch),
        "stopped_epoch": int(stopped_epoch),
        "best_val_map50": float(early_stopping.best_score),
        "avg_epoch_time_sec": float(np.mean(epoch_times)) if epoch_times else 0.0,
        "total_train_time_sec": float(np.sum(epoch_times)) if epoch_times else 0.0,
    }


@torch.no_grad()
def measure_fps(
    predict_one_fn: Callable[[Any], Any],
    sample_inputs: List[Any],
    device: torch.device,
    warmup: int = 10,
    runs: int = 50,
) -> Dict[str, float]:
    """
    Đo tốc độ suy luận chuẩn ở batch size = 1 (đồng bộ CUDA trước và sau khi bấm giờ).
    """
    if not sample_inputs:
        return {"latency_ms": 0.0, "fps": 0.0}

    n = len(sample_inputs)
    for i in range(warmup):
        predict_one_fn(sample_inputs[i % n])

    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)

    t0 = time.perf_counter()
    for i in range(runs):
        predict_one_fn(sample_inputs[i % n])
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - t0

    latency_ms = (elapsed / float(max(runs, 1))) * 1000.0
    fps = float(runs) / max(elapsed, 1e-9)
    return {"latency_ms": float(latency_ms), "fps": float(fps)}
