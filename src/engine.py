import math
import os
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from src.cutout import cutout_cifar10_batch
from src.dataset import augment_cifar10_batch
from src.utils import EarlyStopping


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    use_amp: bool = False,
    scaler: Optional[torch.amp.GradScaler] = None,
    grad_clip: Optional[float] = None,
    use_augmentation: bool = False,
    cutout_length: int = 0,
    cutout_holes: int = 1,
) -> Tuple[float, float]:
    """
    Chạy 1 epoch huấn luyện chuẩn:
    - Bật `model.train()` để BatchNorm cập nhật thống kê batch (mean/var) và Dropout hoạt động.
    - Xóa gradient cũ (`optimizer.zero_grad(set_to_none=True)`) trước mỗi bước.
    - Nếu `use_augmentation=True`, chạy `augment_cifar10_batch()` dạng vectorized ngay trên GPU
      (thay thế PIL CPU, tương đương toán học 100% với RandomCrop(32, pad=4) + RandomHorizontalFlip).
    - Nếu `cutout_length > 0`, chạy `cutout_cifar10_batch()` sau bước augmentation & Normalize.
    - Mặc định chạy FP32 (`use_amp=False`). Khi `use_amp=True` trên CUDA, dùng `torch.autocast`
      kết hợp `GradScaler` để tránh underflow gradient của float16 (phục vụ mục 3 của P2).
    - Kiểm tra NaN/Inf ở cuối epoch để dừng an toàn khi thử nghiệm không ổn định (như bỏ BatchNorm ở LR cao).
    """
    model.train()
    total_loss = torch.zeros(1, device=device, dtype=torch.float64)
    correct = torch.zeros(1, device=device, dtype=torch.long)
    total = 0

    amp_enabled = bool(use_amp and scaler is not None and device.type == "cuda")

    for inputs, targets in loader:
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        if use_augmentation:
            inputs = augment_cifar10_batch(inputs)
        if cutout_length > 0 and cutout_holes > 0:
            inputs = cutout_cifar10_batch(
                inputs, length=cutout_length, n_holes=cutout_holes
            )

        optimizer.zero_grad(set_to_none=True)

        if amp_enabled:
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                logits = model(inputs)
                loss = criterion(logits, targets)
            scaler.scale(loss).backward()
            if grad_clip is not None:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(inputs)
            loss = criterion(logits, targets)
            loss.backward()
            if grad_clip is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

        # Cộng dồn ngay trên GPU tensor để tránh ép đồng bộ CPU-GPU ở mỗi batch
        batch_size = inputs.size(0)
        total_loss += loss.detach().to(torch.float64) * batch_size
        preds = logits.detach().argmax(dim=1)
        correct += (preds == targets).sum()
        total += batch_size

    # Chỉ đồng bộ CPU-GPU 1 lần duy nhất ở cuối epoch
    avg_loss = (total_loss / max(1, total)).item()
    if not math.isfinite(avg_loss):
        return float("nan"), 0.0
    accuracy = (correct.item() / max(1, total)) * 100.0
    return avg_loss, accuracy


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool = False,
) -> Tuple[float, float, List[int], List[int]]:
    """
    Đánh giá mô hình trên tập Validation hoặc Test:
    - Bật `model.eval()` để BatchNorm dùng running_mean/running_var cố định và tắt Dropout.
    - Dùng `@torch.no_grad()` để tắt đồ thị tính toán, tiết kiệm VRAM và tăng tốc.
    - Tránh đồng bộ CPU-GPU từng batch; chỉ chuyển kết quả về CPU 1 lần ở cuối.
    """
    model.eval()
    total_loss = torch.zeros(1, device=device, dtype=torch.float64)
    correct = torch.zeros(1, device=device, dtype=torch.long)
    total = 0
    pred_chunks: List[torch.Tensor] = []
    target_chunks: List[torch.Tensor] = []

    amp_enabled = bool(use_amp and device.type == "cuda")

    for inputs, targets in loader:
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        if amp_enabled:
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                logits = model(inputs)
                loss = criterion(logits, targets)
        else:
            logits = model(inputs)
            loss = criterion(logits, targets)

        batch_size = inputs.size(0)
        total_loss += loss.detach().to(torch.float64) * batch_size
        preds = logits.detach().argmax(dim=1)
        correct += (preds == targets).sum()
        total += batch_size

        pred_chunks.append(preds)
        target_chunks.append(targets)

    avg_loss = (total_loss / max(1, total)).item()
    accuracy = (correct.item() / max(1, total)) * 100.0
    all_preds = torch.cat(pred_chunks).cpu().tolist() if pred_chunks else []
    all_targets = torch.cat(target_chunks).cpu().tolist() if target_chunks else []
    return avg_loss, accuracy, all_preds, all_targets


def compute_per_class_accuracy(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    class_names: Sequence[str],
) -> Dict[str, float]:
    """Tính Top-1 Accuracy (%) riêng cho từng lớp (yêu cầu chỉ số đánh giá của P2)."""
    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)
    per_class: Dict[str, float] = {}

    for idx, cls_name in enumerate(class_names):
        mask = y_true_arr == idx
        total = int(np.sum(mask))
        if total == 0:
            per_class[cls_name] = 0.0
        else:
            correct = int(np.sum(y_pred_arr[mask] == idx))
            per_class[cls_name] = (correct / total) * 100.0

    return per_class


@torch.no_grad()
def collect_misclassified_samples(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    max_samples: int = 16,
) -> List[Dict[str, Any]]:
    """Thu thập tối đa `max_samples` mẫu dự đoán sai trên tập Test kèm độ tin cậy để phân tích lỗi."""
    model.eval()
    mistakes: List[Dict[str, Any]] = []

    for inputs, targets in loader:
        inputs_dev = inputs.to(device, non_blocking=True)
        logits = model(inputs_dev)
        probs = F.softmax(logits, dim=1).cpu()
        preds = probs.argmax(dim=1)

        wrong_mask = preds != targets
        wrong_indices = torch.where(wrong_mask)[0]

        for idx in wrong_indices.tolist():
            pred_label = int(preds[idx].item())
            true_label = int(targets[idx].item())
            mistakes.append(
                {
                    "image": inputs[idx].cpu(),
                    "true": true_label,
                    "pred": pred_label,
                    "confidence": float(probs[idx, pred_label].item() * 100.0),
                    "true_prob": float(probs[idx, true_label].item() * 100.0),
                }
            )
            if len(mistakes) >= max_samples:
                return mistakes

    return mistakes


def fit(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epochs: int = 100,
    patience: int = 10,
    checkpoint_path: str = "outputs/checkpoints/best_model.pt",
    log_dir: Optional[str] = None,
    scheduler: Optional[torch.optim.lr_scheduler.LRScheduler] = None,
    use_amp: bool = False,
    config: Optional[Dict[str, Any]] = None,
    grad_clip: Optional[float] = None,
    use_augmentation: Optional[bool] = None,
    cutout_length: Optional[int] = None,
    cutout_holes: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Vòng lặp huấn luyện đầy đủ chuẩn cho P2 & P9:
    - Early Stopping theo Validation Accuracy (lưu trọng số tốt nhất trong RAM, ghi đĩa 1 lần ở cuối).
    - Ghi log TensorBoard (Loss, Accuracy, LR, thời gian/epoch, Peak VRAM).
    - Tự động áp dụng GPU vectorized augmentation & Cutout nếu được bật.
    - Đo thời gian trung bình mỗi epoch và Peak VRAM (MB) phục vụ so sánh hiệu năng.
    """
    if use_augmentation is None:
        use_augmentation = bool(getattr(train_loader, "use_augmentation", False))
    if cutout_length is None:
        cutout_length = int(getattr(train_loader, "cutout_length", 0))
    if cutout_holes is None:
        cutout_holes = int(getattr(train_loader, "cutout_holes", 1))

    early_stopping = EarlyStopping(
        patience=patience,
        mode="max",
        save_path=checkpoint_path,
        config=config,
        defer_save=True,
    )
    writer = SummaryWriter(log_dir=log_dir) if log_dir else None
    scaler = torch.amp.GradScaler("cuda") if (use_amp and device.type == "cuda") else None

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    history: Dict[str, Any] = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "lr": [],
        "epoch_time": [],
        "peak_vram_mb": [],
        "diverged": False,
        "best_epoch": 0,
        "stopped_epoch": 0,
        "best_val_acc": 0.0,
    }

    stopped_epoch = 0

    for epoch in range(1, epochs + 1):
        stopped_epoch = epoch
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start_time = time.perf_counter()

        train_loss, train_acc = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
            use_amp=use_amp,
            scaler=scaler,
            grad_clip=grad_clip,
            use_augmentation=use_augmentation,
            cutout_length=cutout_length,
            cutout_holes=cutout_holes,
        )

        if not math.isfinite(train_loss):
            history["diverged"] = True
            print(
                f"[Cảnh báo] Loss phân kỳ (NaN/Inf) tại epoch {epoch}! "
                f"Dừng huấn luyện an toàn (thường gặp khi bỏ BatchNorm với LR cao)."
            )
            break

        val_loss, val_acc, _, _ = evaluate(
            model, val_loader, criterion, device, use_amp=use_amp
        )

        current_lr = optimizer.param_groups[0]["lr"]

        if scheduler is not None:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(val_loss if scheduler.mode == "min" else val_acc)
            else:
                scheduler.step()

        if device.type == "cuda":
            torch.cuda.synchronize(device)
            vram_mb = torch.cuda.max_memory_allocated(device) / (1024.0**2)
        else:
            vram_mb = 0.0

        elapsed = time.perf_counter() - start_time
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["lr"].append(current_lr)
        history["epoch_time"].append(elapsed)
        history["peak_vram_mb"].append(vram_mb)

        if writer is not None:
            writer.add_scalar("Loss/train", train_loss, epoch)
            writer.add_scalar("Loss/val", val_loss, epoch)
            writer.add_scalar("Accuracy/train", train_acc, epoch)
            writer.add_scalar("Accuracy/val", val_acc, epoch)
            writer.add_scalar("LR", current_lr, epoch)
            writer.add_scalar("Time/epoch_sec", elapsed, epoch)
            if device.type == "cuda":
                writer.add_scalar("System/peak_vram_mb", vram_mb, epoch)

        vram_str = f" | Peak VRAM: {vram_mb:.1f} MB" if device.type == "cuda" else ""
        print(
            f"Epoch [{epoch:03d}/{epochs:03d}] ({elapsed:.2f}s{vram_str}) | "
            f"LR: {current_lr:.6f} | "
            f"Train Loss: {train_loss:.4f}, Acc: {train_acc:.2f}% | "
            f"Val Loss: {val_loss:.4f}, Acc: {val_acc:.2f}%"
        )

        if early_stopping.step(val_acc, epoch, model, optimizer, scheduler=scheduler):
            print(
                f"--> Early Stopping tại epoch {epoch}! "
                f"Best Val Acc = {early_stopping.best_score:.2f}% (epoch {early_stopping.best_epoch})"
            )
            break

    if writer is not None:
        writer.close()

    # Khôi phục trọng số tốt nhất từ RAM và ghi checkpoint ra đĩa ĐÚNG 1 LẦN
    early_stopping.restore_and_save(model, device, optimizer=optimizer, scheduler=scheduler)

    history["best_epoch"] = early_stopping.best_epoch
    history["stopped_epoch"] = stopped_epoch
    history["best_val_acc"] = (
        early_stopping.best_score if early_stopping.saved else 0.0
    )
    history["avg_epoch_time"] = (
        float(np.mean(history["epoch_time"])) if history["epoch_time"] else 0.0
    )
    history["max_peak_vram_mb"] = (
        float(np.max(history["peak_vram_mb"])) if history["peak_vram_mb"] else 0.0
    )
    return history
