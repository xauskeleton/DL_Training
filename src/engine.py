import math
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm.auto import tqdm

from src.utils import EarlyStopping


def _tqdm_mininterval() -> float:
    """Giảm tần suất ghi dòng khi chạy nền (Kaggle Save & Run All), giữ mượt khi chạy tương tác."""
    return 1.0 if sys.stderr.isatty() else 5.0


def _set_train_mode(model: nn.Module) -> None:
    """
    Bật chế độ train an toàn:
    - Với mô hình train bình thường / full fine-tune: gọi `model.train()`.
    - Với chế độ Linear Probe (`model.freeze_backbone == True`): giữ backbone ở `eval()`
      (tránh thay đổi running stats của BatchNorm hoặc bật Dropout trên đặc trưng đóng băng)
      và chỉ bật `train()` cho lớp phân loại đầu ra (head/fc).
    """
    if getattr(model, "freeze_backbone", False):
        model.eval()
        head = model.get_classifier() if hasattr(model, "get_classifier") else getattr(model, "head", None)
        if isinstance(head, nn.Module):
            head.train()
    else:
        model.train()


def _count_topk_correct(
    logits: torch.Tensor,
    targets: torch.Tensor,
    k: int = 5,
) -> torch.Tensor:
    """Đếm số mẫu trong batch có nhãn đúng nằm trong Top-k dự đoán cao nhất (chạy trên GPU)."""
    k_eff = min(k, logits.size(1))
    _, topk_pred = logits.topk(k_eff, dim=1, largest=True, sorted=True)
    return topk_pred.eq(targets.view(-1, 1)).any(dim=1).sum()


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    batch_transform: Optional[Callable[..., torch.Tensor]] = None,
    use_amp: bool = False,
    scaler: Optional[torch.amp.GradScaler] = None,
    grad_clip: Optional[float] = None,
    desc: Optional[str] = None,
    show_progress: bool = True,
    leave: bool = False,
) -> Tuple[float, float, float]:
    """
    Chạy 1 epoch huấn luyện chuẩn (FP32 mặc định theo lộ trình):
    - Bật đúng chế độ train (`_set_train_mode`).
    - Áp dụng `batch_transform(inputs, training=True)` trực tiếp trên GPU.
    - Xóa gradient cũ (`optimizer.zero_grad(set_to_none=True)`) trước mỗi bước.
    - Tránh ép đồng bộ CPU-GPU ở từng batch; chỉ chuyển số liệu cuối epoch.
    - Trả về `(avg_loss, top1_acc, top5_acc)`.
    """
    _set_train_mode(model)
    total_loss = torch.zeros(1, device=device, dtype=torch.float64)
    correct_top1 = torch.zeros(1, device=device, dtype=torch.long)
    correct_top5 = torch.zeros(1, device=device, dtype=torch.long)
    total = 0

    amp_enabled = bool(use_amp and scaler is not None and device.type == "cuda")

    for inputs, targets in tqdm(
        loader,
        desc=desc or "Train",
        leave=leave,
        disable=not show_progress,
        dynamic_ncols=True,
        mininterval=_tqdm_mininterval(),
    ):
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        if batch_transform is not None:
            inputs = batch_transform(inputs, training=True)

        optimizer.zero_grad(set_to_none=True)

        if amp_enabled:
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                logits = model(inputs)
                loss = criterion(logits, targets)
            scaler.scale(loss).backward()
            if grad_clip is not None:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], grad_clip
                )
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(inputs)
            loss = criterion(logits, targets)
            loss.backward()
            if grad_clip is not None:
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], grad_clip
                )
            optimizer.step()

        batch_size = inputs.size(0)
        logits_det = logits.detach()
        total_loss += loss.detach().to(torch.float64) * batch_size
        correct_top1 += (logits_det.argmax(dim=1) == targets).sum()
        correct_top5 += _count_topk_correct(logits_det, targets, k=5)
        total += batch_size

    avg_loss = (total_loss / max(1, total)).item()
    if not math.isfinite(avg_loss):
        return float("nan"), 0.0, 0.0

    top1_acc = (correct_top1.item() / max(1, total)) * 100.0
    top5_acc = (correct_top5.item() / max(1, total)) * 100.0
    return avg_loss, top1_acc, top5_acc


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    batch_transform: Optional[Callable[..., torch.Tensor]] = None,
    use_amp: bool = False,
    desc: Optional[str] = None,
    show_progress: bool = True,
    leave: bool = False,
) -> Tuple[float, float, float, List[int], List[int]]:
    """
    Đánh giá mô hình trên tập Validation hoặc Test:
    - Bật `model.eval()` và `@torch.no_grad()`.
    - Áp dụng `batch_transform(inputs, training=False)` (không augment).
    - Trả về `(avg_loss, top1_acc, top5_acc, all_preds, all_targets)`.
    """
    model.eval()
    total_loss = torch.zeros(1, device=device, dtype=torch.float64)
    correct_top1 = torch.zeros(1, device=device, dtype=torch.long)
    correct_top5 = torch.zeros(1, device=device, dtype=torch.long)
    total = 0
    pred_chunks: List[torch.Tensor] = []
    target_chunks: List[torch.Tensor] = []

    amp_enabled = bool(use_amp and device.type == "cuda")

    for inputs, targets in tqdm(
        loader,
        desc=desc or "Eval",
        leave=leave,
        disable=not show_progress,
        dynamic_ncols=True,
        mininterval=_tqdm_mininterval(),
    ):
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        if batch_transform is not None:
            inputs = batch_transform(inputs, training=False)

        if amp_enabled:
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                logits = model(inputs)
                loss = criterion(logits, targets)
        else:
            logits = model(inputs)
            loss = criterion(logits, targets)

        batch_size = inputs.size(0)
        logits_det = logits.detach()
        preds = logits_det.argmax(dim=1)
        total_loss += loss.detach().to(torch.float64) * batch_size
        correct_top1 += (preds == targets).sum()
        correct_top5 += _count_topk_correct(logits_det, targets, k=5)
        total += batch_size

        pred_chunks.append(preds)
        target_chunks.append(targets)

    avg_loss = (total_loss / max(1, total)).item()
    top1_acc = (correct_top1.item() / max(1, total)) * 100.0
    top5_acc = (correct_top5.item() / max(1, total)) * 100.0
    all_preds = torch.cat(pred_chunks).cpu().tolist() if pred_chunks else []
    all_targets = torch.cat(target_chunks).cpu().tolist() if target_chunks else []
    return avg_loss, top1_acc, top5_acc, all_preds, all_targets


def compute_per_class_accuracy(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    class_names: Sequence[str],
) -> Dict[str, float]:
    """Tính Top-1 Accuracy (%) riêng cho từng lớp."""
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
    batch_transform: Optional[Callable[..., torch.Tensor]] = None,
    max_samples: int = 16,
) -> List[Dict[str, Any]]:
    """Thu thập tối đa `max_samples` mẫu dự đoán sai trên tập Test kèm độ tin cậy để phân tích lỗi."""
    model.eval()
    mistakes: List[Dict[str, Any]] = []

    for inputs, targets in loader:
        inputs_dev = inputs.to(device, non_blocking=True)
        if batch_transform is not None:
            inputs_proc = batch_transform(inputs_dev, training=False)
        else:
            inputs_proc = inputs_dev

        logits = model(inputs_proc)
        probs = F.softmax(logits, dim=1).cpu()
        preds = probs.argmax(dim=1)

        wrong_indices = torch.where(preds != targets)[0]
        for idx in wrong_indices.tolist():
            pred_label = int(preds[idx].item())
            true_label = int(targets[idx].item())
            mistakes.append(
                {
                    "image": inputs_proc[idx].detach().cpu(),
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
    epochs: int = 150,
    patience: int = 15,
    checkpoint_path: str = "outputs/checkpoints/best_model.pt",
    log_dir: Optional[str] = None,
    scheduler: Optional[torch.optim.lr_scheduler.LRScheduler] = None,
    batch_transform: Optional[Callable[..., torch.Tensor]] = None,
    use_amp: bool = False,
    config: Optional[Dict[str, Any]] = None,
    grad_clip: Optional[float] = 1.0,
    show_top5: bool = False,
    show_progress: bool = True,
) -> Dict[str, Any]:
    """
    Vòng lặp huấn luyện đầy đủ chuẩn cho p3-visionTrans:
    - Early Stopping theo Validation Top-1 Accuracy (lưu RAM, ghi đĩa 1 lần ở cuối).
    - Ghi log TensorBoard (Loss, Top-1, Top-5, LR, thời gian/epoch, Peak VRAM).
    - Hỗ trợ gradient clipping mặc định cho sự ổn định của Vision Transformer.
    """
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
        "train_top5_acc": [],
        "val_loss": [],
        "val_acc": [],
        "val_top5_acc": [],
        "lr": [],
        "epoch_time": [],
        "peak_vram_mb": [],
        "diverged": False,
        "best_epoch": 0,
        "stopped_epoch": 0,
        "best_val_acc": 0.0,
        "best_val_top5_acc": 0.0,
    }

    stopped_epoch = 0
    best_val_top5 = 0.0
    log_fn = tqdm.write if show_progress else print
    epoch_pbar = tqdm(
        range(1, epochs + 1),
        desc="Epochs",
        leave=True,
        disable=not show_progress,
        dynamic_ncols=True,
        mininterval=_tqdm_mininterval(),
    )

    for epoch in epoch_pbar:
        stopped_epoch = epoch
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start_time = time.perf_counter()

        train_loss, train_acc, train_top5 = train_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            batch_transform=batch_transform,
            use_amp=use_amp,
            scaler=scaler,
            grad_clip=grad_clip,
            desc=f"Epoch {epoch:03d}/{epochs:03d} [Train]",
            show_progress=show_progress,
            leave=False,
        )

        if not math.isfinite(train_loss):
            history["diverged"] = True
            log_fn(f"[Cảnh báo] Loss phân kỳ (NaN/Inf) tại epoch {epoch}! Dừng huấn luyện an toàn.")
            break

        val_loss, val_acc, val_top5, _, _ = evaluate(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
            batch_transform=batch_transform,
            use_amp=use_amp,
            desc=f"Epoch {epoch:03d}/{epochs:03d} [Val]",
            show_progress=show_progress,
            leave=False,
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
        history["train_top5_acc"].append(train_top5)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["val_top5_acc"].append(val_top5)
        history["lr"].append(current_lr)
        history["epoch_time"].append(elapsed)
        history["peak_vram_mb"].append(vram_mb)

        if writer is not None:
            writer.add_scalar("Loss/train", train_loss, epoch)
            writer.add_scalar("Loss/val", val_loss, epoch)
            writer.add_scalar("Accuracy/train_top1", train_acc, epoch)
            writer.add_scalar("Accuracy/val_top1", val_acc, epoch)
            writer.add_scalar("Accuracy/train_top5", train_top5, epoch)
            writer.add_scalar("Accuracy/val_top5", val_top5, epoch)
            writer.add_scalar("LR", current_lr, epoch)
            writer.add_scalar("Time/epoch_sec", elapsed, epoch)
            if device.type == "cuda":
                writer.add_scalar("System/peak_vram_mb", vram_mb, epoch)

        vram_str = f" | VRAM: {vram_mb:.0f} MB" if device.type == "cuda" else ""
        top5_str = f", Top-5: {val_top5:.2f}%" if show_top5 else ""
        log_fn(
            f"Epoch [{epoch:03d}/{epochs:03d}] ({elapsed:.2f}s{vram_str}) | "
            f"LR: {current_lr:.6f} | "
            f"Train Loss: {train_loss:.4f}, Acc: {train_acc:.2f}% | "
            f"Val Loss: {val_loss:.4f}, Top-1: {val_acc:.2f}%{top5_str}"
        )

        prev_best = early_stopping.best_score
        should_stop = early_stopping.step(val_acc, epoch, model, optimizer, scheduler=scheduler)
        if early_stopping.best_score > prev_best:
            best_val_top5 = val_top5

        epoch_pbar.set_postfix(
            loss=f"{train_loss:.4f}",
            val_top1=f"{val_acc:.2f}%",
            best=f"{early_stopping.best_score:.2f}%",
        )

        if should_stop:
            log_fn(
                f"--> Early Stopping tại epoch {epoch}! "
                f"Best Val Top-1 = {early_stopping.best_score:.2f}% (epoch {early_stopping.best_epoch})"
            )
            break

    epoch_pbar.close()

    if writer is not None:
        writer.close()

    early_stopping.restore_and_save(model, device, optimizer=optimizer, scheduler=scheduler)

    history["best_epoch"] = early_stopping.best_epoch
    history["stopped_epoch"] = stopped_epoch
    history["best_val_acc"] = early_stopping.best_score if early_stopping.saved else 0.0
    history["best_val_top5_acc"] = best_val_top5
    history["avg_epoch_time"] = (
        float(np.mean(history["epoch_time"])) if history["epoch_time"] else 0.0
    )
    history["max_peak_vram_mb"] = (
        float(np.max(history["peak_vram_mb"])) if history["peak_vram_mb"] else 0.0
    )
    return history
