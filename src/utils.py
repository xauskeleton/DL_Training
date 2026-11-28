import json
import os
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import yaml


def set_seed(seed: int = 42, deterministic: bool = False) -> None:
    """
    Cố định toàn bộ nguồn ngẫu nhiên (Python, NumPy, PyTorch CPU/GPU)
    để kết quả khởi tạo trọng số và thứ tự huấn luyện có thể tái lập.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic


def get_device() -> torch.device:
    """Tự động chọn GPU (CUDA) nếu có, ngược lại dùng CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_config(config_path: str) -> Dict[str, Any]:
    """Đọc file cấu hình YAML trả về dictionary."""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def save_json(data: Dict[str, Any], save_path: str) -> None:
    """Lưu dictionary kết quả thí nghiệm ra file JSON có định dạng UTF-8."""
    dir_name = os.path.dirname(save_path)
    if dir_name:
        Path(dir_name).mkdir(parents=True, exist_ok=True)
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def count_parameters(model: nn.Module) -> int:
    """Đếm số tham số được huấn luyện (`requires_grad=True`)."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def count_total_parameters(model: nn.Module) -> int:
    """Đếm tổng số tham số của mô hình (bao gồm cả tham số đóng băng khi Linear Probe)."""
    return sum(p.numel() for p in model.parameters())


def save_checkpoint(
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer],
    epoch: int,
    best_metric: float,
    save_path: str,
    scheduler: Optional[torch.optim.lr_scheduler.LRScheduler] = None,
    config: Optional[Dict[str, Any]] = None,
) -> None:
    """Lưu trạng thái mô hình, optimizer, scheduler và config ra file .pt."""
    dir_name = os.path.dirname(save_path)
    if dir_name:
        Path(dir_name).mkdir(parents=True, exist_ok=True)
    state = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "best_metric": best_metric,
        "config": config,
    }
    torch.save(state, save_path)


def load_checkpoint(
    model: nn.Module,
    checkpoint_path: str,
    device: torch.device,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[torch.optim.lr_scheduler.LRScheduler] = None,
) -> Dict[str, Any]:
    """Nạp lại trạng thái mô hình, optimizer và scheduler từ file checkpoint."""
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    if optimizer is not None and checkpoint.get("optimizer_state_dict") is not None:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    if scheduler is not None and checkpoint.get("scheduler_state_dict") is not None:
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    return checkpoint


class EarlyStopping:
    """
    Theo dõi chỉ số trên tập Validation (không bao giờ dùng tập Test).
    Dừng sớm khi chỉ số không cải thiện sau `patience` lần đánh giá liên tiếp.
    Tối ưu I/O (`defer_save=True`): giữ trọng số tốt nhất trong RAM rồi chỉ ghi đĩa
    1 lần duy nhất ở cuối huấn luyện (rất hữu ích cho ViT-B/16 ~330 MB trên đĩa ảo Kaggle).
    """

    def __init__(
        self,
        patience: int = 15,
        mode: str = "max",
        min_delta: float = 0.0,
        save_path: str = "outputs/checkpoints/best_model.pt",
        config: Optional[Dict[str, Any]] = None,
        defer_save: bool = True,
    ):
        assert mode in ("max", "min"), "mode chỉ nhận 'max' (accuracy) hoặc 'min' (loss)"
        self.patience = patience
        self.mode = mode
        self.min_delta = min_delta
        self.save_path = save_path
        self.config = config
        self.defer_save = defer_save

        self.best_score = -float("inf") if mode == "max" else float("inf")
        self.best_epoch = 0
        self.counter = 0
        self.early_stop = False
        self.saved = False
        self.best_model_state: Optional[Dict[str, torch.Tensor]] = None

    def step(
        self,
        current_score: float,
        epoch: int,
        model: nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler: Optional[torch.optim.lr_scheduler.LRScheduler] = None,
    ) -> bool:
        improved = (
            current_score > self.best_score + self.min_delta
            if self.mode == "max"
            else current_score < self.best_score - self.min_delta
        )

        if improved:
            self.best_score = current_score
            self.best_epoch = epoch
            self.counter = 0
            self.saved = True
            if self.defer_save:
                self.best_model_state = {
                    k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                }
            else:
                save_checkpoint(
                    model=model,
                    optimizer=optimizer,
                    epoch=epoch,
                    best_metric=current_score,
                    save_path=self.save_path,
                    scheduler=scheduler,
                    config=self.config,
                )
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True

        return self.early_stop

    def restore_and_save(
        self,
        model: nn.Module,
        device: torch.device,
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler: Optional[torch.optim.lr_scheduler.LRScheduler] = None,
    ) -> None:
        """Khôi phục trọng số tốt nhất vào `model` và ghi checkpoint ra đĩa đúng 1 lần."""
        if not self.saved:
            return
        if self.defer_save and self.best_model_state is not None:
            model.load_state_dict(self.best_model_state)
            save_checkpoint(
                model=model,
                optimizer=None,
                epoch=self.best_epoch,
                best_metric=self.best_score,
                save_path=self.save_path,
                scheduler=None,
                config=self.config,
            )
        elif os.path.exists(self.save_path):
            load_checkpoint(model, self.save_path, device, optimizer=optimizer, scheduler=scheduler)


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    config: Dict[str, Any],
    epochs: int,
) -> Optional[torch.optim.lr_scheduler.LRScheduler]:
    """
    Khởi tạo bộ điều chỉnh tốc độ học (LR Scheduler):
    - 'none' / 'fixed': Giữ LR cố định.
    - 'step'          : StepLR.
    - 'multistep'     : MultiStepLR.
    - 'cosine'        : CosineAnnealingLR.
    - 'warmup_cosine' : Linear warmup trong `warmup_epochs` đầu rồi giảm theo Cosine.
    - 'plateau'       : ReduceLROnPlateau.
    """
    sched_cfg = config.get("train", {}).get("scheduler", {})
    name = sched_cfg.get("name", "none")
    if name is None:
        name = "none"
    name = str(name).lower()

    if name in ("none", "fixed"):
        return None

    if name == "step":
        step_size = int(sched_cfg.get("step_size", 10))
        gamma = float(sched_cfg.get("gamma", 0.1))
        return torch.optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=gamma)

    if name == "multistep":
        milestones = sched_cfg.get("milestones", [int(epochs * 0.67)])
        gamma = float(sched_cfg.get("gamma", 0.1))
        return torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=milestones, gamma=gamma)

    if name == "cosine":
        min_lr = float(sched_cfg.get("min_lr", 1e-6))
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, epochs), eta_min=min_lr
        )

    if name in ("warmup_cosine", "cosine_warmup"):
        warmup_epochs = int(sched_cfg.get("warmup_epochs", 5))
        min_lr = float(sched_cfg.get("min_lr", 1e-6))
        if epochs <= 1 or warmup_epochs <= 0:
            return torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=max(1, epochs), eta_min=min_lr
            )
        warmup_epochs = min(warmup_epochs, epochs - 1)
        warmup_sched = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=0.01, end_factor=1.0, total_iters=warmup_epochs
        )
        cosine_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, epochs - warmup_epochs), eta_min=min_lr
        )
        return torch.optim.lr_scheduler.SequentialLR(
            optimizer,
            schedulers=[warmup_sched, cosine_sched],
            milestones=[warmup_epochs],
        )

    if name == "plateau":
        mode = str(sched_cfg.get("mode", "max"))
        factor = float(sched_cfg.get("factor", 0.1))
        patience = int(sched_cfg.get("patience", 3))
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode=mode, factor=factor, patience=patience
        )

    raise ValueError(
        f"Scheduler '{name}' không được hỗ trợ. Các tùy chọn: none, step, multistep, cosine, warmup_cosine, plateau"
    )


def _split_weight_decay_params(
    model: nn.Module,
    weight_decay: float,
) -> List[Dict[str, Any]]:
    """
    Tách tham số chuẩn cho Vision Transformer với AdamW:
    - KHÔNG áp dụng weight decay cho bias, tham số 1D (LayerNorm/BatchNorm), `pos_embed`, `cls_token`.
    - Áp dụng `weight_decay` cho ma trận trọng số 2D+ (Linear, Conv2d).
    """
    decay_params: List[nn.Parameter] = []
    no_decay_params: List[nn.Parameter] = []
    no_decay_keywords = ("bias", "pos_embed", "cls_token", "dist_token", "reg_token")

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim <= 1 or any(kw in name for kw in no_decay_keywords):
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    groups: List[Dict[str, Any]] = []
    if decay_params:
        groups.append({"params": decay_params, "weight_decay": weight_decay})
    if no_decay_params:
        groups.append({"params": no_decay_params, "weight_decay": 0.0})
    return groups


def build_optimizer(
    model: nn.Module,
    config: Dict[str, Any],
) -> torch.optim.Optimizer:
    """
    Khởi tạo bộ tối ưu hóa (Optimizer) từ cấu hình:
    - 'sgd'    : SGD (+ momentum, weight_decay, nesterov) — chuẩn cho ResNet-18 scratch.
    - 'adamw'  : AdamW (tách nhóm no-weight-decay cho norm/bias/pos_embed/cls_token) — chuẩn cho ViT.
    - 'adam'   : Adam.
    - 'rmsprop': RMSprop.
    """
    train_cfg = config.get("train", {})
    opt_cfg = train_cfg.get("optimizer", {})

    if isinstance(opt_cfg, str):
        name = opt_cfg.lower()
        opt_cfg = {}
    else:
        name = str(opt_cfg.get("name", "adamw")).lower()

    lr = float(opt_cfg.get("lr", train_cfg.get("lr", 1e-3)))
    weight_decay = float(opt_cfg.get("weight_decay", train_cfg.get("weight_decay", 0.05)))
    params = [p for p in model.parameters() if p.requires_grad]

    if name == "sgd":
        momentum = float(opt_cfg.get("momentum", train_cfg.get("momentum", 0.9)))
        nesterov = bool(opt_cfg.get("nesterov", False))
        return torch.optim.SGD(
            params,
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
            nesterov=nesterov,
        )

    if name == "adamw":
        betas = tuple(opt_cfg.get("betas", (0.9, 0.999)))
        eps = float(opt_cfg.get("eps", 1e-8))
        param_groups = (
            _split_weight_decay_params(model, weight_decay)
            if weight_decay > 0.0
            else params
        )
        return torch.optim.AdamW(
            param_groups,
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
        )

    if name == "adam":
        betas = tuple(opt_cfg.get("betas", (0.9, 0.999)))
        eps = float(opt_cfg.get("eps", 1e-8))
        return torch.optim.Adam(
            params,
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
        )

    if name == "rmsprop":
        alpha = float(opt_cfg.get("alpha", 0.99))
        momentum = float(opt_cfg.get("momentum", 0.0))
        return torch.optim.RMSprop(
            params,
            lr=lr,
            alpha=alpha,
            momentum=momentum,
            weight_decay=weight_decay,
        )

    raise ValueError(
        f"Optimizer '{name}' không được hỗ trợ. Các tùy chọn: sgd, adam, adamw, rmsprop"
    )


def get_mean_std(values: List[float]) -> Tuple[float, float]:
    """Trả về cặp (mean, std) cho danh sách giá trị qua nhiều seed."""
    arr = np.asarray(values, dtype=np.float64)
    return float(arr.mean()), float(arr.std(ddof=0))


def summarize_seeds(values: List[float], decimals: int = 2) -> str:
    """Định dạng chuỗi mean ± std (hoặc giá trị đơn nếu chỉ chạy 1 seed)."""
    if len(values) == 1:
        return f"{values[0]:.{decimals}f}"
    mean_val, std_val = get_mean_std(values)
    return f"{mean_val:.{decimals}f} ± {std_val:.{decimals}f}"
