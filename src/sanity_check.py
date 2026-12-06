import copy
import math
import sys
from typing import Callable, Optional, Sequence, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from src.dataset import CIFAR10_CLASSES, CIFAR10_MEAN, CIFAR10_STD
from src.engine import _set_train_mode
from src.visualize import plot_sample_grid


def check_dataloader_samples(
    loader: DataLoader,
    class_names: Sequence[str] = CIFAR10_CLASSES,
    save_path: Optional[str] = None,
    mean: Tuple[float, float, float] = CIFAR10_MEAN,
    std: Tuple[float, float, float] = CIFAR10_STD,
    batch_transform: Optional[Callable[..., torch.Tensor]] = None,
    device: Optional[torch.device] = None,
    title: str = "Samples After DataLoader",
) -> None:
    """
    Sanity Check 0 (Karpathy Recipe):
    Kiểm tra trực tiếp 1 batch sau DataLoader + BatchTransform:
    - Hình dạng tensor (B, C, H, W), kiểu dữ liệu, khoảng giá trị pixel sau Normalize.
    - Phạm vi nhãn hợp lệ [0, num_classes - 1].
    - Lưu lưới ảnh mẫu kèm tên lớp thực để kiểm tra bằng mắt.
    """
    images, labels = next(iter(loader))
    if batch_transform is not None:
        target_dev = device if device is not None else torch.device("cpu")
        images = batch_transform(images.to(target_dev), training=True).cpu()

    num_classes = len(class_names)
    min_label, max_label = int(labels.min().item()), int(labels.max().item())

    assert images.ndim == 4, f"Kỳ vọng tensor 4 chiều (B, C, H, W), nhận được {images.shape}"
    assert 0 <= min_label and max_label < num_classes, (
        f"Nhãn nằm ngoài khoảng [0, {num_classes - 1}]: [{min_label}, {max_label}]"
    )

    print(
        f"[Sanity Check 0] DataLoader Batch: shape={tuple(images.shape)}, dtype={images.dtype}, "
        f"range=[{images.min().item():.2f}, {images.max().item():.2f}], "
        f"mean={images.mean().item():.2f}, std={images.std().item():.2f}, "
        f"labels=[{min_label}..{max_label}]"
    )

    if save_path:
        plot_sample_grid(
            images=images,
            labels=labels,
            class_names=class_names,
            save_path=save_path,
            mean=mean,
            std=std,
            max_samples=16,
            title=title,
        )
        print(f"[Sanity Check 0] Đã lưu ảnh mẫu DataLoader tại: {save_path}")


def check_initial_loss(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    num_classes: int,
    device: torch.device,
    batch_transform: Optional[Callable[..., torch.Tensor]] = None,
) -> float:
    """
    Sanity Check 1 (Karpathy Recipe):
    Khi mới khởi tạo, xác suất dự đoán mỗi lớp xấp xỉ 1 / num_classes,
    nên Cross-Entropy Loss ban đầu phải xấp xỉ -ln(1/C) = ln(C):
    - CIFAR-10 (10 lớp): ln(10) ≈ 2.3026.
    - CIFAR-100 (100 lớp): ln(100) ≈ 4.6052.
    """
    was_training = model.training
    model.eval()
    images, labels = next(iter(loader))
    images, labels = images.to(device), labels.to(device)
    if batch_transform is not None:
        images = batch_transform(images, training=False)

    with torch.no_grad():
        logits = model(images)
        init_loss = criterion(logits, labels).item()

    model.train(was_training)

    expected_loss = math.log(num_classes)
    print(
        f"[Sanity Check 1] Initial Loss = {init_loss:.4f} "
        f"(Kỳ vọng ln({num_classes}) ≈ {expected_loss:.4f})"
    )
    return init_loss


def check_overfit_single_batch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    batch_transform: Optional[Callable[..., torch.Tensor]] = None,
    lr: float = 1e-3,
    steps: int = 150,
    num_samples: int = 16,
) -> float:
    """
    Sanity Check 2 (Karpathy Recipe):
    Thử train một bản sao (deepcopy) của model trên 1 batch nhỏ cố định:
    - Chỉ tối ưu các tham số `requires_grad=True` (hỗ trợ cả Linear Probe lẫn Full Fine-tune).
    - Xác nhận dòng chảy gradient (`backward()` sinh gradient > 0 và `zero_grad()` xóa sạch về 0).
    - Xác nhận model có khả năng overfit 1 batch nhỏ về Loss ≈ 0 và Accuracy = 100%.
    """
    temp_model = copy.deepcopy(model).to(device)
    _set_train_mode(temp_model)

    trainable_params = [p for p in temp_model.parameters() if p.requires_grad]
    assert trainable_params, "Không có tham số nào requires_grad=True để huấn luyện!"

    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.0)

    images, labels = next(iter(loader))
    actual_n = min(num_samples, images.size(0))
    images = images[:actual_n].to(device)
    labels = labels[:actual_n].to(device)
    if batch_transform is not None:
        # Tắt augmentation để batch cố định tuyệt đối khi kiểm tra năng lực overfit
        images = batch_transform(images, training=False)

    final_loss = 0.0
    final_acc = 0.0
    grad_verified = False

    for step_idx in tqdm(
        range(1, steps + 1),
        desc="[Sanity Check 2] Overfit",
        leave=False,
        dynamic_ncols=True,
        mininterval=1.0 if sys.stderr.isatty() else 5.0,
    ):
        optimizer.zero_grad()

        if step_idx == 2:
            residual_grad = sum(
                float(p.grad.abs().sum().item())
                for p in trainable_params
                if p.grad is not None
            )
            assert residual_grad == 0.0, "optimizer.zero_grad() chưa xóa hết gradient cũ!"

        logits = temp_model(images)
        loss = criterion(logits, labels)
        loss.backward()

        if not grad_verified:
            grad_norm = sum(
                float(p.grad.abs().sum().item())
                for p in trainable_params
                if p.grad is not None
            )
            assert grad_norm > 0.0, "Không có gradient truyền ngược qua các tham số được học!"
            grad_verified = True

        optimizer.step()

        final_loss = loss.item()
        preds = logits.argmax(dim=1)
        final_acc = (preds == labels).float().mean().item() * 100.0
        if final_loss < 1e-2 and final_acc == 100.0:
            break

    del temp_model, optimizer
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print(
        f"[Sanity Check 2] Overfit 1 batch ({actual_n} mẫu, {step_idx} bước, lr={lr}): "
        f"Final Loss = {final_loss:.4f}, Accuracy = {final_acc:.2f}% | "
        f"Gradient flow & zero_grad: OK"
    )
    return final_loss
