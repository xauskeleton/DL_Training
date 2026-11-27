import copy
import math
from typing import Optional, Sequence, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.dataset import CIFAR10_CLASSES, CIFAR10_MEAN, CIFAR10_STD
from src.visualize import plot_sample_grid


def check_dataloader_samples(
    loader: DataLoader,
    class_names: Sequence[str] = CIFAR10_CLASSES,
    save_path: Optional[str] = None,
    mean: Tuple[float, float, float] = CIFAR10_MEAN,
    std: Tuple[float, float, float] = CIFAR10_STD,
) -> None:
    """
    Sanity Check 0 (Karpathy Recipe):
    Kiểm tra trực tiếp 1 batch sau DataLoader:
    - Hình dạng tensor (B, C, H, W), kiểu dữ liệu, khoảng giá trị pixel sau Normalize.
    - Phạm vi nhãn hợp lệ [0, num_classes - 1].
    - Lưu lưới ảnh mẫu kèm tên lớp thực để kiểm tra bằng mắt.
    """
    images, labels = next(iter(loader))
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
        )
        print(f"[Sanity Check 0] Đã lưu ảnh mẫu DataLoader tại: {save_path}")


def check_initial_loss(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    num_classes: int,
    device: torch.device,
) -> float:
    """
    Sanity Check 1 (Karpathy Recipe):
    Khi mới khởi tạo, xác suất dự đoán mỗi lớp xấp xỉ 1 / num_classes,
    nên Cross-Entropy Loss ban đầu phải xấp xỉ -ln(1/C) = ln(C).
    Với CIFAR-10 (10 lớp): ln(10) ≈ 2.3026.
    """
    was_training = model.training
    model.eval()
    images, labels = next(iter(loader))
    images, labels = images.to(device), labels.to(device)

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
    lr: float = 1e-3,
    steps: int = 200,
    num_samples: int = 32,
) -> float:
    """
    Sanity Check 2 (Karpathy Recipe):
    Thử train một bản sao (deepcopy) của model trên 1 batch nhỏ (32 mẫu) cố định:
    - Kiểm tra dòng chảy gradient (`backward()` sinh gradient khác 0 và `zero_grad()` xóa sạch).
    - Nếu kiến trúc, loss và vòng lặp cập nhật đúng, model phải overfit được batch này
      về Loss ≈ 0 và Accuracy = 100%.
    - Dùng Adam(lr=1e-3) để ổn định cho cả MLP, SmallCNN lẫn ResNet-18 (kể cả khi bỏ BN/Residual).
    """
    temp_model = copy.deepcopy(model).to(device)
    temp_model.train()
    optimizer = torch.optim.Adam(temp_model.parameters(), lr=lr)

    images, labels = next(iter(loader))
    images = images[:num_samples].to(device)
    labels = labels[:num_samples].to(device)

    final_loss = 0.0
    final_acc = 0.0
    grad_verified = False

    for step_idx in range(1, steps + 1):
        optimizer.zero_grad()

        # Xác nhận zero_grad() đã xóa toàn bộ gradient cũ về 0 ở bước thứ 2
        if step_idx == 2:
            residual_grad = sum(
                float(p.grad.abs().sum().item())
                for p in temp_model.parameters()
                if p.grad is not None
            )
            assert residual_grad == 0.0, "optimizer.zero_grad() chưa xóa hết gradient cũ!"

        logits = temp_model(images)
        loss = criterion(logits, labels)
        loss.backward()

        if not grad_verified:
            grad_norm = sum(
                float(p.grad.abs().sum().item())
                for p in temp_model.parameters()
                if p.grad is not None
            )
            assert grad_norm > 0.0, "Không có gradient truyền ngược qua mô hình!"
            grad_verified = True

        optimizer.step()

        final_loss = loss.item()
        preds = logits.argmax(dim=1)
        final_acc = (preds == labels).float().mean().item() * 100.0
        if final_loss < 1e-3 and final_acc == 100.0:
            break

    print(
        f"[Sanity Check 2] Overfit 1 batch ({num_samples} mẫu, {step_idx} bước): "
        f"Final Loss = {final_loss:.4f}, Accuracy = {final_acc:.2f}% | "
        f"Gradient flow & zero_grad: OK"
    )
    return final_loss
