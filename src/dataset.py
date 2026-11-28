import os
import random
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

# 10 lớp chuẩn của bộ dữ liệu CIFAR-10
CIFAR10_CLASSES: Tuple[str, ...] = (
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
)

# Thống kê chuẩn hóa (mean, std) theo 3 kênh RGB của tập train CIFAR-10
CIFAR10_MEAN: Tuple[float, float, float] = (0.4914, 0.4822, 0.4465)
CIFAR10_STD: Tuple[float, float, float] = (0.2470, 0.2435, 0.2616)


def get_cifar10_transforms(use_augmentation: bool = True) -> Tuple[transforms.Compose, transforms.Compose]:
    """
    Tạo pipeline tiền xử lý cho CIFAR-10 (3x32x32):
    - Tập Train: tùy chọn Data Augmentation (RandomCrop 32 padding=4 + RandomHorizontalFlip)
      để phục vụ ablation 'có vs không có data augmentation'.
    - Tập Val & Test: KHÔNG BAO GIỜ áp dụng augmentation ngẫu nhiên để đánh giá công bằng.
    """
    train_ops = []
    if use_augmentation:
        train_ops.extend(
            [
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(p=0.5),
            ]
        )
    train_ops.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ]
    )

    eval_ops = [
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ]

    return transforms.Compose(train_ops), transforms.Compose(eval_ops)


def create_stratified_subset_indices(
    targets: List[int],
    samples_per_class: int = 1000,
    val_ratio: float = 0.1,
    subset_seed: int = 42,
    num_classes: int = 10,
) -> Tuple[List[int], List[int]]:
    """
    Lấy tập con cân bằng theo lớp (Stratified Sampling) cố định bằng `subset_seed`:
    - Mỗi lớp lấy đúng `samples_per_class` mẫu từ tập train gốc (mặc định 1.000 mẫu/lớp -> 10.000 ảnh).
    - Trong mỗi lớp, tách đúng `val_ratio` (mặc định 10% -> 100 mẫu/lớp -> 1.000 ảnh) làm tập Validation,
      phần còn lại (900 mẫu/lớp -> 9.000 ảnh) làm tập Train.
    - Đảm bảo tập Train và Validation hoàn toàn tách biệt (không rò rỉ dữ liệu) và cân bằng tuyệt đối.
    """
    if not (0.0 < val_ratio < 1.0):
        raise ValueError(f"val_ratio phải nằm trong (0, 1), nhận được {val_ratio}")

    targets_arr = np.asarray(targets)
    rng = np.random.default_rng(subset_seed)

    train_indices: List[int] = []
    val_indices: List[int] = []

    val_per_class = max(1, int(round(samples_per_class * val_ratio)))
    train_per_class = samples_per_class - val_per_class

    for cls_idx in range(num_classes):
        cls_indices = np.where(targets_arr == cls_idx)[0]
        if samples_per_class > len(cls_indices):
            raise ValueError(
                f"Lớp {cls_idx} chỉ có {len(cls_indices)} mẫu, không đủ lấy {samples_per_class} mẫu."
            )

        chosen = rng.choice(cls_indices, size=samples_per_class, replace=False)
        val_cls = chosen[:val_per_class].tolist()
        train_cls = chosen[val_per_class : val_per_class + train_per_class].tolist()

        val_indices.extend(val_cls)
        train_indices.extend(train_cls)

    # Xáo trộn thứ tự chỉ số một cách xác định
    rng.shuffle(train_indices)
    rng.shuffle(val_indices)

    assert len(set(train_indices) & set(val_indices)) == 0, "Rò rỉ dữ liệu giữa train và val!"
    return train_indices, val_indices


def _seed_worker(worker_id: int) -> None:
    """Cố định seed cho từng DataLoader worker nhằm đảm bảo tái lập khi num_workers > 0."""
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def get_dataloaders(
    data_dir: str = "./data/raw",
    batch_size: int = 128,
    val_ratio: float = 0.1,
    seed: int = 42,
    samples_per_class: int = 1000,
    subset_seed: int = 42,
    use_augmentation: bool = True,
    num_workers: int = 4,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Tạo bộ 3 DataLoader (train_loader, val_loader, test_loader) cho P2 — CIFAR-10 subset:
    1. Lấy tập con 10.000 ảnh từ 50.000 ảnh train gốc (1.000 ảnh/lớp), cố định bằng `subset_seed`.
    2. Tách 10% tập con (1.000 ảnh = 100 ảnh/lớp) làm Validation, 9.000 ảnh (900 ảnh/lớp) làm Train.
    3. Khởi tạo 2 đối tượng Dataset riêng cho Train và Val để đảm bảo Augmentation CHỈ chạy trên Train.
    4. Giữ nguyên toàn bộ 10.000 ảnh Test gốc của CIFAR-10 (1.000 ảnh/lớp), chỉ đánh giá đúng 1 lần ở cuối.
    5. Dùng `seed` cho thứ tự shuffle của train_loader để mỗi seed huấn luyện độc lập trên cùng tập dữ liệu.
    """
    os.makedirs(data_dir, exist_ok=True)
    train_transform, eval_transform = get_cifar10_transforms(use_augmentation=use_augmentation)

    # Tạo 2 bản Dataset riêng: bản train có thể bật augmentation, bản val/test chỉ normalize
    full_train_for_train = datasets.CIFAR10(
        root=data_dir,
        train=True,
        download=True,
        transform=train_transform,
    )
    full_train_for_val = datasets.CIFAR10(
        root=data_dir,
        train=True,
        download=False,
        transform=eval_transform,
    )
    test_dataset = datasets.CIFAR10(
        root=data_dir,
        train=False,
        download=True,
        transform=eval_transform,
    )

    train_indices, val_indices = create_stratified_subset_indices(
        targets=full_train_for_train.targets,
        samples_per_class=samples_per_class,
        val_ratio=val_ratio,
        subset_seed=subset_seed,
        num_classes=len(CIFAR10_CLASSES),
    )

    train_subset = Subset(full_train_for_train, train_indices)
    val_subset = Subset(full_train_for_val, val_indices)

    use_cuda = torch.cuda.is_available()
    loader_generator = torch.Generator().manual_seed(seed)
    worker_fn = _seed_worker if num_workers > 0 else None
    use_persistent = num_workers > 0
    prefetch = 4 if num_workers > 0 else None

    train_loader = DataLoader(
        train_subset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=use_cuda,
        persistent_workers=use_persistent,
        prefetch_factor=prefetch,
        generator=loader_generator,
        worker_init_fn=worker_fn,
    )
    val_loader = DataLoader(
        val_subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=use_cuda,
        persistent_workers=use_persistent,
        prefetch_factor=prefetch,
        worker_init_fn=worker_fn,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=use_cuda,
        prefetch_factor=prefetch,
        worker_init_fn=worker_fn,
    )

    return train_loader, val_loader, test_loader


def summarize_dataset_splits(
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
) -> Dict[str, Dict[str, int]]:
    """Thống kê nhanh số mẫu mỗi lớp của 3 tập Train / Val / Test để kiểm chứng tính cân bằng."""

    def _count_split(dataset) -> Dict[str, int]:
        if isinstance(dataset, Subset):
            base_targets = np.asarray(dataset.dataset.targets)
            labels = base_targets[dataset.indices]
        else:
            labels = np.asarray(dataset.targets)
        counts = {}
        for idx, name in enumerate(CIFAR10_CLASSES):
            counts[name] = int(np.sum(labels == idx))
        return counts

    return {
        "train": _count_split(train_loader.dataset),
        "val": _count_split(val_loader.dataset),
        "test": _count_split(test_loader.dataset),
    }
