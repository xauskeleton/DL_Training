import os
import random
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms

from src.cutout import PaperCutout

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


def get_cifar10_transforms(
    use_augmentation: bool = True,
    cutout_length: int = 0,
    cutout_holes: int = 1,
) -> Tuple[transforms.Compose, transforms.Compose]:
    """
    Pipeline tiền xử lý chuẩn cho CIFAR-10 (3x32x32) (giữ lại để tham chiếu & dùng cho ảnh lẻ):
    - Tập Train: RandomCrop(32, padding=4) + RandomHorizontalFlip(p=0.5) + ToTensor + Normalize
      + PaperCutout(length, n_holes) (chỉ áp dụng khi cutout_length > 0, sau bước Normalize).
    - Tập Val & Test: chỉ ToTensor + Normalize (không bao giờ augment hay Cutout).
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
    if cutout_length > 0 and cutout_holes > 0:
        train_ops.append(PaperCutout(length=cutout_length, n_holes=cutout_holes))

    eval_ops = [
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ]

    return transforms.Compose(train_ops), transforms.Compose(eval_ops)


def augment_cifar10_batch(
    x: torch.Tensor,
    pad: int = 4,
    flip_prob: float = 0.5,
    mean: Tuple[float, float, float] = CIFAR10_MEAN,
    std: Tuple[float, float, float] = CIFAR10_STD,
) -> torch.Tensor:
    """
    Data Augmentation dạng vectorized chạy trực tiếp trên GPU/CPU (thay thế hoàn toàn PIL):
    - Tương đương toán học 100% với RandomCrop(32, padding=4, fill=0) + RandomHorizontalFlip(p=0.5)
      trước ToTensor() + Normalize(mean, std):
        + Pixel viền đen (giá trị 0 trước Normalize) tương ứng giá trị `-mean / std` sau Normalize.
        + Mỗi ảnh trong batch được lật ngang và cắt vị trí (top, left) độc lập.
    - Loại bỏ hoàn toàn nghẽn cổ chai PIL trên CPU Kaggle (< 0.1 ms/batch trên GPU T4).
    """
    batch_size, channels, height, width = x.shape

    # 1. RandomHorizontalFlip độc lập cho từng ảnh trong batch
    flip_mask = torch.rand(batch_size, device=x.device) < flip_prob
    if flip_mask.any():
        x = x.clone()
        x[flip_mask] = torch.flip(x[flip_mask], dims=[3])

    # 2. RandomCrop(32, padding=4) với viền đen chuẩn hóa (-mean / std)
    mean_t = torch.tensor(mean, device=x.device, dtype=x.dtype).view(1, channels, 1, 1)
    std_t = torch.tensor(std, device=x.device, dtype=x.dtype).view(1, channels, 1, 1)
    pad_fill = -mean_t / std_t

    padded = pad_fill.expand(batch_size, channels, height + 2 * pad, width + 2 * pad).clone()
    padded[:, :, pad : pad + height, pad : pad + width] = x

    top = torch.randint(0, 2 * pad + 1, (batch_size,), device=x.device)
    left = torch.randint(0, 2 * pad + 1, (batch_size,), device=x.device)

    batch_idx = torch.arange(batch_size, device=x.device)[:, None, None]
    row_idx = top[:, None, None] + torch.arange(height, device=x.device)[None, :, None]
    col_idx = left[:, None, None] + torch.arange(width, device=x.device)[None, None, :]

    cropped = (
        padded.permute(0, 2, 3, 1)[batch_idx, row_idx, col_idx]
        .permute(0, 3, 1, 2)
        .contiguous()
    )
    return cropped


class FastCIFAR10Dataset(Dataset):
    """
    Dataset CIFAR-10 nạp sẵn toàn bộ ảnh tập con thành Tensor float32 đã Normalize trong RAM:
    - 9.000 ảnh train chỉ tốn ~110 MB RAM (1.000 ảnh val ~12 MB, 10.000 ảnh test ~122 MB).
    - Loại bỏ hoàn toàn chuyển đổi `PIL.Image.fromarray` và `ToTensor()` lặp lại ở mỗi epoch,
      giúp giải phóng nghẽn CPU trên Kaggle và tăng mạnh tốc độ huấn luyện + GPU utilization.
    """

    def __init__(
        self,
        images_np: np.ndarray,
        targets: Sequence[int],
        mean: Tuple[float, float, float] = CIFAR10_MEAN,
        std: Tuple[float, float, float] = CIFAR10_STD,
    ):
        # images_np: (N, 32, 32, 3) uint8 -> (N, 3, 32, 32) float32 đã chuẩn hóa
        imgs = torch.from_numpy(np.ascontiguousarray(images_np)).permute(0, 3, 1, 2).float()
        imgs.div_(255.0)
        mean_t = torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1)
        std_t = torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1)
        imgs.sub_(mean_t).div_(std_t)

        self.images = imgs.contiguous()
        self.targets = torch.tensor(targets, dtype=torch.long)

    def __len__(self) -> int:
        return int(self.targets.size(0))

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.images[idx], self.targets[idx]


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

    rng.shuffle(train_indices)
    rng.shuffle(val_indices)

    assert len(set(train_indices) & set(val_indices)) == 0, "Rò rỉ dữ liệu giữa train và val!"
    return train_indices, val_indices


def _seed_worker(worker_id: int) -> None:
    """Cố định seed cho từng DataLoader worker khi num_workers > 0."""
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
    num_workers: int = 0,
    cutout_length: int = 0,
    cutout_holes: int = 1,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Tạo bộ 3 DataLoader tốc độ cao (train_loader, val_loader, test_loader) cho P2 — CIFAR-10 subset:
    1. Lấy tập con 10.000 ảnh từ 50.000 ảnh train gốc (1.000 ảnh/lớp), cố định bằng `subset_seed`.
    2. Tách 10% (1.000 ảnh = 100 ảnh/lớp) làm Validation, 9.000 ảnh (900 ảnh/lớp) làm Train.
    3. Nạp sẵn toàn bộ tensor đã chuẩn hóa vào RAM (`FastCIFAR10Dataset`) để loại bỏ nghẽn PIL/CPU.
    4. Khi `use_augmentation=True`, `train_loader.use_augmentation = True` để `train_one_epoch()`
       chạy `augment_cifar10_batch()` trực tiếp trên GPU (Val & Test tuyệt đối không augment).
    5. Với tensor đã nằm sẵn trong RAM, mặc định `num_workers=0` (nhanh nhất và không gây tranh chấp
       CPU khi chạy song song 2 GPU T4 x2).
    """
    os.makedirs(data_dir, exist_ok=True)

    raw_train = datasets.CIFAR10(root=data_dir, train=True, download=True)
    raw_test = datasets.CIFAR10(root=data_dir, train=False, download=True)

    train_indices, val_indices = create_stratified_subset_indices(
        targets=raw_train.targets,
        samples_per_class=samples_per_class,
        val_ratio=val_ratio,
        subset_seed=subset_seed,
        num_classes=len(CIFAR10_CLASSES),
    )

    raw_train_targets = np.asarray(raw_train.targets)
    train_dataset = FastCIFAR10Dataset(
        images_np=raw_train.data[train_indices],
        targets=raw_train_targets[train_indices],
    )
    val_dataset = FastCIFAR10Dataset(
        images_np=raw_train.data[val_indices],
        targets=raw_train_targets[val_indices],
    )
    test_dataset = FastCIFAR10Dataset(
        images_np=raw_test.data,
        targets=raw_test.targets,
    )

    use_cuda = torch.cuda.is_available()
    loader_generator = torch.Generator().manual_seed(seed)
    worker_fn = _seed_worker if num_workers > 0 else None
    use_persistent = num_workers > 0
    prefetch = 4 if num_workers > 0 else None

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=use_cuda,
        persistent_workers=use_persistent,
        prefetch_factor=prefetch,
        generator=loader_generator,
        worker_init_fn=worker_fn,
    )
    # Gắn cờ để engine tự động bật/tắt GPU augmentation và Cutout cho tập Train
    train_loader.use_augmentation = bool(use_augmentation)
    train_loader.cutout_length = int(cutout_length)
    train_loader.cutout_holes = int(cutout_holes)

    # Val & Test đã là tensor trong RAM nên luôn dùng num_workers=0 (không tốn tiến trình phụ)
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=use_cuda,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=use_cuda,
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
            raw_t = dataset.targets
            labels = raw_t.cpu().numpy() if isinstance(raw_t, torch.Tensor) else np.asarray(raw_t)
        counts = {}
        for idx, name in enumerate(CIFAR10_CLASSES):
            counts[name] = int(np.sum(labels == idx))
        return counts

    return {
        "train": _count_split(train_loader.dataset),
        "val": _count_split(val_loader.dataset),
        "test": _count_split(test_loader.dataset),
    }
