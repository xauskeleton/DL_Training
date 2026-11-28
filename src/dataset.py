import os
import random
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms

# 10 lớp chuẩn của CIFAR-10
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

# Thống kê chuẩn hóa RGB (mean, std) cho CIFAR-10, CIFAR-100, ImageNet (ResNet) và ViT (timm)
CIFAR10_MEAN: Tuple[float, float, float] = (0.4914, 0.4822, 0.4465)
CIFAR10_STD: Tuple[float, float, float] = (0.2470, 0.2435, 0.2616)

CIFAR100_MEAN: Tuple[float, float, float] = (0.5071, 0.4867, 0.4408)
CIFAR100_STD: Tuple[float, float, float] = (0.2675, 0.2565, 0.2761)

IMAGENET_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)

VIT_IMAGENET_MEAN: Tuple[float, float, float] = (0.5, 0.5, 0.5)
VIT_IMAGENET_STD: Tuple[float, float, float] = (0.5, 0.5, 0.5)


def get_default_norm_stats(
    dataset_name: str = "cifar10",
    image_size: int = 32,
) -> Tuple[Tuple[float, float, float], Tuple[float, float, float]]:
    """Trả về (mean, std) mặc định theo bộ dữ liệu và kích thước ảnh."""
    if image_size >= 224:
        return IMAGENET_MEAN, IMAGENET_STD
    if dataset_name.lower() == "cifar100":
        return CIFAR100_MEAN, CIFAR100_STD
    return CIFAR10_MEAN, CIFAR10_STD


def get_eval_pil_transform(
    image_size: int = 224,
    mean: Tuple[float, float, float] = IMAGENET_MEAN,
    std: Tuple[float, float, float] = IMAGENET_STD,
) -> transforms.Compose:
    """Pipeline tiền xử lý chuẩn PIL dùng cho suy luận ảnh đơn lẻ (`inference.py`)."""
    ops = [
        transforms.Resize(
            (image_size, image_size),
            interpolation=transforms.InterpolationMode.BICUBIC,
        ),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ]
    return transforms.Compose(ops)


class GPUBatchTransform:
    """
    Tiền xử lý & Data Augmentation dạng vectorized chạy trực tiếp trên GPU/CPU:
    - Loại bỏ hoàn toàn nghẽn PIL CPU trên Kaggle (đặc biệt khi upscale 32x32 -> 224x224
      cho ViT-B/16 & ResNet-50 pretrained hoặc chạy 150 epoch MiniViT song song 2 GPU T4).
    - Ảnh 32x32 (CIFAR-10 scratch):
        + Train + aug: RandomHorizontalFlip(p=0.5) + RandomCrop(32, pad=4, fill=0) + Normalize.
        + Eval / no-aug: Normalize.
    - Ảnh 224x224 (CIFAR-100 pretrained):
        + Train + aug: RandomHorizontalFlip(p=0.5) -> Resize bicubic lên 256x256
                       -> RandomCrop(224x224) không viền đen -> Normalize (chuẩn ImageNet/ViT).
        + Eval / no-aug: Resize bicubic trực tiếp lên 224x224 -> Normalize.
    """

    def __init__(
        self,
        image_size: int = 32,
        mean: Tuple[float, float, float] = CIFAR10_MEAN,
        std: Tuple[float, float, float] = CIFAR10_STD,
        use_augmentation: bool = True,
        pad: int = 4,
        flip_prob: float = 0.5,
    ):
        self.image_size = int(image_size)
        self.mean = tuple(float(m) for m in mean)
        self.std = tuple(float(s) for s in std)
        self.use_augmentation = bool(use_augmentation)
        self.pad = int(pad)
        self.flip_prob = float(flip_prob)
        self._stats_cache: Dict[Tuple[torch.device, torch.dtype], Tuple[torch.Tensor, torch.Tensor]] = {}

    def _get_stats(self, device: torch.device, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        key = (device, dtype)
        if key not in self._stats_cache:
            mean_t = torch.tensor(self.mean, device=device, dtype=dtype).view(1, 3, 1, 1)
            std_t = torch.tensor(self.std, device=device, dtype=dtype).view(1, 3, 1, 1)
            self._stats_cache[key] = (mean_t, std_t)
        return self._stats_cache[key]

    @staticmethod
    def _random_crop_batch(x: torch.Tensor, out_h: int, out_w: int) -> torch.Tensor:
        """Cắt ngẫu nhiên (out_h, out_w) độc lập cho từng ảnh trong batch (B, C, H, W)."""
        batch_size, _, in_h, in_w = x.shape
        max_top = in_h - out_h
        max_left = in_w - out_w
        if max_top <= 0 and max_left <= 0:
            return x

        top = torch.randint(0, max_top + 1, (batch_size,), device=x.device)
        left = torch.randint(0, max_left + 1, (batch_size,), device=x.device)

        batch_idx = torch.arange(batch_size, device=x.device)[:, None, None]
        row_idx = top[:, None, None] + torch.arange(out_h, device=x.device)[None, :, None]
        col_idx = left[:, None, None] + torch.arange(out_w, device=x.device)[None, None, :]

        x_hwc = x.permute(0, 2, 3, 1)
        cropped = x_hwc[batch_idx, row_idx, col_idx].permute(0, 3, 1, 2).contiguous()
        return cropped

    def __call__(self, x: torch.Tensor, training: bool = False) -> torch.Tensor:
        # Chuyển uint8 [0..255] -> float32 [0..1] ngay trên thiết bị đích
        if x.dtype == torch.uint8:
            x = x.float().div_(255.0)
        else:
            x = x.float()

        batch_size, channels, height, width = x.shape
        apply_aug = bool(training and self.use_augmentation)

        # 1. Lật ngang ngẫu nhiên độc lập cho từng ảnh
        if apply_aug and self.flip_prob > 0.0:
            flip_mask = torch.rand(batch_size, device=x.device) < self.flip_prob
            if flip_mask.any():
                x = x.clone()
                x[flip_mask] = torch.flip(x[flip_mask], dims=[3])

        # 2. Biến đổi kích thước & cắt ngẫu nhiên
        if self.image_size == height and self.image_size == width:
            if apply_aug and self.pad > 0:
                padded = F.pad(x, (self.pad, self.pad, self.pad, self.pad), mode="constant", value=0.0)
                x = self._random_crop_batch(padded, self.image_size, self.image_size)
        else:
            if apply_aug:
                # Upscale nhẹ lên 256 rồi random crop 224 (tránh viền đen & chống overfit trên tập nhỏ)
                resize_dim = int(round(self.image_size * 256 / 224))
                x = F.interpolate(
                    x,
                    size=(resize_dim, resize_dim),
                    mode="bicubic",
                    align_corners=False,
                ).clamp_(0.0, 1.0)
                x = self._random_crop_batch(x, self.image_size, self.image_size)
            else:
                x = F.interpolate(
                    x,
                    size=(self.image_size, self.image_size),
                    mode="bicubic",
                    align_corners=False,
                ).clamp_(0.0, 1.0)

        # 3. Chuẩn hóa theo thống kê của mô hình / bộ dữ liệu
        mean_t, std_t = self._get_stats(x.device, x.dtype)
        x = (x - mean_t) / std_t
        return x


class FastCIFARDataset(Dataset):
    """
    Dataset CIFAR-10 / CIFAR-100 nạp sẵn toàn bộ ảnh tập con dạng tensor uint8 (N, 3, 32, 32)
    trong RAM (~27 MB cho 9.000 ảnh):
    - Lưu uint8 giúp giảm 4x băng thông truyền PCIe lên GPU so với float32 và giảm 49x so với 224x224.
    - Phối hợp với `GPUBatchTransform` để resize, augment và normalize cực nhanh trên GPU.
    """

    def __init__(
        self,
        images_np: np.ndarray,
        targets: Sequence[int],
        class_names: Sequence[str],
    ):
        # images_np: (N, 32, 32, 3) uint8 -> (N, 3, 32, 32) uint8 contiguous
        self.images = (
            torch.from_numpy(np.ascontiguousarray(images_np))
            .permute(0, 3, 1, 2)
            .contiguous()
        )
        self.targets = torch.tensor(targets, dtype=torch.long)
        self.classes = list(class_names)

    def __len__(self) -> int:
        return int(self.targets.size(0))

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.images[idx], self.targets[idx]


def create_stratified_subset_indices(
    targets: Sequence[int],
    samples_per_class: int = 1000,
    val_ratio: float = 0.1,
    subset_seed: int = 42,
    num_classes: int = 10,
) -> Tuple[List[int], List[int]]:
    """
    Lấy tập con cân bằng theo lớp (Stratified Sampling) cố định bằng `subset_seed`:
    - CIFAR-10 (P2 & ViT scratch): 1.000 ảnh/lớp x 10 lớp = 10.000 ảnh (9.000 train / 1.000 val).
    - CIFAR-100 (100 ảnh/lớp): 100 ảnh/lớp x 100 lớp = 10.000 ảnh (9.000 train / 1.000 val).
    - CIFAR-100 (10 ảnh/lớp): 10 ảnh/lớp x 100 lớp = 1.000 ảnh (800 train / 200 val với val_ratio=0.2,
      hoặc 900 train / 100 val với val_ratio=0.1).
    - Đảm bảo tập Train và Validation hoàn toàn tách biệt (không rò rỉ dữ liệu).
    """
    if not (0.0 < val_ratio < 1.0):
        raise ValueError(f"val_ratio phải nằm trong (0, 1), nhận được {val_ratio}")

    targets_arr = np.asarray(targets)
    rng = np.random.default_rng(subset_seed)

    train_indices: List[int] = []
    val_indices: List[int] = []

    val_per_class = max(1, int(round(samples_per_class * val_ratio)))
    if val_per_class >= samples_per_class:
        raise ValueError(
            f"val_per_class={val_per_class} phải nhỏ hơn samples_per_class={samples_per_class}"
        )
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
    dataset_name: str = "cifar10",
    data_dir: str = "./data/raw",
    batch_size: int = 128,
    val_ratio: float = 0.1,
    seed: int = 42,
    samples_per_class: int = 1000,
    subset_seed: int = 42,
    num_workers: int = 0,
) -> Tuple[DataLoader, DataLoader, DataLoader, List[str]]:
    """
    Tạo bộ 3 DataLoader tốc độ cao cho cả CIFAR-10 và CIFAR-100 cùng danh sách tên lớp:
    - Lưu sẵn ảnh uint8 trong RAM (`FastCIFARDataset`) -> `num_workers=0` tối ưu trên Kaggle 2xT4.
    - Tập Test luôn giữ nguyên toàn bộ 10.000 ảnh gốc và chỉ dùng ĐÚNG 1 LẦN ở cuối.
    """
    os.makedirs(data_dir, exist_ok=True)
    ds_name = dataset_name.lower()

    if ds_name == "cifar10":
        raw_train = datasets.CIFAR10(root=data_dir, train=True, download=True)
        raw_test = datasets.CIFAR10(root=data_dir, train=False, download=True)
        class_names = list(CIFAR10_CLASSES)
    elif ds_name == "cifar100":
        raw_train = datasets.CIFAR100(root=data_dir, train=True, download=True)
        raw_test = datasets.CIFAR100(root=data_dir, train=False, download=True)
        class_names = list(raw_train.classes)
    else:
        raise ValueError(
            f"Bộ dữ liệu '{dataset_name}' chưa được hỗ trợ. Các tùy chọn: 'cifar10', 'cifar100'."
        )

    num_classes = len(class_names)
    train_indices, val_indices = create_stratified_subset_indices(
        targets=raw_train.targets,
        samples_per_class=samples_per_class,
        val_ratio=val_ratio,
        subset_seed=subset_seed,
        num_classes=num_classes,
    )

    raw_train_targets = np.asarray(raw_train.targets)
    train_dataset = FastCIFARDataset(
        images_np=raw_train.data[train_indices],
        targets=raw_train_targets[train_indices],
        class_names=class_names,
    )
    val_dataset = FastCIFARDataset(
        images_np=raw_train.data[val_indices],
        targets=raw_train_targets[val_indices],
        class_names=class_names,
    )
    test_dataset = FastCIFARDataset(
        images_np=raw_test.data,
        targets=raw_test.targets,
        class_names=class_names,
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

    return train_loader, val_loader, test_loader, class_names


def get_cifar100_class_names(data_dir: str = "./data/raw") -> List[str]:
    """Đọc danh sách 100 tên lớp chuẩn của CIFAR-100 từ torchvision (tự tải nếu chưa có)."""
    os.makedirs(data_dir, exist_ok=True)
    ds = datasets.CIFAR100(root=data_dir, train=False, download=True)
    return list(ds.classes)


def summarize_dataset_splits(
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    class_names: Optional[Sequence[str]] = None,
) -> Dict[str, Dict[str, int]]:
    """Thống kê số mẫu mỗi lớp của 3 tập Train / Val / Test để kiểm chứng tính cân bằng."""
    if class_names is None:
        class_names = getattr(train_loader.dataset, "classes", CIFAR10_CLASSES)

    def _count_split(dataset) -> Dict[str, int]:
        if isinstance(dataset, Subset):
            base_targets = np.asarray(dataset.dataset.targets)
            labels = base_targets[dataset.indices]
        else:
            raw_t = dataset.targets
            labels = raw_t.cpu().numpy() if isinstance(raw_t, torch.Tensor) else np.asarray(raw_t)
        return {name: int(np.sum(labels == idx)) for idx, name in enumerate(class_names)}

    return {
        "train": _count_split(train_loader.dataset),
        "val": _count_split(val_loader.dataset),
        "test": _count_split(test_loader.dataset),
    }
