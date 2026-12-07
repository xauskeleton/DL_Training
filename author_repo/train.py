"""
Script huấn luyện chuyển thể từ repo chính thức uoguelph-mlrg/Cutout (DeVries & Taylor, 2017)
để chạy đúng trên tập con CIFAR-10 của P2 (10.000 ảnh: 9.000 train / 1.000 val) kèm Early Stopping.

Hỗ trợ nguyên vẹn lệnh trong README của tác giả:
    python train.py --dataset cifar10 --model resnet18 --data_augmentation --cutout --length 16
và bản không Cutout:
    python train.py --dataset cifar10 --model resnet18 --data_augmentation
"""

import argparse
import copy
import json
import os
from pathlib import Path
import random
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import MultiStepLR
from torch.utils.data import DataLoader, Subset, TensorDataset
from torchvision import datasets, transforms

# Đảm bảo import được cả khi chạy `python train.py` trong author_repo/ lẫn `python author_repo/train.py` ở root
AUTHOR_DIR = Path(__file__).resolve().parent
REPO_ROOT = AUTHOR_DIR.parent
if str(AUTHOR_DIR) not in sys.path:
    sys.path.insert(0, str(AUTHOR_DIR))

from model.resnet import ResNet18  # noqa: E402
from util.cutout import Cutout  # noqa: E402
from util.misc import CSVLogger  # noqa: E402


def parse_args():
    dataset_options = ["cifar10", "cifar100"]
    model_options = ["resnet18"]

    parser = argparse.ArgumentParser(
        description="Official uoguelph-mlrg/Cutout adapted for P9 (CIFAR-10 subset + Early Stopping)"
    )
    # Các tham số chuẩn của repo tác giả
    parser.add_argument("--dataset", "-d", default="cifar10", choices=dataset_options)
    parser.add_argument("--model", "-a", default="resnet18", choices=model_options)
    parser.add_argument(
        "--batch_size",
        type=int,
        default=128,
        help="input batch size for training (default: 128)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=200,
        help="number of epochs to train (default: 200)",
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=0.1,
        help="learning rate (default: 0.1)",
    )
    parser.add_argument(
        "--data_augmentation",
        action="store_true",
        default=False,
        help="augment data by flipping and cropping",
    )
    parser.add_argument(
        "--cutout",
        action="store_true",
        default=False,
        help="apply cutout",
    )
    parser.add_argument(
        "--n_holes",
        type=int,
        default=1,
        help="number of holes to cut out from image",
    )
    parser.add_argument(
        "--length",
        type=int,
        default=16,
        help="length of the holes",
    )
    parser.add_argument(
        "--no-cuda",
        action="store_true",
        default=False,
        help="enables CPU-only training",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="random seed (default: 42)",
    )

    # Tham số thích nghi cho P9 (tập con P2 + Early Stopping + đường dẫn log/checkpoint)
    parser.add_argument(
        "--data_dir",
        type=str,
        default=str(REPO_ROOT / "data" / "raw"),
        help="Thư mục dữ liệu CIFAR (dùng chung cache với bộ khung P2)",
    )
    parser.add_argument(
        "--samples_per_class",
        type=int,
        default=1000,
        help="Số mẫu train+val mỗi lớp (1000 -> 10.000 ảnh tập con P2; <=0 để dùng toàn bộ 50.000)",
    )
    parser.add_argument(
        "--val_ratio",
        type=float,
        default=0.1,
        help="Tỷ lệ tách Validation từ tập con train (mặc định 0.1 -> 1.000 val / 9.000 train)",
    )
    parser.add_argument(
        "--subset_seed",
        type=int,
        default=42,
        help="Seed cố định tập con stratified khớp hoàn toàn với P2",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=15,
        help="Patience cho Early Stopping theo Val Accuracy (mặc định: 15)",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=(0 if os.name == "nt" else 2),
        help="Số DataLoader worker",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=str(REPO_ROOT / "outputs" / "author_repo"),
        help="Thư mục lưu CSV log, checkpoint và JSON kết quả của repo tác giả",
    )
    parser.add_argument(
        "--run_id",
        type=str,
        default=None,
        help="Tên định danh run (mặc định tự sinh theo cấu hình + seed)",
    )
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def _seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def _build_eval_tensor_dataset(
    images_np: np.ndarray,
    targets_seq,
    mean: List[float],
    std: List[float],
) -> TensorDataset:
    """Chuyển ảnh (N, 32, 32, 3) uint8 sang Tensor đã Normalize trong RAM cho Val/Test."""
    imgs = torch.from_numpy(np.ascontiguousarray(images_np)).permute(0, 3, 1, 2).float()
    imgs.div_(255.0)
    mean_t = torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1)
    imgs.sub_(mean_t).div_(std_t)
    targets_t = torch.tensor(targets_seq, dtype=torch.long)
    return TensorDataset(imgs.contiguous(), targets_t)


def create_stratified_subset_indices(
    targets: List[int],
    samples_per_class: int,
    val_ratio: float,
    subset_seed: int,
    num_classes: int,
) -> Tuple[List[int], List[int]]:
    """
    Khớp chính xác 100% hàm `create_stratified_subset_indices` trong `src/dataset.py` của P2:
    cố định đúng cùng 9.000 ảnh train và 1.000 ảnh validation khi `subset_seed=42`.
    """
    targets_arr = np.asarray(targets)
    rng = np.random.default_rng(subset_seed)

    train_indices: List[int] = []
    val_indices: List[int] = []

    if samples_per_class <= 0:
        samples_per_class = len(targets_arr) // num_classes

    val_per_class = max(1, int(round(samples_per_class * val_ratio)))
    train_per_class = samples_per_class - val_per_class

    for cls_idx in range(num_classes):
        cls_indices = np.where(targets_arr == cls_idx)[0]
        if samples_per_class > len(cls_indices):
            raise ValueError(
                f"Lớp {cls_idx} chỉ có {len(cls_indices)} mẫu, không đủ lấy {samples_per_class} mẫu."
            )
        chosen = rng.choice(cls_indices, size=samples_per_class, replace=False)
        val_indices.extend(chosen[:val_per_class].tolist())
        train_indices.extend(chosen[val_per_class : val_per_class + train_per_class].tolist())

    rng.shuffle(train_indices)
    rng.shuffle(val_indices)
    assert len(set(train_indices) & set(val_indices)) == 0, "Rò rỉ train/val!"
    return train_indices, val_indices


@torch.no_grad()
def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float]:
    """Đánh giá model ở chế độ eval() trong torch.no_grad() (thay cho Variable(volatile=True))."""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        outputs = model(images)
        loss = criterion(outputs, labels)

        bs = images.size(0)
        total_loss += float(loss.item()) * bs
        preds = outputs.argmax(dim=1)
        correct += int((preds == labels).sum().item())
        total += bs

    avg_loss = total_loss / max(1, total)
    acc = 100.0 * correct / max(1, total)
    return avg_loss, acc


def main() -> Dict[str, object]:
    args = parse_args()
    use_cuda = (not args.no_cuda) and torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")

    set_seed(args.seed)

    if args.run_id:
        run_id = args.run_id
    else:
        cut_tag = f"cutout{args.length}" if args.cutout else "nocutout"
        aug_tag = "aug" if args.data_augmentation else "noaug"
        run_id = f"{args.dataset}_{args.model}_{aug_tag}_{cut_tag}_seed{args.seed}"

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    os.makedirs(args.data_dir, exist_ok=True)

    # Chuẩn hóa đúng theo repo tác giả uoguelph-mlrg/Cutout (mean/std CIFAR)
    author_mean = [x / 255.0 for x in [125.3, 123.0, 113.9]]
    author_std = [x / 255.0 for x in [63.0, 62.1, 66.7]]
    normalize = transforms.Normalize(mean=author_mean, std=author_std)

    train_transform = transforms.Compose([])
    if args.data_augmentation:
        train_transform.transforms.append(transforms.RandomCrop(32, padding=4))
        train_transform.transforms.append(transforms.RandomHorizontalFlip())
    train_transform.transforms.append(transforms.ToTensor())
    train_transform.transforms.append(normalize)
    if args.cutout and args.length > 0:
        train_transform.transforms.append(
            Cutout(n_holes=args.n_holes, length=args.length)
        )

    if args.dataset == "cifar10":
        num_classes = 10
        dataset_cls = datasets.CIFAR10
    else:
        num_classes = 100
        dataset_cls = datasets.CIFAR100

    # Tập train giữ nguyên pipeline PIL + Cutout của repo tác giả; Val & Test nạp thẳng Tensor đã Normalize
    raw_train_aug = dataset_cls(
        root=args.data_dir, train=True, transform=train_transform, download=True
    )
    raw_test = dataset_cls(root=args.data_dir, train=False, download=True)

    train_indices, val_indices = create_stratified_subset_indices(
        targets=raw_train_aug.targets,
        samples_per_class=args.samples_per_class,
        val_ratio=args.val_ratio,
        subset_seed=args.subset_seed,
        num_classes=num_classes,
    )

    raw_train_targets = np.asarray(raw_train_aug.targets)
    train_dataset = Subset(raw_train_aug, train_indices)
    val_dataset = _build_eval_tensor_dataset(
        raw_train_aug.data[val_indices],
        raw_train_targets[val_indices],
        author_mean,
        author_std,
    )
    test_dataset = _build_eval_tensor_dataset(
        raw_test.data,
        raw_test.targets,
        author_mean,
        author_std,
    )

    loader_gen = torch.Generator().manual_seed(args.seed)
    worker_fn = _seed_worker if args.num_workers > 0 else None

    train_loader = DataLoader(
        dataset=train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        pin_memory=use_cuda,
        num_workers=args.num_workers,
        persistent_workers=(args.num_workers > 0),
        generator=loader_gen,
        worker_init_fn=worker_fn,
    )
    val_loader = DataLoader(
        dataset=val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        pin_memory=use_cuda,
        num_workers=0,
    )
    test_loader = DataLoader(
        dataset=test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        pin_memory=use_cuda,
        num_workers=0,
    )

    cnn = ResNet18(num_classes=num_classes).to(device)
    num_params = sum(p.numel() for p in cnn.parameters() if p.requires_grad)

    criterion = nn.CrossEntropyLoss().to(device)
    cnn_optimizer = torch.optim.SGD(
        cnn.parameters(),
        lr=args.learning_rate,
        momentum=0.9,
        nesterov=True,
        weight_decay=5e-4,
    )
    scheduler = MultiStepLR(cnn_optimizer, milestones=[60, 120, 160], gamma=0.2)

    csv_path = out_dir / f"{run_id}.csv"
    ckpt_path = out_dir / f"{run_id}_best.pt"
    result_path = out_dir / f"{run_id}_result.json"

    csv_logger = CSVLogger(
        args=args,
        fieldnames=["epoch", "lr", "train_loss", "train_acc", "val_loss", "val_acc"],
        filename=str(csv_path),
    )

    print("======================================================================")
    print(f"[Author Repo] Run ID: {run_id}")
    print(
        f"Dataset: {args.dataset} (train={len(train_dataset)}, val={len(val_dataset)}, test={len(test_dataset)}) | "
        f"Model: {args.model} ({num_params:,} params) | Device: {device}"
    )
    print(
        f"Aug: {args.data_augmentation} | Cutout: {args.cutout} "
        f"(n_holes={args.n_holes}, length={args.length}) | Patience: {args.patience}"
    )
    print("======================================================================")

    best_val_acc = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    best_state: Optional[Dict[str, torch.Tensor]] = None
    no_improve = 0
    stopped_epoch = 0
    epoch_times: List[float] = []

    try:
        for epoch in range(1, args.epochs + 1):
            stopped_epoch = epoch
            if use_cuda:
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()

            cnn.train()
            xentropy_loss_avg = 0.0
            correct = 0
            total = 0

            for images, labels in train_loader:
                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)

                cnn_optimizer.zero_grad(set_to_none=True)
                pred = cnn(images)
                xentropy_loss = criterion(pred, labels)
                xentropy_loss.backward()
                cnn_optimizer.step()

                bs = images.size(0)
                xentropy_loss_avg += float(xentropy_loss.item()) * bs
                pred_cls = pred.argmax(dim=1)
                correct += int((pred_cls == labels).sum().item())
                total += bs

            train_loss = xentropy_loss_avg / max(1, total)
            train_acc = 100.0 * correct / max(1, total)

            val_loss, val_acc = evaluate_loader(cnn, val_loader, criterion, device)
            current_lr = float(cnn_optimizer.param_groups[0]["lr"])
            scheduler.step()

            if use_cuda:
                torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - t0
            epoch_times.append(elapsed)

            csv_logger.writerow(
                {
                    "epoch": epoch,
                    "lr": f"{current_lr:.6f}",
                    "train_loss": f"{train_loss:.5f}",
                    "train_acc": f"{train_acc:.3f}",
                    "val_loss": f"{val_loss:.5f}",
                    "val_acc": f"{val_acc:.3f}",
                }
            )

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_val_loss = val_loss
                best_epoch = epoch
                no_improve = 0
                best_state = {
                    k: v.detach().cpu().clone() for k, v in cnn.state_dict().items()
                }
            else:
                no_improve += 1

            print(
                f"Epoch [{epoch:03d}/{args.epochs:03d}] ({elapsed:.2f}s) | "
                f"LR: {current_lr:.5f} | "
                f"Train Loss: {train_loss:.4f}, Acc: {train_acc:.2f}% | "
                f"Val Loss: {val_loss:.4f}, Acc: {val_acc:.2f}% "
                f"(Best: {best_val_acc:.2f}% @ {best_epoch})"
            )

            if args.patience > 0 and no_improve >= args.patience:
                print(
                    f"--> Early Stopping tại epoch {epoch}! "
                    f"Best Val Acc = {best_val_acc:.2f}% (epoch {best_epoch})"
                )
                break
    finally:
        csv_logger.close()

    if best_state is not None:
        cnn.load_state_dict(best_state)
        torch.save(
            {
                "epoch": best_epoch,
                "best_val_acc": best_val_acc,
                "model_state_dict": best_state,
                "args": vars(args),
            },
            ckpt_path,
        )

    test_loss, test_acc = evaluate_loader(cnn, test_loader, criterion, device)
    test_err = 100.0 - test_acc
    avg_epoch_time = float(np.mean(epoch_times)) if epoch_times else 0.0

    summary: Dict[str, object] = {
        "run_id": run_id,
        "dataset": args.dataset,
        "model": args.model,
        "num_parameters": num_params,
        "seed": args.seed,
        "subset_seed": args.subset_seed,
        "samples_per_class": args.samples_per_class,
        "val_ratio": args.val_ratio,
        "data_augmentation": bool(args.data_augmentation),
        "cutout": bool(args.cutout),
        "n_holes": int(args.n_holes),
        "length": int(args.length) if args.cutout else 0,
        "patience": int(args.patience),
        "best_epoch": int(best_epoch),
        "stopped_epoch": int(stopped_epoch),
        "best_val_acc": float(best_val_acc),
        "best_val_loss": float(best_val_loss),
        "test_acc": float(test_acc),
        "test_err": float(test_err),
        "test_loss": float(test_loss),
        "avg_epoch_time_sec": avg_epoch_time,
        "checkpoint_path": str(ckpt_path),
        "csv_path": str(csv_path),
    }

    with open(result_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(
        f"[TEST RESULT] [{run_id}] Test Acc: {test_acc:.2f}% | "
        f"Test Error: {test_err:.2f}% | Best Val: {best_val_acc:.2f}% @ epoch {best_epoch}"
    )
    return summary


if __name__ == "__main__":
    main()
