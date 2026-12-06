import argparse
import copy
import os
import shutil
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.attention_rollout import ViTAttentionRollout
from src.dataset import (
    GPUBatchTransform,
    get_dataloaders,
    summarize_dataset_splits,
)
from src.engine import (
    collect_misclassified_samples,
    compute_per_class_accuracy,
    evaluate,
    fit,
)
from src.models import build_model, get_model_norm_stats, is_vit_model
from src.sanity_check import (
    check_dataloader_samples,
    check_initial_loss,
    check_overfit_single_batch,
)
from src.utils import (
    build_optimizer,
    build_scheduler,
    count_parameters,
    count_total_parameters,
    get_device,
    get_mean_std,
    load_config,
    save_json,
    set_seed,
    summarize_seeds,
)
from src.visualize import (
    denormalize_image,
    plot_attention_rollout_grid,
    plot_confusion_matrix,
    plot_learning_curves,
    plot_misclassified_samples,
    plot_per_class_accuracy,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Khung huấn luyện Vision Transformer (p3-visionTrans): MiniViT, ResNet-18, ViT-B/16 & ResNet-50"
    )

    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Đường dẫn tới file cấu hình YAML",
    )

    # Định danh thí nghiệm
    parser.add_argument("--project_name", type=str, default=None, help="Tên thí nghiệm / thư mục đầu ra")

    # Dữ liệu
    parser.add_argument("--dataset", type=str, default=None, choices=["cifar10", "cifar100"], help="Bộ dữ liệu")
    parser.add_argument("--data_dir", type=str, default=None, help="Thư mục dữ liệu gốc")
    parser.add_argument("--samples_per_class", type=int, default=None, help="Số ảnh train+val mỗi lớp")
    parser.add_argument("--subset_seed", type=int, default=None, help="Seed cố định tập con train/val")
    parser.add_argument("--val_ratio", type=float, default=None, help="Tỷ lệ tập validation")
    parser.add_argument("--image_size", type=int, default=None, help="Kích thước ảnh đầu vào (32 hoặc 224)")
    parser.add_argument("--batch_size", type=int, default=None, help="Batch size")
    parser.add_argument("--num_classes", type=int, default=None, help="Số lớp đầu ra")
    parser.add_argument("--num_workers", type=int, default=None, help="Số worker của DataLoader")
    parser.add_argument(
        "--use_augmentation",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Bật/tắt Data Augmentation trên tập Train",
    )

    # Mô hình
    parser.add_argument("--model_name", type=str, default=None, help="mini_vit, resnet18, vit_b16, resnet50, timm:<id>")
    parser.add_argument("--timm_name", type=str, default=None, help="Tên mô hình trên timm (VD: vit_base_patch16_224)")
    parser.add_argument("--patch_size", type=int, default=None, help="Kích thước patch của MiniViT (4 hoặc 8)")
    parser.add_argument("--embed_dim", type=int, default=None, help="Chiều embedding của MiniViT (mặc định 192)")
    parser.add_argument("--depth", type=int, default=None, help="Số lớp Transformer Encoder (mặc định 6)")
    parser.add_argument("--num_heads", type=int, default=None, help="Số đầu Attention (mặc định 3)")
    parser.add_argument("--mlp_ratio", type=float, default=None, help="Tỷ lệ ẩn MLP trong Encoder (mặc định 4.0)")
    parser.add_argument("--dropout", type=float, default=None, help="Tỷ lệ dropout")
    parser.add_argument(
        "--use_pos_embed",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Bật/tắt Position Embedding cho MiniViT (phục vụ ablation)",
    )
    parser.add_argument(
        "--pool",
        type=str,
        default=None,
        choices=["cls", "mean", "gap"],
        help="Cách tổng hợp token cuối của MiniViT: 'cls' (CLS token) hoặc 'mean'/'gap' (Average Pooling)",
    )
    parser.add_argument(
        "--pretrained",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Tải trọng số pretrained ImageNet cho model timm",
    )
    parser.add_argument(
        "--freeze_backbone",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Đóng băng backbone (Linear Probe) khi fine-tune pretrained",
    )

    # Huấn luyện
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="Danh sách seeds (VD: --seeds 42 43 44)")
    parser.add_argument("--epochs", type=int, default=None, help="Số epoch tối đa")
    parser.add_argument("--patience", type=int, default=None, help="Patience cho Early Stopping")
    parser.add_argument(
        "--use_amp",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Bật/tắt Mixed Precision (mặc định false - chạy FP32 theo lộ trình)",
    )
    parser.add_argument("--grad_clip", type=float, default=None, help="Ngưỡng clip gradient norm (mặc định 1.0)")
    parser.add_argument(
        "--optimizer",
        type=str,
        default=None,
        choices=["sgd", "adam", "adamw", "rmsprop"],
        help="Optimizer",
    )
    parser.add_argument("--lr", type=float, default=None, help="Learning Rate")
    parser.add_argument("--momentum", type=float, default=None, help="Momentum (SGD/RMSprop)")
    parser.add_argument("--weight_decay", type=float, default=None, help="Weight Decay")
    parser.add_argument(
        "--scheduler",
        type=str,
        default=None,
        choices=["none", "fixed", "step", "multistep", "cosine", "warmup_cosine", "plateau"],
        help="LR Scheduler",
    )
    parser.add_argument("--warmup_epochs", type=int, default=None, help="Số epoch warmup")
    parser.add_argument("--min_lr", type=float, default=None, help="LR tối thiểu cho cosine")

    # Đầu ra & Attention Rollout
    parser.add_argument("--checkpoint_dir", type=str, default=None, help="Thư mục gốc lưu checkpoint")
    parser.add_argument("--log_dir", type=str, default=None, help="Thư mục gốc lưu TensorBoard logs")
    parser.add_argument("--figure_dir", type=str, default=None, help="Thư mục gốc lưu biểu đồ")
    parser.add_argument("--result_dir", type=str, default=None, help="Thư mục lưu file JSON tóm tắt")
    parser.add_argument("--skip_sanity_check", action="store_true", help="Bỏ qua sanity check trước train")
    parser.add_argument(
        "--show_progress",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Hiển thị thanh tiến trình tqdm khi train/eval",
    )
    parser.add_argument(
        "--evaluate_test",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Đánh giá đúng 1 lần trên tập Test sau khi train xong",
    )
    parser.add_argument(
        "--save_attention_rollout",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Tự động vẽ lưới Attention Rollout trên ảnh Test nếu mô hình là ViT",
    )
    parser.add_argument("--num_rollout_samples", type=int, default=6, help="Số ảnh test để vẽ Attention Rollout")
    parser.add_argument("--head_fusion", type=str, default="mean", choices=["mean", "max", "min"])
    parser.add_argument("--discard_ratio", type=float, default=0.5, help="Tỷ lệ bỏ attention thấp trong rollout")

    return parser.parse_args()


def _default_config() -> Dict[str, Any]:
    return {
        "project_name": "p3_minivit_baseline",
        "data": {
            "dataset": "cifar10",
            "data_dir": "./data/raw",
            "samples_per_class": 1000,
            "subset_seed": 42,
            "val_ratio": 0.1,
            "image_size": 32,
            "batch_size": 128,
            "num_classes": 10,
            "use_augmentation": True,
            "num_workers": 0,
        },
        "model": {
            "name": "mini_vit",
            "img_size": 32,
            "patch_size": 4,
            "embed_dim": 192,
            "depth": 6,
            "num_heads": 3,
            "mlp_ratio": 4.0,
            "dropout": 0.1,
            "attn_dropout": 0.0,
            "use_pos_embed": True,
            "pool": "cls",
            "pretrained": True,
            "freeze_backbone": False,
            "use_bn": True,
            "use_residual": True,
        },
        "train": {
            "seeds": [42, 43, 44],
            "epochs": 150,
            "patience": 15,
            "use_amp": False,
            "grad_clip": 1.0,
            "optimizer": {
                "name": "adamw",
                "lr": 0.001,
                "momentum": 0.9,
                "weight_decay": 0.05,
                "nesterov": False,
            },
            "scheduler": {
                "name": "warmup_cosine",
                "warmup_epochs": 5,
                "min_lr": 1e-5,
            },
        },
        "output": {
            "checkpoint_dir": "./outputs/checkpoints",
            "log_dir": "./outputs/logs",
            "figure_dir": "./outputs/figures",
            "result_dir": "./outputs/results",
        },
    }


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    merged = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = _deep_merge(merged[k], v)
        else:
            merged[k] = copy.deepcopy(v)
    return merged


def build_config_from_args(args) -> Dict[str, Any]:
    """Nạp cấu hình theo thứ tự ưu tiên: mặc định -> file YAML (`--config`) -> tham số CLI."""
    config = _default_config()
    if args.config and os.path.exists(args.config):
        yaml_cfg = load_config(args.config)
        if yaml_cfg:
            config = _deep_merge(config, yaml_cfg)

    if args.project_name is not None:
        config["project_name"] = args.project_name

    # Data overrides
    data_map = {
        "dataset": args.dataset,
        "data_dir": args.data_dir,
        "samples_per_class": args.samples_per_class,
        "subset_seed": args.subset_seed,
        "val_ratio": args.val_ratio,
        "image_size": args.image_size,
        "batch_size": args.batch_size,
        "num_classes": args.num_classes,
        "num_workers": args.num_workers,
        "use_augmentation": args.use_augmentation,
    }
    for key, val in data_map.items():
        if val is not None:
            config["data"][key] = val

    # Tự động đồng bộ num_classes nếu user đổi --dataset mà không truyền --num_classes
    if args.dataset is not None and args.num_classes is None:
        config["data"]["num_classes"] = 100 if args.dataset == "cifar100" else 10

    # Model overrides
    model_map = {
        "name": args.model_name,
        "timm_name": args.timm_name,
        "patch_size": args.patch_size,
        "embed_dim": args.embed_dim,
        "depth": args.depth,
        "num_heads": args.num_heads,
        "mlp_ratio": args.mlp_ratio,
        "dropout": args.dropout,
        "use_pos_embed": args.use_pos_embed,
        "pool": args.pool,
        "pretrained": args.pretrained,
        "freeze_backbone": args.freeze_backbone,
    }
    for key, val in model_map.items():
        if val is not None:
            config["model"][key] = val

    # Train overrides
    if args.seeds is not None:
        config["train"]["seeds"] = args.seeds
    if args.epochs is not None:
        config["train"]["epochs"] = args.epochs
    if args.patience is not None:
        config["train"]["patience"] = args.patience
    if args.use_amp is not None:
        config["train"]["use_amp"] = args.use_amp
    if args.grad_clip is not None:
        config["train"]["grad_clip"] = args.grad_clip

    opt_map = {
        "name": args.optimizer,
        "lr": args.lr,
        "momentum": args.momentum,
        "weight_decay": args.weight_decay,
    }
    for key, val in opt_map.items():
        if val is not None:
            config["train"]["optimizer"][key] = val

    sched_map = {
        "name": args.scheduler,
        "warmup_epochs": args.warmup_epochs,
        "min_lr": args.min_lr,
    }
    for key, val in sched_map.items():
        if val is not None:
            config["train"]["scheduler"][key] = val

    out_map = {
        "checkpoint_dir": args.checkpoint_dir,
        "log_dir": args.log_dir,
        "figure_dir": args.figure_dir,
        "result_dir": args.result_dir,
    }
    for key, val in out_map.items():
        if val is not None:
            config["output"][key] = val

    return config


@torch.no_grad()
def generate_test_attention_rollout(
    model: nn.Module,
    test_loader,
    batch_transform: GPUBatchTransform,
    class_names: List[str],
    device: torch.device,
    save_path: str,
    mean: Tuple[float, float, float],
    std: Tuple[float, float, float],
    num_samples: int = 6,
    head_fusion: str = "mean",
    discard_ratio: float = 0.5,
    title: str = "ViT Attention Rollout on Test Samples",
) -> None:
    """Sinh lưới Attention Rollout trên vài mẫu ảnh Test (ưu tiên đa dạng lớp)."""
    rollout = ViTAttentionRollout(
        model=model,
        head_fusion=head_fusion,
        discard_ratio=discard_ratio,
    )

    # Chọn các mẫu thuộc các lớp khác nhau để minh họa đa dạng
    selected_imgs = []
    selected_labels = []
    seen_classes = set()

    for imgs, targets in test_loader:
        for i in range(imgs.size(0)):
            lbl = int(targets[i].item())
            if lbl not in seen_classes or len(seen_classes) >= len(class_names):
                selected_imgs.append(imgs[i])
                selected_labels.append(lbl)
                seen_classes.add(lbl)
                if len(selected_imgs) >= num_samples:
                    break
        if len(selected_imgs) >= num_samples:
            break

    if not selected_imgs:
        return

    batch_raw = torch.stack(selected_imgs, dim=0).to(device)
    batch_proc = batch_transform(batch_raw, training=False)
    logits, masks = rollout(batch_proc)
    probs = F.softmax(logits, dim=-1).cpu()

    images_rgb = [denormalize_image(batch_proc[i], mean=mean, std=std) for i in range(len(selected_imgs))]
    titles = []
    for i, true_idx in enumerate(selected_labels):
        pred_idx = int(probs[i].argmax().item())
        conf = float(probs[i, pred_idx].item() * 100.0)
        mark = "✓" if pred_idx == true_idx else "✗"
        titles.append(
            f"[{mark}] True: {class_names[true_idx]}\nPred: {class_names[pred_idx]} ({conf:.1f}%)"
        )

    plot_attention_rollout_grid(
        images_rgb=images_rgb,
        masks=masks,
        titles=titles,
        save_path=save_path,
        suptitle=f"{title} (fusion={head_fusion}, discard={discard_ratio})",
    )
    print(f"[Attention Rollout] Đã lưu bản đồ chú ý tại: {save_path}")


def run_experiment(
    config: Dict[str, Any],
    evaluate_test: bool = True,
    skip_sanity_check: bool = False,
    save_attention_rollout: bool = True,
    num_rollout_samples: int = 6,
    head_fusion: str = "mean",
    discard_ratio: float = 0.5,
    show_progress: bool = True,
) -> Dict[str, Any]:
    """
    Chạy đầy đủ 1 cấu hình thí nghiệm qua danh sách `seeds`:
    - Sanity check trên seed đầu tiên (mẫu DataLoader, loss ~ ln(C), overfit 1 batch + grad).
    - Huấn luyện với Early Stopping trên tập Validation & ghi log TensorBoard.
    - Đánh giá ĐÚNG 1 LẦN trên tập Test bằng checkpoint tốt nhất (Top-1 & Top-5).
    - Tự động sinh biểu đồ Learning Curves, Confusion Matrix, Per-Class Acc, Misclassified,
      và Attention Rollout (nếu là ViT).
    """
    device = get_device()
    project_name = config["project_name"]
    data_cfg = config["data"]
    model_cfg = config["model"]
    train_cfg = config["train"]
    output_cfg = config["output"]

    dataset_name = str(data_cfg.get("dataset", "cifar10")).lower()
    image_size = int(data_cfg.get("image_size", 32))
    show_top5 = dataset_name == "cifar100"

    exp_ckpt_dir = os.path.join(output_cfg["checkpoint_dir"], project_name)
    exp_log_dir = os.path.join(output_cfg["log_dir"], project_name)
    exp_fig_dir = os.path.join(output_cfg["figure_dir"], project_name)
    exp_result_path = os.path.join(
        output_cfg.get("result_dir", "./outputs/results"), f"{project_name}.json"
    )

    seeds: List[int] = list(train_cfg["seeds"])
    use_amp = bool(train_cfg.get("use_amp", False))
    grad_clip = train_cfg.get("grad_clip", 1.0)
    if grad_clip is not None:
        grad_clip = float(grad_clip)

    print("\n======================================================================")
    print(
        f"Project: {project_name} | Dataset: {dataset_name.upper()} ({data_cfg['samples_per_class']}/lớp, {image_size}x{image_size}) | "
        f"Model: {model_cfg['name']} | Device: {device} | "
        f"Precision: {'AMP (FP16)' if (use_amp and device.type == 'cuda') else 'FP32'}"
    )
    extra_model_info = ""
    if str(model_cfg["name"]).lower() in ("mini_vit", "vit_scratch", "minivit"):
        extra_model_info = (
            f" | Patch: {model_cfg.get('patch_size', 4)}"
            f" | PosEmbed: {model_cfg.get('use_pos_embed', True)}"
            f" | Pool: {model_cfg.get('pool', 'cls')}"
        )
    elif model_cfg.get("freeze_backbone", False):
        extra_model_info = " | Mode: Linear Probe (Frozen Backbone)"
    elif image_size >= 224:
        extra_model_info = " | Mode: Full Fine-tune"

    print(
        f"Optimizer: {train_cfg['optimizer']['name']} (lr={train_cfg['optimizer']['lr']}, "
        f"wd={train_cfg['optimizer'].get('weight_decay', 0.0)}) | "
        f"Scheduler: {train_cfg['scheduler']['name']}{extra_model_info}"
    )
    print("======================================================================")

    per_seed_records: List[Dict[str, Any]] = []
    val_accuracies: List[float] = []
    val_top5_accuracies: List[float] = []
    val_best_losses: List[float] = []
    test_accuracies: List[float] = []
    test_top5_accuracies: List[float] = []
    test_losses: List[float] = []
    avg_epoch_times: List[float] = []
    peak_vrams: List[float] = []
    per_class_runs: List[Dict[str, float]] = []

    best_overall_val = -1.0
    best_overall_ckpt_src: Optional[str] = None
    best_overall_seed: Optional[int] = None
    trainable_params = 0
    total_params = 0
    class_names_ref: List[str] = []

    for idx, seed in enumerate(seeds):
        print(f"\n--- [{project_name}] Run {idx + 1}/{len(seeds)} | Seed = {seed} ---")
        set_seed(seed)

        # 1. Nạp dữ liệu tập con cố định bằng subset_seed
        train_loader, val_loader, test_loader, class_names = get_dataloaders(
            dataset_name=dataset_name,
            data_dir=data_cfg["data_dir"],
            batch_size=int(data_cfg["batch_size"]),
            val_ratio=float(data_cfg["val_ratio"]),
            seed=seed,
            samples_per_class=int(data_cfg["samples_per_class"]),
            subset_seed=int(data_cfg.get("subset_seed", 42)),
            num_workers=int(data_cfg.get("num_workers", 0)),
        )
        class_names_ref = class_names

        # 2. Khởi tạo mô hình và thống kê chuẩn hóa khớp chính xác với mô hình (đặc biệt timm ViT vs ResNet)
        model = build_model(config).to(device)
        norm_mean, norm_std = get_model_norm_stats(model, config)

        # Lưu kèm norm_mean, norm_std và class_names vào config nhúng trong checkpoint cho inference.py
        ckpt_config = copy.deepcopy(config)
        ckpt_config["data"]["norm_mean"] = list(norm_mean)
        ckpt_config["data"]["norm_std"] = list(norm_std)
        ckpt_config["data"]["class_names"] = class_names

        batch_transform = GPUBatchTransform(
            image_size=image_size,
            mean=norm_mean,
            std=norm_std,
            use_augmentation=bool(data_cfg.get("use_augmentation", True)),
            pad=4,
        )

        criterion = nn.CrossEntropyLoss()
        optimizer = build_optimizer(model, config)
        scheduler = build_scheduler(
            optimizer=optimizer,
            config=config,
            epochs=int(train_cfg["epochs"]),
        )

        # 3. Thống kê dữ liệu, tham số & Sanity Check ở seed đầu tiên
        if idx == 0:
            trainable_params = count_parameters(model)
            total_params = count_total_parameters(model)
            split_stats = summarize_dataset_splits(train_loader, val_loader, test_loader, class_names)
            print(
                f"Tham số: {trainable_params:,} trainable / {total_params:,} total | "
                f"Norm: mean={tuple(round(v, 3) for v in norm_mean)}, std={tuple(round(v, 3) for v in norm_std)} | "
                f"Train: {sum(split_stats['train'].values()):,} | "
                f"Val: {sum(split_stats['val'].values()):,} | "
                f"Test: {sum(split_stats['test'].values()):,}"
            )
            if not skip_sanity_check:
                check_dataloader_samples(
                    train_loader,
                    class_names=class_names,
                    save_path=os.path.join(exp_fig_dir, "dataloader_samples.png"),
                    mean=norm_mean,
                    std=norm_std,
                    batch_transform=batch_transform,
                    device=device,
                    title=f"{dataset_name.upper()} Samples ({image_size}x{image_size}) - {project_name}",
                )
                check_initial_loss(
                    model=model,
                    loader=train_loader,
                    criterion=criterion,
                    num_classes=len(class_names),
                    device=device,
                    batch_transform=batch_transform,
                )
                # LR sanity check phù hợp cho cả model pretrained lớn (1e-4) lẫn model scratch (1e-3)
                is_large_pretrained = image_size >= 224 and not bool(model_cfg.get("freeze_backbone", False))
                sc_lr = 1e-4 if is_large_pretrained else 1e-3
                sc_steps = 80 if image_size >= 224 else 180
                sc_samples = 16 if image_size >= 224 else 32
                check_overfit_single_batch(
                    model=model,
                    loader=train_loader,
                    criterion=criterion,
                    device=device,
                    batch_transform=batch_transform,
                    lr=sc_lr,
                    steps=sc_steps,
                    num_samples=sc_samples,
                )

        # 4. Huấn luyện kèm Early Stopping theo Val Top-1 Accuracy
        ckpt_path = os.path.join(exp_ckpt_dir, f"best_model_seed_{seed}.pt")
        log_dir = os.path.join(exp_log_dir, f"seed_{seed}")

        history = fit(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            epochs=int(train_cfg["epochs"]),
            patience=int(train_cfg["patience"]),
            checkpoint_path=ckpt_path,
            log_dir=log_dir,
            scheduler=scheduler,
            batch_transform=batch_transform,
            use_amp=use_amp,
            config=ckpt_config,
            grad_clip=grad_clip,
            show_top5=show_top5,
            show_progress=show_progress,
        )

        best_val_acc = float(history["best_val_acc"])
        best_val_top5 = float(history["best_val_top5_acc"])
        best_val_loss = float(min(history["val_loss"])) if history["val_loss"] else float("inf")

        val_accuracies.append(best_val_acc)
        val_top5_accuracies.append(best_val_top5)
        val_best_losses.append(best_val_loss)
        avg_epoch_times.append(float(history["avg_epoch_time"]))
        peak_vrams.append(float(history["max_peak_vram_mb"]))

        if best_val_acc > best_overall_val and os.path.exists(ckpt_path):
            best_overall_val = best_val_acc
            best_overall_ckpt_src = ckpt_path
            best_overall_seed = seed

        seed_record: Dict[str, Any] = {
            "seed": seed,
            "best_val_acc": best_val_acc,
            "best_val_top5_acc": best_val_top5,
            "best_val_loss": best_val_loss,
            "best_epoch": int(history["best_epoch"]),
            "stopped_epoch": int(history["stopped_epoch"]),
            "diverged": bool(history["diverged"]),
            "avg_epoch_time_sec": float(history["avg_epoch_time"]),
            "peak_vram_mb": float(history["max_peak_vram_mb"]),
            "checkpoint_path": ckpt_path if os.path.exists(ckpt_path) else None,
        }

        if idx == 0 and history["train_loss"]:
            plot_learning_curves(
                history,
                save_path=os.path.join(exp_fig_dir, "learning_curves.png"),
                title=f"{project_name} (seed {seed})",
                show_top5=show_top5,
            )

        # 5. Đánh giá đúng 1 lần trên tập Test bằng checkpoint tốt nhất
        if evaluate_test:
            if history["diverged"] and not os.path.exists(ckpt_path):
                test_loss, test_top1, test_top5 = float("nan"), 0.0, 0.0
                per_class_acc = {cls_name: 0.0 for cls_name in class_names}
                y_pred, y_true = [], []
            else:
                test_loss, test_top1, test_top5, y_pred, y_true = evaluate(
                    model=model,
                    loader=test_loader,
                    criterion=criterion,
                    device=device,
                    batch_transform=batch_transform,
                    use_amp=use_amp,
                    desc=f"[{project_name}] Test",
                    show_progress=show_progress,
                    leave=False,
                )
                per_class_acc = compute_per_class_accuracy(y_true, y_pred, class_names)

            top5_msg = f" | Test Top-5: {test_top5:.2f}%" if show_top5 else ""
            print(
                f"[Seed {seed}] Best Val Top-1: {best_val_acc:.2f}% (epoch {history['best_epoch']}, "
                f"dừng ở epoch {history['stopped_epoch']}) | "
                f"Test Loss: {test_loss:.4f} | Test Top-1: {test_top1:.2f}%{top5_msg}"
            )

            test_accuracies.append(float(test_top1))
            test_top5_accuracies.append(float(test_top5))
            test_losses.append(float(test_loss))
            per_class_runs.append(per_class_acc)

            seed_record["test_acc"] = float(test_top1)
            seed_record["test_top5_acc"] = float(test_top5)
            seed_record["test_loss"] = float(test_loss)
            seed_record["per_class_acc"] = per_class_acc

            if idx == 0 and y_true:
                plot_confusion_matrix(
                    y_true,
                    y_pred,
                    class_names=class_names,
                    save_path=os.path.join(exp_fig_dir, "confusion_matrix.png"),
                    title=f"Confusion Matrix - {project_name} (seed {seed})",
                )
                plot_per_class_accuracy(
                    per_class_acc,
                    save_path=os.path.join(exp_fig_dir, "per_class_accuracy.png"),
                    title=f"Per-Class Test Accuracy - {project_name} (seed {seed})",
                )
                mistakes = collect_misclassified_samples(
                    model=model,
                    loader=test_loader,
                    device=device,
                    batch_transform=batch_transform,
                    max_samples=16,
                )
                plot_misclassified_samples(
                    mistakes,
                    class_names=class_names,
                    save_path=os.path.join(exp_fig_dir, "misclassified_samples.png"),
                    mean=norm_mean,
                    std=norm_std,
                    title=f"Misclassified Test Samples - {project_name} (seed {seed})",
                )

                # Mục 4: Tự động vẽ Attention Rollout cho các mô hình Vision Transformer
                if save_attention_rollout and is_vit_model(model, model_cfg.get("name")):
                    generate_test_attention_rollout(
                        model=model,
                        test_loader=test_loader,
                        batch_transform=batch_transform,
                        class_names=class_names,
                        device=device,
                        save_path=os.path.join(exp_fig_dir, "attention_rollout.png"),
                        mean=norm_mean,
                        std=norm_std,
                        num_samples=num_rollout_samples,
                        head_fusion=head_fusion,
                        discard_ratio=discard_ratio,
                        title=f"Attention Rollout - {project_name}",
                    )
        else:
            print(
                f"[Seed {seed}] Best Val Top-1: {best_val_acc:.2f}% (epoch {history['best_epoch']}, "
                f"dừng ở epoch {history['stopped_epoch']}) [Chưa chạm tập Test]"
            )

        per_seed_records.append(seed_record)

        # Giải phóng VRAM sạch sẽ giữa các seed (đặc biệt với ViT-B/16)
        del model, optimizer, scheduler
        if device.type == "cuda":
            torch.cuda.empty_cache()

    best_model_dst: Optional[str] = None
    if best_overall_ckpt_src and os.path.exists(best_overall_ckpt_src):
        best_model_dst = os.path.join(exp_ckpt_dir, "best_model.pt")
        shutil.copy2(best_overall_ckpt_src, best_model_dst)

    val_mean, val_std = get_mean_std(val_accuracies)
    val5_mean, val5_std = get_mean_std(val_top5_accuracies)
    time_mean, time_std = get_mean_std(avg_epoch_times)
    vram_mean, vram_std = get_mean_std(peak_vrams)

    summary: Dict[str, Any] = {
        "project_name": project_name,
        "dataset": dataset_name,
        "samples_per_class": int(data_cfg["samples_per_class"]),
        "image_size": image_size,
        "config": config,
        "device": str(device),
        "num_parameters": trainable_params,
        "total_parameters": total_params,
        "seeds": seeds,
        "val_acc_mean": val_mean,
        "val_acc_std": val_std,
        "val_acc_str": summarize_seeds(val_accuracies, decimals=2),
        "val_top5_mean": val5_mean,
        "val_top5_std": val5_std,
        "val_top5_str": summarize_seeds(val_top5_accuracies, decimals=2),
        "val_loss_mean": float(np.mean(val_best_losses)),
        "epoch_time_mean_sec": time_mean,
        "epoch_time_std_sec": time_std,
        "peak_vram_mean_mb": vram_mean,
        "peak_vram_std_mb": vram_std,
        "stopped_epochs": [r["stopped_epoch"] for r in per_seed_records],
        "best_epochs": [r["best_epoch"] for r in per_seed_records],
        "best_seed": best_overall_seed,
        "best_checkpoint": best_model_dst,
        "per_seed": per_seed_records,
    }

    if evaluate_test and test_accuracies:
        test_mean, test_std = get_mean_std(test_accuracies)
        test5_mean, test5_std = get_mean_std(test_top5_accuracies)
        summary["test_acc_mean"] = test_mean
        summary["test_acc_std"] = test_std
        summary["test_acc_str"] = summarize_seeds(test_accuracies, decimals=2)
        summary["test_top5_mean"] = test5_mean
        summary["test_top5_std"] = test5_std
        summary["test_top5_str"] = summarize_seeds(test_top5_accuracies, decimals=2)

        if len(class_names_ref) <= 20:
            per_class_summary = {}
            for cls_name in class_names_ref:
                cls_vals = [run[cls_name] for run in per_class_runs]
                per_class_summary[cls_name] = summarize_seeds(cls_vals, decimals=2)
            summary["per_class_test_acc"] = per_class_summary

    save_json(summary, exp_result_path)

    print("\n======================================================================")
    print(f"TỔNG HỢP [{project_name}] ({len(seeds)} seeds: {seeds})")
    print(f"  - Tham số           : {trainable_params:,} trainable / {total_params:,} total")
    print(f"  - Val Top-1 Acc     : {summary['val_acc_str']}%")
    if show_top5:
        print(f"  - Val Top-5 Acc     : {summary['val_top5_str']}%")
    if evaluate_test and test_accuracies:
        print(f"  - Test Top-1 Acc    : {summary['test_acc_str']}%")
        if show_top5:
            print(f"  - Test Top-5 Acc    : {summary['test_top5_str']}%")
        if "per_class_test_acc" in summary:
            print("  - Accuracy từng lớp :", summary["per_class_test_acc"])
    print(f"  - Epoch dừng        : {summary['stopped_epochs']} (Best: {summary['best_epochs']})")
    print(f"  - Thời gian / Epoch : {time_mean:.2f} ± {time_std:.2f} s")
    if device.type == "cuda":
        print(f"  - Peak VRAM         : {vram_mean:.1f} MB")
    if best_model_dst:
        print(f"  - Checkpoint tốt nhất: {best_model_dst}")
    print(f"  - Báo cáo JSON      : {exp_result_path}")
    print("======================================================================\n")

    return summary


def main():
    args = parse_args()
    config = build_config_from_args(args)
    run_experiment(
        config=config,
        evaluate_test=bool(args.evaluate_test),
        skip_sanity_check=bool(args.skip_sanity_check),
        save_attention_rollout=bool(args.save_attention_rollout),
        num_rollout_samples=int(args.num_rollout_samples),
        head_fusion=str(args.head_fusion),
        discard_ratio=float(args.discard_ratio),
        show_progress=bool(args.show_progress),
    )


if __name__ == "__main__":
    main()
