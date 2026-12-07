import argparse
import copy
import os
import shutil
from typing import Any, Dict, List

import numpy as np
import torch.nn as nn

from src.cutout import cutout_cifar10_batch
from src.dataset import (
    CIFAR10_CLASSES,
    CIFAR10_MEAN,
    CIFAR10_STD,
    augment_cifar10_batch,
    get_dataloaders,
    summarize_dataset_splits,
)
from src.engine import (
    collect_misclassified_samples,
    compute_per_class_accuracy,
    evaluate,
    fit,
)
from src.models import build_model
from src.sanity_check import (
    check_dataloader_samples,
    check_initial_loss,
    check_overfit_single_batch,
)
from src.utils import (
    build_optimizer,
    build_scheduler,
    count_parameters,
    get_device,
    get_mean_std,
    load_config,
    save_json,
    set_seed,
    summarize_seeds,
)
from src.visualize import (
    plot_confusion_matrix,
    plot_learning_curves,
    plot_misclassified_samples,
    plot_per_class_accuracy,
    plot_sample_grid,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Khung huấn luyện Deep Learning P9 — Tái hiện Cutout trên tập con CIFAR-10 (P2)"
    )

    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Đường dẫn tới file cấu hình YAML",
    )

    # Định danh thí nghiệm
    parser.add_argument("--project_name", type=str, default=None, help="Tên thí nghiệm / thư mục đầu ra")

    # Dữ liệu (chỉ ghi đè YAML nếu được truyền tường minh)
    parser.add_argument("--data_dir", type=str, default=None, help="Thư mục chứa dữ liệu CIFAR-10")
    parser.add_argument("--samples_per_class", type=int, default=None, help="Số ảnh train+val mỗi lớp")
    parser.add_argument("--subset_seed", type=int, default=None, help="Seed cố định tập con train/val")
    parser.add_argument("--batch_size", type=int, default=None, help="Batch size")
    parser.add_argument("--val_ratio", type=float, default=None, help="Tỷ lệ tập validation")
    parser.add_argument("--num_classes", type=int, default=None, help="Số lớp đầu ra")
    parser.add_argument("--num_workers", type=int, default=None, help="Số worker của DataLoader")
    parser.add_argument(
        "--use_augmentation",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Bật/tắt Data Augmentation (RandomCrop + RandomHorizontalFlip)",
    )
    parser.add_argument("--cutout_length", type=int, default=None, help="Độ dài cạnh ô vuông Cutout (0 = tắt)")
    parser.add_argument("--cutout_holes", type=int, default=None, help="Số ô vuông Cutout trên mỗi ảnh")

    # Mô hình
    parser.add_argument(
        "--model_name",
        type=str,
        default=None,
        choices=["mlp", "small_cnn", "resnet18"],
        help="Kiến trúc mô hình",
    )
    parser.add_argument("--hidden_1", type=int, default=None, help="Số unit hidden layer 1 (cho MLP)")
    parser.add_argument("--hidden_2", type=int, default=None, help="Số unit hidden layer 2 (cho MLP)")
    parser.add_argument("--init_mode", type=str, default=None, choices=["default", "zeros", "large"])
    parser.add_argument(
        "--use_bn",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Bật/tắt BatchNorm2d (phục vụ ablation)",
    )
    parser.add_argument(
        "--use_residual",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Bật/tắt Residual Connection trong ResNet-18 (phục vụ ablation)",
    )

    # Huấn luyện
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="Danh sách seeds (VD: --seeds 42 43 44)")
    parser.add_argument("--epochs", type=int, default=None, help="Số epoch tối đa")
    parser.add_argument("--patience", type=int, default=None, help="Patience cho Early Stopping")
    parser.add_argument(
        "--use_amp",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Bật/tắt Mixed Precision (torch.autocast + GradScaler)",
    )
    parser.add_argument(
        "--optimizer",
        type=str,
        default=None,
        choices=["sgd", "adam", "adamw", "rmsprop"],
        help="Optimizer",
    )
    parser.add_argument("--lr", type=float, default=None, help="Learning Rate")
    parser.add_argument("--momentum", type=float, default=None, help="Momentum (cho SGD/RMSprop)")
    parser.add_argument("--weight_decay", type=float, default=None, help="Weight Decay")
    parser.add_argument(
        "--nesterov",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Bật/tắt Nesterov momentum cho SGD",
    )
    parser.add_argument(
        "--scheduler",
        type=str,
        default=None,
        choices=["none", "fixed", "step", "multistep", "cosine", "warmup_cosine", "plateau"],
        help="LR Scheduler",
    )
    parser.add_argument("--milestones", type=int, nargs="+", default=None, help="Các mốc epoch cho MultiStepLR")
    parser.add_argument("--gamma", type=float, default=None, help="Hệ số giảm LR cho StepLR/MultiStepLR")
    parser.add_argument("--warmup_epochs", type=int, default=None, help="Số epoch warmup (cho warmup_cosine)")
    parser.add_argument("--min_lr", type=float, default=None, help="LR tối thiểu cho cosine")

    # Đường dẫn đầu ra & tiện ích
    parser.add_argument("--checkpoint_dir", type=str, default=None, help="Thư mục gốc lưu checkpoint")
    parser.add_argument("--log_dir", type=str, default=None, help="Thư mục gốc lưu TensorBoard logs")
    parser.add_argument("--figure_dir", type=str, default=None, help="Thư mục gốc lưu biểu đồ")
    parser.add_argument("--result_dir", type=str, default=None, help="Thư mục lưu file JSON tóm tắt")
    parser.add_argument("--skip_sanity_check", action="store_true", help="Bỏ qua sanity check trước train")
    parser.add_argument(
        "--evaluate_test",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Đánh giá tập Test sau khi train xong (dùng --no-evaluate_test khi quét LR trên Validation)",
    )

    return parser.parse_args()


def _default_config() -> Dict[str, Any]:
    return {
        "project_name": "p9_cutout_len16",
        "data": {
            "data_dir": "./data/raw",
            "samples_per_class": 1000,
            "subset_seed": 42,
            "val_ratio": 0.1,
            "batch_size": 128,
            "num_classes": 10,
            "use_augmentation": True,
            "cutout_length": 0,
            "cutout_holes": 1,
            "num_workers": 0,
        },
        "model": {
            "name": "resnet18",
            "use_bn": True,
            "use_residual": True,
            "in_features": 3072,
            "hidden_1": 256,
            "hidden_2": 128,
            "init_mode": "default",
        },
        "train": {
            "seeds": [42, 43, 44],
            "epochs": 200,
            "patience": 15,
            "use_amp": False,
            "optimizer": {
                "name": "sgd",
                "lr": 0.1,
                "momentum": 0.9,
                "weight_decay": 5e-4,
                "nesterov": True,
            },
            "scheduler": {
                "name": "multistep",
                "milestones": [60, 120, 160],
                "gamma": 0.2,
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
    """
    Nạp cấu hình theo thứ tự ưu tiên:
    1. Giá trị mặc định nội bộ.
    2. File YAML truyền qua `--config`.
    3. Các tham số CLI được người dùng truyền tường minh (không None).
    """
    config = _default_config()
    if args.config and os.path.exists(args.config):
        yaml_cfg = load_config(args.config)
        if yaml_cfg:
            config = _deep_merge(config, yaml_cfg)

    if args.project_name is not None:
        config["project_name"] = args.project_name

    # Data overrides
    data_map = {
        "data_dir": args.data_dir,
        "samples_per_class": args.samples_per_class,
        "subset_seed": args.subset_seed,
        "batch_size": args.batch_size,
        "val_ratio": args.val_ratio,
        "num_classes": args.num_classes,
        "num_workers": args.num_workers,
        "use_augmentation": args.use_augmentation,
        "cutout_length": args.cutout_length,
        "cutout_holes": args.cutout_holes,
    }
    for key, val in data_map.items():
        if val is not None:
            config["data"][key] = val

    # Model overrides
    model_map = {
        "name": args.model_name,
        "hidden_1": args.hidden_1,
        "hidden_2": args.hidden_2,
        "init_mode": args.init_mode,
        "use_bn": args.use_bn,
        "use_residual": args.use_residual,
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

    opt_map = {
        "name": args.optimizer,
        "lr": args.lr,
        "momentum": args.momentum,
        "weight_decay": args.weight_decay,
        "nesterov": args.nesterov,
    }
    for key, val in opt_map.items():
        if val is not None:
            config["train"]["optimizer"][key] = val

    sched_map = {
        "name": args.scheduler,
        "milestones": args.milestones,
        "gamma": args.gamma,
        "warmup_epochs": args.warmup_epochs,
        "min_lr": args.min_lr,
    }
    for key, val in sched_map.items():
        if val is not None:
            config["train"]["scheduler"][key] = val

    # Output overrides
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


def run_experiment(
    config: Dict[str, Any],
    evaluate_test: bool = True,
    skip_sanity_check: bool = False,
) -> Dict[str, Any]:
    """
    Chạy đầy đủ 1 cấu hình thí nghiệm qua toàn bộ danh sách `seeds`:
    - Sanity check trên seed đầu tiên (mẫu DataLoader, loss ~ ln(10), overfit 1 batch).
    - Huấn luyện với Early Stopping trên tập Validation & ghi log TensorBoard.
    - Đánh giá ĐÚNG 1 LẦN trên tập Test bằng checkpoint tốt nhất (khi `evaluate_test=True`).
    - Tính Top-1 Accuracy, Per-Class Accuracy, Confusion Matrix, ảnh đoán sai và tổng hợp mean ± std.
    - Lưu checkpoint tốt nhất chung tại `outputs/checkpoints/<project_name>/best_model.pt`.
    """
    device = get_device()
    project_name = config["project_name"]
    data_cfg = config["data"]
    model_cfg = config["model"]
    train_cfg = config["train"]
    output_cfg = config["output"]

    exp_ckpt_dir = os.path.join(output_cfg["checkpoint_dir"], project_name)
    exp_log_dir = os.path.join(output_cfg["log_dir"], project_name)
    exp_fig_dir = os.path.join(output_cfg["figure_dir"], project_name)
    exp_result_path = os.path.join(output_cfg.get("result_dir", "./outputs/results"), f"{project_name}.json")

    seeds: List[int] = list(train_cfg["seeds"])
    use_amp = bool(train_cfg.get("use_amp", False))
    cutout_length = int(data_cfg.get("cutout_length", 0))
    cutout_holes = int(data_cfg.get("cutout_holes", 1))

    print("\n======================================================================")
    print(
        f"Project: {project_name} | Model: {model_cfg['name']} | "
        f"Device: {device} | Precision: {'AMP (FP16)' if (use_amp and device.type == 'cuda') else 'FP32'}"
    )
    print(
        f"Optimizer: {train_cfg['optimizer']['name']} (lr={train_cfg['optimizer']['lr']}, "
        f"wd={train_cfg['optimizer'].get('weight_decay', 0.0)}, "
        f"nesterov={train_cfg['optimizer'].get('nesterov', False)}) | "
        f"Scheduler: {train_cfg['scheduler']['name']} | "
        f"Aug: {data_cfg['use_augmentation']} | "
        f"Cutout: length={cutout_length}, holes={cutout_holes}"
    )
    print("======================================================================")

    per_seed_records: List[Dict[str, Any]] = []
    val_accuracies: List[float] = []
    val_best_losses: List[float] = []
    test_accuracies: List[float] = []
    test_losses: List[float] = []
    avg_epoch_times: List[float] = []
    peak_vrams: List[float] = []
    per_class_runs: List[Dict[str, float]] = []

    best_overall_val = -1.0
    best_overall_ckpt_src = None
    best_overall_seed = None
    num_params = 0

    for idx, seed in enumerate(seeds):
        print(f"\n--- [{project_name}] Run {idx + 1}/{len(seeds)} | Seed = {seed} ---")
        set_seed(seed)

        # 1. Nạp dữ liệu tập con CIFAR-10 cố định bằng subset_seed
        train_loader, val_loader, test_loader = get_dataloaders(
            data_dir=data_cfg["data_dir"],
            batch_size=int(data_cfg["batch_size"]),
            val_ratio=float(data_cfg["val_ratio"]),
            seed=seed,
            samples_per_class=int(data_cfg.get("samples_per_class", 1000)),
            subset_seed=int(data_cfg.get("subset_seed", 42)),
            use_augmentation=bool(data_cfg.get("use_augmentation", True)),
            num_workers=int(data_cfg.get("num_workers", 0)),
            cutout_length=cutout_length,
            cutout_holes=cutout_holes,
        )

        # 2. Khởi tạo mô hình, loss, optimizer và scheduler
        model = build_model(config).to(device)
        criterion = nn.CrossEntropyLoss()
        optimizer = build_optimizer(model, config)
        scheduler = build_scheduler(
            optimizer=optimizer,
            config=config,
            epochs=int(train_cfg["epochs"]),
        )

        # 3. Kiểm tra thống kê dữ liệu & Sanity Check ở seed đầu tiên
        if idx == 0:
            num_params = count_parameters(model)
            split_stats = summarize_dataset_splits(train_loader, val_loader, test_loader)
            print(
                f"Số tham số huấn luyện: {num_params:,} | "
                f"Train: {sum(split_stats['train'].values()):,} | "
                f"Val: {sum(split_stats['val'].values()):,} | "
                f"Test: {sum(split_stats['test'].values()):,}"
            )
            if not skip_sanity_check:
                check_dataloader_samples(
                    train_loader,
                    class_names=CIFAR10_CLASSES,
                    save_path=os.path.join(exp_fig_dir, "dataloader_samples.png"),
                    mean=CIFAR10_MEAN,
                    std=CIFAR10_STD,
                )
                if cutout_length > 0 or bool(data_cfg.get("use_augmentation", True)):
                    sample_imgs, sample_lbls = next(iter(train_loader))
                    if bool(data_cfg.get("use_augmentation", True)):
                        sample_imgs = augment_cifar10_batch(sample_imgs)
                    if cutout_length > 0 and cutout_holes > 0:
                        sample_imgs = cutout_cifar10_batch(
                            sample_imgs, length=cutout_length, n_holes=cutout_holes
                        )
                    plot_sample_grid(
                        images=sample_imgs,
                        labels=sample_lbls,
                        class_names=CIFAR10_CLASSES,
                        save_path=os.path.join(exp_fig_dir, "dataloader_samples_cutout.png"),
                        mean=CIFAR10_MEAN,
                        std=CIFAR10_STD,
                        max_samples=16,
                        title=f"Training Batch After Aug + Cutout (L={cutout_length})",
                    )
                check_initial_loss(
                    model, train_loader, criterion, int(data_cfg["num_classes"]), device
                )
                check_overfit_single_batch(model, train_loader, criterion, device)

        # 4. Huấn luyện kèm Early Stopping theo Val Accuracy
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
            use_amp=use_amp,
            config=config,
            use_augmentation=bool(data_cfg.get("use_augmentation", True)),
            cutout_length=cutout_length,
            cutout_holes=cutout_holes,
        )

        best_val_acc = float(history["best_val_acc"])
        best_val_loss = (
            float(min(history["val_loss"])) if history["val_loss"] else float("inf")
        )
        val_accuracies.append(best_val_acc)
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
            "best_val_loss": best_val_loss,
            "best_epoch": int(history["best_epoch"]),
            "stopped_epoch": int(history["stopped_epoch"]),
            "diverged": bool(history["diverged"]),
            "avg_epoch_time_sec": float(history["avg_epoch_time"]),
            "peak_vram_mb": float(history["max_peak_vram_mb"]),
            "checkpoint_path": ckpt_path if os.path.exists(ckpt_path) else None,
        }

        # Lưu learning curves ở seed đầu tiên
        if idx == 0 and history["train_loss"]:
            plot_learning_curves(
                history,
                save_path=os.path.join(exp_fig_dir, "learning_curves.png"),
                title=f"{project_name} (seed {seed})",
            )

        # 5. Đánh giá đúng 1 lần trên tập Test bằng checkpoint tốt nhất
        if evaluate_test:
            if history["diverged"] and not os.path.exists(ckpt_path):
                test_loss, test_acc = float("nan"), 0.0
                per_class_acc = {cls_name: 0.0 for cls_name in CIFAR10_CLASSES}
                y_pred, y_true = [], []
            else:
                test_loss, test_acc, y_pred, y_true = evaluate(
                    model, test_loader, criterion, device, use_amp=use_amp
                )
                per_class_acc = compute_per_class_accuracy(y_true, y_pred, CIFAR10_CLASSES)

            test_err = 100.0 - float(test_acc)
            print(
                f"[Seed {seed}] Best Val Acc: {best_val_acc:.2f}% (epoch {history['best_epoch']}, "
                f"dừng ở epoch {history['stopped_epoch']}) | "
                f"Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.2f}% | Test Error: {test_err:.2f}%"
            )
            test_accuracies.append(float(test_acc))
            test_losses.append(float(test_loss))
            per_class_runs.append(per_class_acc)

            seed_record["test_acc"] = float(test_acc)
            seed_record["test_err"] = float(test_err)
            seed_record["test_loss"] = float(test_loss)
            seed_record["per_class_acc"] = per_class_acc

            if idx == 0 and y_true:
                plot_confusion_matrix(
                    y_true,
                    y_pred,
                    class_names=CIFAR10_CLASSES,
                    save_path=os.path.join(exp_fig_dir, "confusion_matrix.png"),
                    title=f"Confusion Matrix - {project_name} (seed {seed})",
                )
                plot_per_class_accuracy(
                    per_class_acc,
                    save_path=os.path.join(exp_fig_dir, "per_class_accuracy.png"),
                    title=f"Per-Class Test Accuracy - {project_name} (seed {seed})",
                )
                mistakes = collect_misclassified_samples(model, test_loader, device, max_samples=16)
                plot_misclassified_samples(
                    mistakes,
                    class_names=CIFAR10_CLASSES,
                    save_path=os.path.join(exp_fig_dir, "misclassified_samples.png"),
                    mean=CIFAR10_MEAN,
                    std=CIFAR10_STD,
                    title=f"Misclassified Test Samples - {project_name} (seed {seed})",
                )
        else:
            print(
                f"[Seed {seed}] Best Val Acc: {best_val_acc:.2f}% (epoch {history['best_epoch']}, "
                f"dừng ở epoch {history['stopped_epoch']}) [Chưa chạm tập Test]"
            )

        per_seed_records.append(seed_record)

    # Lưu bản sao checkpoint tốt nhất chung để tiện dùng lại cho inference.py, P6 và P7
    best_model_dst = None
    if best_overall_ckpt_src and os.path.exists(best_overall_ckpt_src):
        best_model_dst = os.path.join(exp_ckpt_dir, "best_model.pt")
        shutil.copy2(best_overall_ckpt_src, best_model_dst)

    val_mean, val_std = get_mean_std(val_accuracies)
    time_mean, time_std = get_mean_std(avg_epoch_times)
    vram_mean, vram_std = get_mean_std(peak_vrams)

    summary: Dict[str, Any] = {
        "project_name": project_name,
        "config": config,
        "device": str(device),
        "num_parameters": num_params,
        "seeds": seeds,
        "val_acc_mean": val_mean,
        "val_acc_std": val_std,
        "val_acc_str": summarize_seeds(val_accuracies, decimals=2),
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
        test_errors = [100.0 - float(a) for a in test_accuracies]
        err_mean, err_std = get_mean_std(test_errors)
        summary["test_acc_mean"] = test_mean
        summary["test_acc_std"] = test_std
        summary["test_acc_str"] = summarize_seeds(test_accuracies, decimals=2)
        summary["test_err_mean"] = err_mean
        summary["test_err_std"] = err_std
        summary["test_err_str"] = summarize_seeds(test_errors, decimals=2)

        per_class_summary = {}
        for cls_name in CIFAR10_CLASSES:
            cls_vals = [run[cls_name] for run in per_class_runs]
            per_class_summary[cls_name] = summarize_seeds(cls_vals, decimals=2)
        summary["per_class_test_acc"] = per_class_summary

    save_json(summary, exp_result_path)

    print("\n======================================================================")
    print(f"TỔNG HỢP [{project_name}] ({len(seeds)} seeds: {seeds})")
    print(f"  - Số tham số        : {num_params:,}")
    print(f"  - Cutout            : length={cutout_length}, holes={cutout_holes}")
    print(f"  - Val Accuracy      : {summary['val_acc_str']}%")
    if evaluate_test and test_accuracies:
        print(f"  - Test Accuracy     : {summary['test_acc_str']}%")
        print(f"  - Test Error        : {summary['test_err_str']}%")
        print(
            f"[TEST RESULT] [{project_name}] Test Acc: {summary['test_acc_str']}% | "
            f"Test Error: {summary['test_err_str']}%"
        )
        print("  - Accuracy từng lớp :", summary["per_class_test_acc"])
    print(f"  - Epoch dừng        : {summary['stopped_epochs']} (Best: {summary['best_epochs']})")
    print(f"  - Thời gian / Epoch : {time_mean:.2f} ± {time_std:.2f} s")
    if device.type == "cuda":
        print(f"  - Peak VRAM         : {vram_mean:.1f} ± {vram_std:.1f} MB")
    if best_model_dst:
        print(f"  - Checkpoint tốt nhất: {best_model_dst}")
    print(f"  - Báo cáo JSON      : {exp_result_path}")
    print("======================================================================\n")

    return summary


def main():
    args = parse_args()
    config = build_config_from_args(args)
    run_experiment(
        config,
        evaluate_test=bool(args.evaluate_test),
        skip_sanity_check=args.skip_sanity_check,
    )


if __name__ == "__main__":
    main()
