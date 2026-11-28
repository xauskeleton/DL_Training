import argparse
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn

from main import _deep_merge, _default_config, run_experiment
from src.dataset import CIFAR10_CLASSES, get_dataloaders
from src.engine import compute_per_class_accuracy, evaluate
from src.models import build_model
from src.utils import get_device, load_checkpoint, load_config, save_json
from src.visualize import plot_ablation_comparison, plot_lr_sweep


def parse_args():
    parser = argparse.ArgumentParser(
        description="Chạy toàn bộ chuỗi thí nghiệm P2 (MLP vs CNN, AMP, Ablation ResNet-18, LR Sweep) bằng 1 lệnh"
    )
    parser.add_argument(
        "--suite",
        type=str,
        default="all",
        choices=["all", "mlp_vs_cnn", "amp", "ablation", "lr_sweep"],
        help="Chọn bộ thí nghiệm muốn chạy (mặc định: all)",
    )
    parser.add_argument(
        "--lrs",
        type=float,
        nargs="+",
        default=[0.001, 0.005, 0.02, 0.1, 0.5],
        help="5 giá trị Learning Rate theo thang log cho mục 5 (mặc định: 0.001 0.005 0.02 0.1 0.5)",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="Ghi đè danh sách seeds cho mọi thí nghiệm")
    parser.add_argument("--epochs", type=int, default=None, help="Ghi đè số epoch tối đa (hữu ích khi test nhanh)")
    parser.add_argument("--batch_size", type=int, default=None, help="Ghi đè batch size cho mọi thí nghiệm (VD: 128 hoặc 256)")
    parser.add_argument("--num_workers", type=int, default=None, help="Ghi đè số DataLoader worker (mặc định 0 với FastCIFAR10Dataset)")
    parser.add_argument("--data_dir", type=str, default=None, help="Ghi đè thư mục dữ liệu CIFAR-10")
    parser.add_argument("--skip_sanity_check", action="store_true", help="Bỏ qua sanity check để chạy nhanh hơn")
    return parser.parse_args()


def _load_with_overrides(config_path: str, args) -> Dict[str, Any]:
    cfg = _deep_merge(_default_config(), load_config(config_path))
    if args.seeds is not None:
        cfg["train"]["seeds"] = args.seeds
    if args.epochs is not None:
        cfg["train"]["epochs"] = args.epochs
    if args.batch_size is not None:
        cfg["data"]["batch_size"] = args.batch_size
    if args.num_workers is not None:
        cfg["data"]["num_workers"] = args.num_workers
    if args.data_dir is not None:
        cfg["data"]["data_dir"] = args.data_dir
    return cfg


def _format_table_row(label: str, summary: Dict[str, Any]) -> str:
    stopped = ", ".join(str(e) for e in summary["stopped_epochs"])
    test_str = summary.get("test_acc_str", "N/A")
    return (
        f"| {label} | {summary['num_parameters']:,} | {summary['val_acc_str']}% | "
        f"{test_str}% | [{stopped}] | {summary['epoch_time_mean_sec']:.2f}s | "
        f"{summary['peak_vram_mean_mb']:.1f} MB |"
    )


def _run_lr_sweep_parallel_2gpu(base_cfg: Dict[str, Any], lrs: List[float]) -> List[Dict[str, Any]]:
    """Chạy song song tối đa 2 giá trị LR cùng lúc trên GPU 0 và GPU 1 (tối ưu cho Kaggle T4 x2)."""
    result_dir = base_cfg["output"].get("result_dir", "./outputs/results")
    log_dir = "./outputs/console_logs"
    Path(log_dir).mkdir(parents=True, exist_ok=True)

    # Đảm bảo dữ liệu CIFAR-10 đã sẵn sàng trước khi tách tiến trình song song
    get_dataloaders(
        data_dir=base_cfg["data"]["data_dir"],
        batch_size=int(base_cfg["data"]["batch_size"]),
        val_ratio=float(base_cfg["data"]["val_ratio"]),
        seed=base_cfg["train"]["seeds"][0],
        samples_per_class=int(base_cfg["data"].get("samples_per_class", 1000)),
        subset_seed=int(base_cfg["data"].get("subset_seed", 42)),
        use_augmentation=False,
        num_workers=0,
    )

    sweep_records: List[Dict[str, Any]] = []
    seeds_str = [str(s) for s in base_cfg["train"]["seeds"]]

    for pair_start in range(0, len(lrs), 2):
        pair_lrs = lrs[pair_start : pair_start + 2]
        procs = []
        pair_meta = []

        print(f"\n=== LR Sweep song song 2 GPU: {pair_lrs} ===")
        for gpu_idx, lr in enumerate(pair_lrs):
            lr_tag = str(lr).replace(".", "p")
            proj_name = f"p2_lr_sweep_{lr_tag}"
            cfg = copy.deepcopy(base_cfg)
            cfg["project_name"] = proj_name
            cfg["train"]["optimizer"]["lr"] = lr

            cmd = [
                sys.executable,
                "-u",
                "main.py",
                "--config",
                "configs/default.yaml",
                "--project_name",
                proj_name,
                "--data_dir",
                str(cfg["data"]["data_dir"]),
                "--batch_size",
                str(cfg["data"]["batch_size"]),
                "--num_workers",
                str(cfg["data"].get("num_workers", 0)),
                "--epochs",
                str(cfg["train"]["epochs"]),
                "--lr",
                str(lr),
                "--seeds",
                *seeds_str,
                "--skip_sanity_check",
                "--no-evaluate_test",
            ]
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(gpu_idx)

            log_path = os.path.join(log_dir, f"{proj_name}.log")
            log_file = open(log_path, "w", encoding="utf-8")
            proc = subprocess.Popen(cmd, env=env, stdout=log_file, stderr=subprocess.STDOUT)
            procs.append((proc, log_file, log_path, proj_name, lr, cfg))
            pair_meta.append((gpu_idx, lr, proj_name))
            print(f"  [GPU {gpu_idx}] Bắt đầu {proj_name} (lr={lr}) -> log: {log_path}")

        for proc, log_file, log_path, proj_name, lr, cfg in procs:
            ret = proc.wait()
            log_file.close()
            if ret != 0:
                with open(log_path, "r", encoding="utf-8", errors="replace") as f:
                    tail = "".join(f.readlines()[-30:])
                raise RuntimeError(f"LR sweep thất bại cho {proj_name} (exit={ret}):\n{tail}")

            res_path = os.path.join(result_dir, f"{proj_name}.json")
            with open(res_path, "r", encoding="utf-8") as f:
                res = json.load(f)
            print(
                f"  [Xong] lr={lr:<6} | Val Acc: {res['val_acc_str']}% | "
                f"Val Loss: {res['val_loss_mean']:.4f} | Stopped: {res['stopped_epochs']} | "
                f"Time/Ep: {res['epoch_time_mean_sec']:.2f}s"
            )
            sweep_records.append(
                {
                    "lr": lr,
                    "val_acc_mean": res["val_acc_mean"],
                    "val_acc_std": res["val_acc_std"],
                    "val_acc_str": res["val_acc_str"],
                    "val_loss_mean": res["val_loss_mean"],
                    "stopped_epochs": res["stopped_epochs"],
                    "best_checkpoint": res["best_checkpoint"],
                    "config": cfg,
                }
            )

    return sweep_records


def run_lr_sweep(args) -> Dict[str, Any]:
    """
    Mục 5 của P2: Quét 5 giá trị Learning Rate theo thang log trên tập Validation
    (KHÔNG dùng tập Test để chọn LR). Tự động chạy song song 2 GPU khi có >= 2 GPU.
    Sau khi chọn được LR tốt nhất theo Val Accuracy, đánh giá checkpoint tốt nhất
    của LR đó đúng 1 lần trên tập Test.
    """
    base_cfg = _load_with_overrides("configs/default.yaml", args)
    lrs = sorted(args.lrs)
    num_gpus = torch.cuda.device_count()

    print("\n######################################################################")
    print(f"BẮT ĐẦU LR SWEEP THEO THANG LOG (5 giá trị): {lrs} | GPUs: {num_gpus}")
    print("######################################################################")

    if num_gpus >= 2:
        sweep_records = _run_lr_sweep_parallel_2gpu(base_cfg, lrs)
    else:
        sweep_records = []
        for lr in lrs:
            cfg = copy.deepcopy(base_cfg)
            lr_tag = str(lr).replace(".", "p")
            cfg["project_name"] = f"p2_lr_sweep_{lr_tag}"
            cfg["train"]["optimizer"]["lr"] = lr

            # Chỉ dùng Validation để chọn LR (evaluate_test=False)
            res = run_experiment(cfg, evaluate_test=False, skip_sanity_check=True)
            sweep_records.append(
                {
                    "lr": lr,
                    "val_acc_mean": res["val_acc_mean"],
                    "val_acc_std": res["val_acc_std"],
                    "val_acc_str": res["val_acc_str"],
                    "val_loss_mean": res["val_loss_mean"],
                    "stopped_epochs": res["stopped_epochs"],
                    "best_checkpoint": res["best_checkpoint"],
                    "config": cfg,
                }
            )

    val_means = [r["val_acc_mean"] for r in sweep_records]
    val_losses = [r["val_loss_mean"] for r in sweep_records]

    plot_lr_sweep(
        lrs=lrs,
        val_accs=val_means,
        val_losses=val_losses,
        save_path=os.path.join(base_cfg["output"]["figure_dir"], "lr_sweep", "lr_sweep.png"),
    )

    best_entry = max(sweep_records, key=lambda r: r["val_acc_mean"])
    best_lr = best_entry["lr"]
    best_test_acc: Optional[float] = None
    best_per_class: Optional[Dict[str, float]] = None

    # Đánh giá đúng 1 lần trên tập Test cho LR chiến thắng
    if best_entry["best_checkpoint"] and os.path.exists(best_entry["best_checkpoint"]):
        device = get_device()
        cfg = best_entry["config"]
        _, _, test_loader = get_dataloaders(
            data_dir=cfg["data"]["data_dir"],
            batch_size=int(cfg["data"]["batch_size"]),
            val_ratio=float(cfg["data"]["val_ratio"]),
            seed=cfg["train"]["seeds"][0],
            samples_per_class=int(cfg["data"].get("samples_per_class", 1000)),
            subset_seed=int(cfg["data"].get("subset_seed", 42)),
            use_augmentation=False,
            num_workers=0,
        )
        model = build_model(cfg).to(device)
        load_checkpoint(model, best_entry["best_checkpoint"], device)
        _, test_acc, y_pred, y_true = evaluate(model, test_loader, nn.CrossEntropyLoss(), device)
        best_test_acc = float(test_acc)
        best_per_class = compute_per_class_accuracy(y_true, y_pred, CIFAR10_CLASSES)
        print(
            f"\n--> LR tốt nhất trên Validation: lr={best_lr} "
            f"(Val Acc: {best_entry['val_acc_str']}%) | Test Acc (1 lần cuối): {best_test_acc:.2f}%"
        )

    clean_records = [{k: v for k, v in r.items() if k != "config"} for r in sweep_records]
    return {
        "lrs": lrs,
        "records": clean_records,
        "best_lr": best_lr,
        "best_val_acc_str": best_entry["val_acc_str"],
        "best_lr_test_acc": best_test_acc,
        "best_lr_per_class_acc": best_per_class,
    }


def main():
    args = parse_args()
    all_results: Dict[str, Any] = {}
    md_lines: List[str] = ["# Tổng Hợp Kết Quả Thí Nghiệm P2 — CNN & ResNet-18 (CIFAR-10 Subset)\n"]

    baseline_summary: Optional[Dict[str, Any]] = None

    def _get_baseline() -> Dict[str, Any]:
        nonlocal baseline_summary
        if baseline_summary is None:
            cfg = _load_with_overrides("configs/default.yaml", args)
            baseline_summary = run_experiment(
                cfg, evaluate_test=True, skip_sanity_check=args.skip_sanity_check
            )
        return baseline_summary

    # 1. Mục 2: So sánh MLP (P1) vs SmallCNN (tương đương số tham số)
    if args.suite in ("all", "mlp_vs_cnn"):
        mlp_res = run_experiment(
            _load_with_overrides("configs/p2_mlp.yaml", args),
            evaluate_test=True,
            skip_sanity_check=args.skip_sanity_check,
        )
        cnn_res = run_experiment(
            _load_with_overrides("configs/p2_small_cnn.yaml", args),
            evaluate_test=True,
            skip_sanity_check=args.skip_sanity_check,
        )
        all_results["mlp_vs_cnn"] = {"mlp": mlp_res, "small_cnn": cnn_res}

        md_lines.append("## 1. So sánh MLP (P1) vs SmallCNN (tương đương tham số)\n")
        md_lines.append("| Mô hình | Số tham số | Val Acc (%) | Test Acc (%) | Epoch dừng | Time/Epoch | Peak VRAM |")
        md_lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
        md_lines.append(_format_table_row("MLP (P1: 3072-256-128-10)", mlp_res))
        md_lines.append(_format_table_row("SmallCNN (4 Conv + Pool + GAP)", cnn_res))
        md_lines.append("")

    # 2. Mục 3: So sánh FP32 vs Mixed Precision (torch.autocast + GradScaler)
    if args.suite in ("all", "amp"):
        fp32_res = _get_baseline()
        amp_cfg = _load_with_overrides("configs/p2_resnet18_amp.yaml", args)
        if args.seeds is None:
            # Mục 3 AMP là bước tìm hiểu nên mặc định chạy 1 seed để tiết kiệm thời gian
            amp_cfg["train"]["seeds"] = [42]
        amp_res = run_experiment(
            amp_cfg,
            evaluate_test=True,
            skip_sanity_check=args.skip_sanity_check,
        )
        all_results["fp32_vs_amp"] = {"fp32": fp32_res, "amp_fp16": amp_res}

        md_lines.append("## 2. So sánh FP32 vs Mixed Precision (AMP FP16 + GradScaler)\n")
        md_lines.append("| Chế độ | Số tham số | Val Acc (%) | Test Acc (%) | Epoch dừng | Time/Epoch | Peak VRAM |")
        md_lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
        md_lines.append(_format_table_row("ResNet-18 FP32 (Baseline)", fp32_res))
        md_lines.append(_format_table_row("ResNet-18 Mixed Precision (AMP)", amp_res))
        md_lines.append("")

    # 3. Mục 4: ResNet-18 (32x32) Ablation Study (mỗi lần chỉ đổi 1 yếu tố, 3 seed)
    if args.suite in ("all", "ablation"):
        ablation_configs = [
            ("Baseline (SGD+WarmupCosine+BN+Res+Aug)", "configs/default.yaml"),
            ("Optimizer: AdamW (lr=1e-3, wd=0.05)", "configs/p2_ablation_adamw.yaml"),
            ("LR Schedule: Fixed LR (0.1)", "configs/p2_ablation_fixed_lr.yaml"),
            ("No BatchNorm (use_bn=False)", "configs/p2_ablation_no_bn.yaml"),
            ("No Residual / PlainNet-18", "configs/p2_ablation_no_residual.yaml"),
            ("No Data Augmentation", "configs/p2_ablation_no_aug.yaml"),
        ]
        ablation_results: Dict[str, Any] = {}
        plot_labels, plot_means, plot_stds = [], [], []

        md_lines.append("## 3. ResNet-18 (32×32) Ablation Study (3 seeds, mean ± std)\n")
        md_lines.append("| Cấu hình | Số tham số | Val Acc (%) | Test Acc (%) | Epoch dừng | Time/Epoch | Peak VRAM |")
        md_lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")

        for label, cfg_path in ablation_configs:
            if cfg_path == "configs/default.yaml":
                res = _get_baseline()
            else:
                res = run_experiment(
                    _load_with_overrides(cfg_path, args),
                    evaluate_test=True,
                    skip_sanity_check=args.skip_sanity_check,
                )
            ablation_results[label] = res
            plot_labels.append(label.split("(")[0].strip())
            plot_means.append(res.get("test_acc_mean", 0.0))
            plot_stds.append(res.get("test_acc_std", 0.0))
            md_lines.append(_format_table_row(label, res))

        md_lines.append("")
        all_results["ablation"] = ablation_results

        plot_ablation_comparison(
            labels=plot_labels,
            means=plot_means,
            stds=plot_stds,
            save_path="./outputs/figures/ablation_comparison.png",
        )

    # 4. Mục 5: Quét 5 giá trị Learning Rate theo thang log
    if args.suite in ("all", "lr_sweep"):
        sweep_args = copy.deepcopy(args)
        if sweep_args.seeds is None:
            # LR sweep chỉ để chọn siêu tham số trên Validation -> 1 seed nhanh gọn
            sweep_args.seeds = [42]
        sweep_res = run_lr_sweep(sweep_args)
        all_results["lr_sweep"] = sweep_res

        md_lines.append("## 4. Quét 5 giá trị Learning Rate theo thang log (ResNet-18 SGD)\n")
        md_lines.append("| Learning Rate | Best Val Acc (%) | Best Val Loss | Epoch dừng |")
        md_lines.append("| :---: | :---: | :---: | :---: |")
        for rec in sweep_res["records"]:
            stopped = ", ".join(str(e) for e in rec["stopped_epochs"])
            md_lines.append(
                f"| {rec['lr']} | {rec['val_acc_str']}% | {rec['val_loss_mean']:.4f} | [{stopped}] |"
            )
        md_lines.append(
            f"\n**LR tốt nhất (theo Validation):** `{sweep_res['best_lr']}` "
            f"(Val: {sweep_res['best_val_acc_str']}%, Test đánh giá 1 lần: {sweep_res['best_lr_test_acc']:.2f}%)\n"
            if sweep_res["best_lr_test_acc"] is not None
            else f"\n**LR tốt nhất (theo Validation):** `{sweep_res['best_lr']}`\n"
        )

    save_json(all_results, "./outputs/results/p2_summary.json")
    Path("./outputs/results").mkdir(parents=True, exist_ok=True)
    summary_md_path = "./outputs/results/p2_summary.md"
    with open(summary_md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines))

    print("\n" + "\n".join(md_lines))
    print(f"Đã lưu báo cáo tổng hợp tại: {summary_md_path} và ./outputs/results/p2_summary.json")


if __name__ == "__main__":
    main()
