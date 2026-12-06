import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Dict, List, Optional, Tuple

import torch
from tqdm.auto import tqdm

from main import _deep_merge, _default_config, generate_test_attention_rollout, run_experiment
from src.dataset import GPUBatchTransform, get_dataloaders
from src.models import build_model, get_model_norm_stats
from src.utils import get_device, load_checkpoint, load_config, save_json
from src.visualize import plot_model_comparison


def parse_args():
    parser = argparse.ArgumentParser(
        description="Chạy toàn bộ chuỗi thí nghiệm p3-visionTrans (MiniViT vs ResNet-18, Ablation, Pretrained CIFAR-100, Attention Rollout)"
    )
    parser.add_argument(
        "--suite",
        type=str,
        default="all",
        choices=["all", "scratch", "ablation", "pretrained", "pretrained_100", "pretrained_10", "rollout"],
        help="Chọn bộ thí nghiệm cần chạy (mặc định: all)",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="Ghi đè danh sách seeds cho mọi thí nghiệm")
    parser.add_argument("--epochs", type=int, default=None, help="Ghi đè số epoch tối đa (tiện test nhanh)")
    parser.add_argument("--batch_size", type=int, default=None, help="Ghi đè batch size")
    parser.add_argument("--num_workers", type=int, default=None, help="Ghi đè num_workers (mặc định 0 với FastCIFARDataset)")
    parser.add_argument("--data_dir", type=str, default=None, help="Ghi đè thư mục dữ liệu gốc")
    parser.add_argument("--skip_sanity_check", action="store_true", help="Bỏ qua sanity check")
    parser.add_argument(
        "--show_progress",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Hiển thị thanh tiến trình tqdm",
    )
    parser.add_argument(
        "--parallel_2gpu",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Tự động ghép cặp chạy song song khi phát hiện >= 2 GPU (tối ưu Kaggle 2xT4)",
    )
    parser.add_argument(
        "--rollout_checkpoint",
        type=str,
        default="outputs/checkpoints/p3_vit_b16_ft_100/best_model.pt",
        help="Checkpoint ViT pretrained dùng cho suite 'rollout'",
    )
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


def _build_cli_cmd(config_path: str, args, show_progress: Optional[bool] = None) -> List[str]:
    cmd = [sys.executable, "-u", "main.py", "--config", config_path]
    if args.seeds is not None:
        cmd.extend(["--seeds", *[str(s) for s in args.seeds]])
    if args.epochs is not None:
        cmd.extend(["--epochs", str(args.epochs)])
    if args.batch_size is not None:
        cmd.extend(["--batch_size", str(args.batch_size)])
    if args.num_workers is not None:
        cmd.extend(["--num_workers", str(args.num_workers)])
    if args.data_dir is not None:
        cmd.extend(["--data_dir", str(args.data_dir)])
    if args.skip_sanity_check:
        cmd.append("--skip_sanity_check")
    sp = args.show_progress if show_progress is None else show_progress
    cmd.append("--show_progress" if sp else "--no-show_progress")
    return cmd


def _run_configs(
    items: List[Tuple[str, str]],
    args,
    cache: Dict[str, Dict[str, Any]],
) -> List[Tuple[str, Dict[str, Any]]]:
    """
    Chạy danh sách `(label, config_path)`.
    Nếu máy có >= 2 GPU và `args.parallel_2gpu=True`, tự động ghép cặp chạy song song
    trên GPU 0 và GPU 1 (tải sẵn dữ liệu trước để tránh xung đột).
    """
    to_run = [(lbl, path) for lbl, path in items if path not in cache]
    num_gpus = torch.cuda.device_count()
    use_parallel = bool(args.parallel_2gpu and num_gpus >= 2 and len(to_run) >= 2)

    if use_parallel:
        # Đảm bảo bộ dữ liệu và trọng số pretrained timm đã cache sẵn trước khi tách tiến trình
        datasets_needed = set()
        timm_models_needed = set()
        data_dir = args.data_dir or "./data/raw"
        for _, path in to_run:
            cfg_tmp = load_config(path)
            datasets_needed.add(str(cfg_tmp.get("data", {}).get("dataset", "cifar10")).lower())
            m_cfg = cfg_tmp.get("model", {})
            if m_cfg.get("pretrained", False) and m_cfg.get("timm_name"):
                timm_models_needed.add(str(m_cfg["timm_name"]))
        for ds in datasets_needed:
            get_dataloaders(
                dataset_name=ds,
                data_dir=data_dir,
                batch_size=32,
                samples_per_class=10,
                val_ratio=0.2,
                num_workers=0,
            )
        if timm_models_needed:
            import timm
            for t_name in sorted(timm_models_needed):
                print(f"[Pre-cache] Tải sẵn trọng số pretrained timm: {t_name}")
                timm.create_model(t_name, pretrained=True)

        log_dir = "./outputs/console_logs"
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        log_fn = tqdm.write if args.show_progress else print
        exp_pbar = tqdm(
            total=len(to_run),
            desc="Experiments (2-GPU)",
            disable=not args.show_progress,
            dynamic_ncols=True,
        )

        try:
            for i in range(0, len(to_run), 2):
                pair = to_run[i : i + 2]
                if len(pair) == 1:
                    _, path = pair[0]
                    cfg = _load_with_overrides(path, args)
                    cache[path] = run_experiment(
                        cfg,
                        evaluate_test=True,
                        skip_sanity_check=args.skip_sanity_check,
                        show_progress=bool(args.show_progress),
                    )
                    exp_pbar.update(1)
                    continue

                procs = []
                log_fn(f"\n=== Chạy song song 2 GPU: {[lbl for lbl, _ in pair]} ===")
                for gpu_idx, (lbl, path) in enumerate(pair):
                    cfg = _load_with_overrides(path, args)
                    proj_name = cfg["project_name"]
                    # Tắt tqdm trong file log con để log không bị nhiễu ký tự \r
                    cmd = _build_cli_cmd(path, args, show_progress=False)
                    env = os.environ.copy()
                    env["CUDA_VISIBLE_DEVICES"] = str(gpu_idx)
                    log_path = os.path.join(log_dir, f"{proj_name}.log")
                    log_file = open(log_path, "w", encoding="utf-8")
                    proc = subprocess.Popen(cmd, env=env, stdout=log_file, stderr=subprocess.STDOUT)
                    procs.append((proc, log_file, log_path, lbl, path, cfg))
                    log_fn(f"  [GPU {gpu_idx}] Bắt đầu {lbl} ({proj_name}) -> log: {log_path}")

                for proc, log_file, log_path, lbl, path, cfg in procs:
                    ret = proc.wait()
                    log_file.close()
                    if ret != 0:
                        with open(log_path, "r", encoding="utf-8", errors="replace") as f:
                            tail = "".join(f.readlines()[-35:])
                        raise RuntimeError(f"Thí nghiệm '{lbl}' thất bại (exit={ret}):\n{tail}")
                    res_path = os.path.join(
                        cfg["output"].get("result_dir", "./outputs/results"),
                        f"{cfg['project_name']}.json",
                    )
                    with open(res_path, "r", encoding="utf-8") as f:
                        res = json.load(f)
                    cache[path] = res
                    log_fn(
                        f"  [Xong] {lbl} | Val Top-1: {res['val_acc_str']}% | "
                        f"Test Top-1: {res.get('test_acc_str', 'N/A')}% | "
                        f"Time/Ep: {res['epoch_time_mean_sec']:.2f}s"
                    )
                    exp_pbar.update(1)
        finally:
            exp_pbar.close()
    else:
        for _, path in tqdm(
            to_run,
            desc="Experiments",
            disable=not args.show_progress,
            dynamic_ncols=True,
        ):
            cfg = _load_with_overrides(path, args)
            cache[path] = run_experiment(
                cfg,
                evaluate_test=True,
                skip_sanity_check=args.skip_sanity_check,
                show_progress=bool(args.show_progress),
            )

    return [(lbl, cache[path]) for lbl, path in items]


def _format_scratch_row(label: str, res: Dict[str, Any]) -> str:
    stopped = ", ".join(str(e) for e in res["stopped_epochs"])
    return (
        f"| {label} | {res['total_parameters']:,} | {res['val_acc_str']}% | "
        f"{res.get('test_acc_str', 'N/A')}% | [{stopped}] | {res['epoch_time_mean_sec']:.2f}s |"
    )


def _format_pretrained_row(label: str, res: Dict[str, Any]) -> str:
    stopped = ", ".join(str(e) for e in res["stopped_epochs"])
    return (
        f"| {label} | {res['num_parameters']:,} / {res['total_parameters']:,} | "
        f"{res['val_acc_str']}% | {res.get('test_acc_str', 'N/A')}% | "
        f"{res.get('test_top5_str', 'N/A')}% | [{stopped}] | {res['epoch_time_mean_sec']:.2f}s |"
    )


def run_rollout_showcase(checkpoint_path: str, data_dir: str = "./data/raw") -> None:
    """Mục 4: Vẽ lưới Attention Rollout (so sánh cả head_fusion='mean' và 'max') từ ViT pretrained."""
    if not os.path.exists(checkpoint_path):
        print(f"[Bỏ qua Attention Rollout] Không tìm thấy checkpoint: {checkpoint_path}")
        return

    device = get_device()
    ckpt_raw = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = ckpt_raw.get("config") or load_config("configs/p3_vit_b16_ft_100.yaml")
    data_cfg = config["data"]

    _, _, test_loader, class_names = get_dataloaders(
        dataset_name=str(data_cfg.get("dataset", "cifar100")),
        data_dir=data_dir or data_cfg.get("data_dir", "./data/raw"),
        batch_size=16,
        val_ratio=float(data_cfg.get("val_ratio", 0.1)),
        seed=42,
        samples_per_class=int(data_cfg.get("samples_per_class", 100)),
        subset_seed=int(data_cfg.get("subset_seed", 42)),
        num_workers=0,
    )

    model = build_model(config).to(device)
    load_checkpoint(model, checkpoint_path, device)
    model.eval()

    norm_mean, norm_std = get_model_norm_stats(model, config)
    batch_transform = GPUBatchTransform(
        image_size=int(data_cfg.get("image_size", 224)),
        mean=norm_mean,
        std=norm_std,
        use_augmentation=False,
    )

    for fusion in ("mean", "max"):
        save_path = f"./outputs/figures/vit_b16_attention_rollout_{fusion}.png"
        generate_test_attention_rollout(
            model=model,
            test_loader=test_loader,
            batch_transform=batch_transform,
            class_names=class_names,
            device=device,
            save_path=save_path,
            mean=norm_mean,
            std=norm_std,
            num_samples=8,
            head_fusion=fusion,
            discard_ratio=0.5,
            title=f"ViT-B/16 Pretrained Attention Rollout ({config['project_name']})",
        )


def main():
    args = parse_args()
    all_results: Dict[str, Any] = {}
    cache: Dict[str, Dict[str, Any]] = {}
    md_lines: List[str] = ["# Tổng Hợp Kết Quả Thí Nghiệm p3-visionTrans — Vision Transformer vs CNN\n"]

    # 1. Mục 1: MiniViT (tự build từ đầu) vs ResNet-18 (từ P2) trên tập con CIFAR-10 (150 epochs, 3 seeds)
    if args.suite in ("all", "scratch"):
        scratch_items = [
            ("MiniViT Baseline (patch=4, CLS, PosEmbed)", "configs/default.yaml"),
            ("ResNet-18 (32×32 từ P2, cùng 150 epoch)", "configs/p3_resnet18_scratch.yaml"),
        ]
        scratch_res = _run_configs(scratch_items, args, cache)
        all_results["scratch_vit_vs_cnn"] = {lbl: res for lbl, res in scratch_res}

        md_lines.append("## 1. Train từ đầu trên tập con CIFAR-10 (10.000 ảnh, 150 epoch, 3 seeds)\n")
        md_lines.append("| Mô hình | Số tham số | Val Top-1 (%) | Test Top-1 (%) | Epoch dừng | Time/Epoch |")
        md_lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
        for lbl, res in scratch_res:
            md_lines.append(_format_scratch_row(lbl, res))
        md_lines.append("")

        plot_model_comparison(
            labels=[lbl.split("(")[0].strip() for lbl, _ in scratch_res],
            means=[res.get("test_acc_mean", 0.0) for _, res in scratch_res],
            stds=[res.get("test_acc_std", 0.0) for _, res in scratch_res],
            save_path="./outputs/figures/scratch_vit_vs_cnn.png",
            title="CIFAR-10 Subset (Scratch, 150 epochs): MiniViT vs ResNet-18",
            highlight_indices=[1],
        )

    # 2. Mục 2: Phá và đổi MiniViT (Patch 4 vs 8, No PosEmbed, CLS vs GAP)
    if args.suite in ("all", "ablation"):
        ablation_items = [
            ("MiniViT Baseline (patch=4, PosEmbed, CLS)", "configs/default.yaml"),
            ("Patch Size = 8 (16 patches)", "configs/p3_minivit_patch8.yaml"),
            ("Bỏ Position Embedding (use_pos_embed=False)", "configs/p3_minivit_no_pos.yaml"),
            ("Average Pooling / GAP (thay CLS token)", "configs/p3_minivit_gap.yaml"),
        ]
        abl_res = _run_configs(ablation_items, args, cache)
        all_results["minivit_ablation"] = {lbl: res for lbl, res in abl_res}

        md_lines.append("## 2. Phá và đổi (Ablation) trên MiniViT — Tập con CIFAR-10 (3 seeds)\n")
        md_lines.append("| Cấu hình | Số tham số | Val Top-1 (%) | Test Top-1 (%) | Epoch dừng | Time/Epoch |")
        md_lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
        for lbl, res in abl_res:
            md_lines.append(_format_scratch_row(lbl, res))
        md_lines.append("")

        plot_model_comparison(
            labels=[lbl.split("(")[0].strip() for lbl, _ in abl_res],
            means=[res.get("test_acc_mean", 0.0) for _, res in abl_res],
            stds=[res.get("test_acc_std", 0.0) for _, res in abl_res],
            save_path="./outputs/figures/minivit_ablation.png",
            title="MiniViT Ablation Study on CIFAR-10 Subset (Mean ± Std)",
            highlight_indices=[0],
        )

    # 3a. Mục 3 (100 ảnh/lớp): Pretrained ViT-B/16 (Full FT & Linear Probe) vs ResNet-50 trên CIFAR-100
    pretrained_plot_labels: List[str] = []
    pretrained_plot_means: List[float] = []

    if args.suite in ("all", "pretrained", "pretrained_100"):
        pt100_items = [
            ("ViT-B/16 Full Fine-tune (100/lớp)", "configs/p3_vit_b16_ft_100.yaml"),
            ("ViT-B/16 Linear Probe (100/lớp)", "configs/p3_vit_b16_lp_100.yaml"),
            ("ResNet-50 Full Fine-tune (100/lớp)", "configs/p3_resnet50_ft_100.yaml"),
        ]
        pt100_res = _run_configs(pt100_items, args, cache)
        all_results["pretrained_cifar100_100spc"] = {lbl: res for lbl, res in pt100_res}

        md_lines.append("## 3A. Pretrained trên tập con CIFAR-100 — 100 ảnh/lớp (ảnh 224×224, 1 seed)\n")
        md_lines.append("| Mô hình & Chế độ | Trainable / Total Params | Val Top-1 (%) | Test Top-1 (%) | Test Top-5 (%) | Epoch dừng | Time/Epoch |")
        md_lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
        for lbl, res in pt100_res:
            md_lines.append(_format_pretrained_row(lbl, res))
            pretrained_plot_labels.append(lbl)
            pretrained_plot_means.append(res.get("test_acc_mean", 0.0))
        md_lines.append("")

    # 3b. Mục 3 (10 ảnh/lớp): Pretrained ViT-B/16 (Full FT & Linear Probe) vs ResNet-50 trên CIFAR-100
    if args.suite in ("all", "pretrained", "pretrained_10"):
        pt10_items = [
            ("ViT-B/16 Full Fine-tune (10/lớp)", "configs/p3_vit_b16_ft_10.yaml"),
            ("ViT-B/16 Linear Probe (10/lớp)", "configs/p3_vit_b16_lp_10.yaml"),
            ("ResNet-50 Full Fine-tune (10/lớp)", "configs/p3_resnet50_ft_10.yaml"),
        ]
        pt10_res = _run_configs(pt10_items, args, cache)
        all_results["pretrained_cifar100_10spc"] = {lbl: res for lbl, res in pt10_res}

        md_lines.append("## 3B. Pretrained trên tập con CIFAR-100 — 10 ảnh/lớp (ảnh 224×224, 1 seed)\n")
        md_lines.append("| Mô hình & Chế độ | Trainable / Total Params | Val Top-1 (%) | Test Top-1 (%) | Test Top-5 (%) | Epoch dừng | Time/Epoch |")
        md_lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
        for lbl, res in pt10_res:
            md_lines.append(_format_pretrained_row(lbl, res))
            pretrained_plot_labels.append(lbl)
            pretrained_plot_means.append(res.get("test_acc_mean", 0.0))
        md_lines.append("")

    if pretrained_plot_labels:
        plot_model_comparison(
            labels=pretrained_plot_labels,
            means=pretrained_plot_means,
            save_path="./outputs/figures/pretrained_cifar100_comparison.png",
            title="CIFAR-100 Pretrained: ViT-B/16 (Full FT & Linear Probe) vs ResNet-50",
            highlight_indices=[0, 3] if len(pretrained_plot_labels) >= 6 else [0],
        )

    # 4. Mục 4: Attention Rollout của ViT-B/16 pretrained
    if args.suite in ("all", "rollout"):
        run_rollout_showcase(
            checkpoint_path=args.rollout_checkpoint,
            data_dir=args.data_dir or "./data/raw",
        )

    if all_results:
        save_json(all_results, "./outputs/results/p3_summary.json")
        Path("./outputs/results").mkdir(parents=True, exist_ok=True)
        summary_md_path = "./outputs/results/p3_summary.md"
        with open(summary_md_path, "w", encoding="utf-8") as f:
            f.write("\n".join(md_lines))
        print("\n" + "\n".join(md_lines))
        print(f"Đã lưu báo cáo tổng hợp tại: {summary_md_path} và ./outputs/results/p3_summary.json")


if __name__ == "__main__":
    main()
