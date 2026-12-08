import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torchvision import datasets, transforms
from tqdm.auto import tqdm

from author_repo.util.cutout import Cutout as AuthorCutout
from src.cutout import PaperCutout, cutout_cifar10_batch
from src.dataset import (
    CIFAR10_CLASSES,
    CIFAR10_MEAN,
    CIFAR10_STD,
    create_stratified_subset_indices,
)
from src.utils import get_mean_std, load_config, save_json, set_seed, summarize_seeds
from src.visualize import (
    plot_cutout_comparison_16,
    plot_cutout_lengths_demo,
    plot_p9_impl_comparison,
    plot_p9_length_ablation,
)

AUTHOR_CIFAR_MEAN: Tuple[float, float, float] = (
    125.3 / 255.0,
    123.0 / 255.0,
    113.9 / 255.0,
)
AUTHOR_CIFAR_STD: Tuple[float, float, float] = (
    63.0 / 255.0,
    62.1 / 255.0,
    66.7 / 255.0,
)

SELF_ABLATION_SPECS: List[Tuple[int, str, str]] = [
    (0, "Self-Coded (No Cutout, L=0)", "configs/p9_cutout_len0.yaml"),
    (8, "Self-Coded Cutout (L=8)", "configs/p9_cutout_len8.yaml"),
    (12, "Self-Coded Cutout (L=12)", "configs/p9_cutout_len12.yaml"),
    (16, "Self-Coded Cutout (L=16)", "configs/p9_cutout_len16.yaml"),
    (20, "Self-Coded Cutout (L=20)", "configs/p9_cutout_len20.yaml"),
]

# Số công bố trong DeVries & Taylor (2017), Table 1: ResNet-18 trên CIFAR-10 đầy đủ (50k train, 5 runs)
PAPER_RESULTS = {
    "no_cutout": {"test_err": 4.72, "test_acc": 95.28, "note": "Paper (50k full, 5 runs)"},
    "cutout_16": {"test_err": 3.99, "test_acc": 96.01, "note": "Paper (50k full, 5 runs, L=16)"},
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Chạy chuỗi thí nghiệm P9 — Tái hiện paper Cutout trên tập con CIFAR-10"
    )
    parser.add_argument(
        "--suite",
        type=str,
        default="all",
        choices=[
            "all",
            "verify_cutout",
            "author_repo",
            "compare_impl",
            "self_coded",
            "ablation",
            "report",
        ],
        help="Nhóm thí nghiệm cần chạy (mặc định: all)",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=None,
        help="Danh sách seeds (mặc định: 42 43 44)",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Ghi đè số epoch tối đa")
    parser.add_argument("--patience", type=int, default=None, help="Ghi đè patience Early Stopping")
    parser.add_argument("--batch_size", type=int, default=None, help="Ghi đè batch size")
    parser.add_argument("--data_dir", type=str, default=None, help="Thư mục dữ liệu CIFAR-10")
    parser.add_argument("--skip_sanity_check", action="store_true", help="Bỏ qua sanity check")
    parser.add_argument(
        "--parallel_2gpu",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Tự động ghép cặp chạy song song 2 GPU (tối ưu Kaggle 2×T4)",
    )
    parser.add_argument(
        "--skip_existing",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Bỏ qua các run đã có đủ kết quả hợp lệ",
    )
    parser.add_argument(
        "--heartbeat_sec",
        type=float,
        default=20.0,
        help="Chu kỳ (giây) in dòng tiến độ mới nhất khi chạy song song 2 GPU",
    )
    return parser.parse_args()


def _precache_cifar10(data_dir: str) -> None:
    """Tải sẵn CIFAR-10 một lần duy nhất trước khi mở nhiều tiến trình GPU song song."""
    os.makedirs(data_dir, exist_ok=True)
    datasets.CIFAR10(root=data_dir, train=True, download=True)
    datasets.CIFAR10(root=data_dir, train=False, download=True)


def _single_gpu_env(gpu_index: int = 0, force: bool = False) -> Dict[str, str]:
    env = os.environ.copy()
    if force or (torch.cuda.device_count() >= 2 and "CUDA_VISIBLE_DEVICES" not in env):
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_index)
    return env


def _read_last_log_line(log_path: Path, max_len: int = 120) -> str:
    if not log_path.exists():
        return "đang khởi tạo..."
    try:
        with open(log_path, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - 4096))
            chunk = f.read().decode("utf-8", errors="replace")
    except OSError:
        return "đang chạy..."
    lines = [ln.strip() for ln in chunk.replace("\r", "\n").splitlines() if ln.strip()]
    if not lines:
        return "đang khởi tạo..."
    last = lines[-1]
    return last if len(last) <= max_len else "..." + last[-(max_len - 3) :]


def _extract_test_result_line(log_path: Path) -> Optional[str]:
    if not log_path.exists():
        return None
    try:
        with open(log_path, "r", encoding="utf-8", errors="replace") as f:
            matches = [ln.strip() for ln in f if "[TEST RESULT]" in ln]
        return matches[-1] if matches else None
    except OSError:
        return None


def _terminate_procs(
    procs_list: List[Tuple[int, str, subprocess.Popen, Any, Path]],
) -> None:
    for _, _, proc, log_f, _ in procs_list:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        if log_f is not None and not log_f.closed:
            log_f.close()


def _run_commands(
    tasks: List[Tuple[str, str, List[str]]],
    parallel_2gpu: bool,
    heartbeat_sec: float = 20.0,
) -> None:
    if not tasks:
        return

    num_gpus = torch.cuda.device_count()
    use_parallel = bool(parallel_2gpu and num_gpus >= 2 and len(tasks) >= 2)

    if not use_parallel:
        for label, _, cmd in tqdm(tasks, desc="P9 Experiments", dynamic_ncols=True):
            tqdm.write(f"\n>>> Đang chạy: {label}")
            sys.stdout.flush()
            subprocess.run(cmd, env=_single_gpu_env(0, force=False), check=True)
        return

    log_dir = Path("outputs/console_logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    pbar = tqdm(total=len(tasks), desc="P9 Experiments (2-GPU)", dynamic_ncols=True)
    poll_interval = min(2.0, max(0.05, float(heartbeat_sec) / 2.0))

    try:
        for idx in range(0, len(tasks), 2):
            pair = tasks[idx : idx + 2]
            if len(pair) == 1:
                label, _, cmd = pair[0]
                tqdm.write(f"\n>>> [GPU 0] Đang chạy: {label}")
                sys.stdout.flush()
                subprocess.run(cmd, env=_single_gpu_env(0, force=False), check=True)
                pbar.update(1)
                continue

            procs: List[Tuple[int, str, subprocess.Popen, Any, Path]] = []
            try:
                for gpu_slot, (label, slug, cmd) in enumerate(pair):
                    env = _single_gpu_env(gpu_slot, force=True)
                    log_path = log_dir / f"{slug}.log"
                    log_f = open(log_path, "w", encoding="utf-8")
                    proc = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT)
                    procs.append((gpu_slot, label, proc, log_f, log_path))
                    tqdm.write(f"  [GPU {gpu_slot}] Khởi chạy: {label} -> {log_path}")
                sys.stdout.flush()

                finished: set = set()
                t_pair = time.perf_counter()
                last_hb = t_pair

                while len(finished) < len(procs):
                    for pos, (gpu_slot, label, proc, log_f, log_path) in enumerate(procs):
                        if pos in finished:
                            continue
                        ret = proc.poll()
                        if ret is not None:
                            if not log_f.closed:
                                log_f.close()
                            if ret != 0:
                                _terminate_procs(procs)
                                with open(log_path, "r", encoding="utf-8", errors="replace") as f:
                                    tail = "".join(f.readlines()[-40:])
                                raise RuntimeError(
                                    f"Thí nghiệm '{label}' thất bại (exit={ret}):\n{tail}"
                                )
                            finished.add(pos)
                            elapsed_min = (time.perf_counter() - t_pair) / 60.0
                            tqdm.write(f"  [Xong sau {elapsed_min:.1f}m] [GPU {gpu_slot}] {label}")
                            test_line = _extract_test_result_line(log_path)
                            if test_line:
                                tqdm.write(f"    {test_line}")
                            sys.stdout.flush()
                            pbar.update(1)

                    if len(finished) == len(procs):
                        break

                    now = time.perf_counter()
                    if (now - last_hb) >= heartbeat_sec:
                        elapsed_min = (now - t_pair) / 60.0
                        for pos, (gpu_slot, label, _, _, log_path) in enumerate(procs):
                            if pos not in finished:
                                tqdm.write(
                                    f"  [Tiến độ {elapsed_min:.1f}m | GPU {gpu_slot} | {label}] "
                                    f"{_read_last_log_line(log_path)}"
                                )
                        sys.stdout.flush()
                        last_hb = now

                    time.sleep(poll_interval)
            finally:
                _terminate_procs(procs)
    finally:
        pbar.close()


def run_verify_cutout(
    data_dir: str = "./data/raw",
    subset_seed: int = 42,
    length: int = 16,
) -> Dict[str, Any]:
    """
    Bước 3 của P9:
    1. Lấy 16 ảnh mẫu cố định từ tập con CIFAR-10 (bao phủ đủ cả 10 lớp).
    2. Vẽ lưới 16 ảnh sau Cutout của bản Repo Tác giả và bản Tự Code cạnh nhau để đối chiếu bằng mắt.
    3. Kiểm chứng sai số số học tuyệt đối = 0.0 khi dùng chung tâm (cy, cx) và kiểm tra batch GPU Cutout.
    4. Vẽ minh họa các kích thước ô vuông (0, 8, 12, 16, 20) trên 4 ảnh.
    """
    set_seed(42)
    _precache_cifar10(data_dir)
    raw_train = datasets.CIFAR10(root=data_dir, train=True, download=False)
    train_indices, _ = create_stratified_subset_indices(
        targets=raw_train.targets,
        samples_per_class=1000,
        val_ratio=0.1,
        subset_seed=subset_seed,
        num_classes=len(CIFAR10_CLASSES),
    )

    # Chọn 16 ảnh phủ đủ cả 10 lớp (1 ảnh/lớp đầu tiên + 6 ảnh kế tiếp)
    chosen_indices: List[int] = []
    seen_classes: set = set()
    for ds_idx in train_indices:
        cls_id = int(raw_train.targets[ds_idx])
        if cls_id not in seen_classes:
            seen_classes.add(cls_id)
            chosen_indices.append(ds_idx)
        if len(seen_classes) == len(CIFAR10_CLASSES):
            break
    for ds_idx in train_indices:
        if ds_idx not in chosen_indices:
            chosen_indices.append(ds_idx)
        if len(chosen_indices) >= 16:
            break

    author_norm = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize(AUTHOR_CIFAR_MEAN, AUTHOR_CIFAR_STD)]
    )
    self_norm = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD)]
    )

    author_cutout = AuthorCutout(n_holes=1, length=length)
    self_cutout = PaperCutout(length=length, n_holes=1)

    author_imgs = []
    self_imgs = []
    self_raw_tensors = []
    labels = []

    from PIL import Image

    for i, ds_idx in enumerate(chosen_indices):
        pil_img = Image.fromarray(raw_train.data[ds_idx])
        lbl = int(raw_train.targets[ds_idx])
        labels.append(lbl)

        a_tensor = author_norm(pil_img)
        s_tensor = self_norm(pil_img)
        self_raw_tensors.append(s_tensor)

        # Kiểm tra trực quan với vị trí ngẫu nhiên (cùng seed độc lập cho mỗi bản)
        np.random.seed(1000 + i)
        author_imgs.append(author_cutout(a_tensor.clone()))

        torch.manual_seed(2000 + i)
        self_imgs.append(self_cutout(s_tensor.clone()))

    author_batch = torch.stack(author_imgs, dim=0)
    self_batch = torch.stack(self_imgs, dim=0)
    self_raw_batch = torch.stack(self_raw_tensors, dim=0)

    vis_path = "outputs/figures/p9_cutout_visual_check_16.png"
    plot_cutout_comparison_16(
        author_images=author_batch,
        self_images=self_batch,
        labels=labels,
        class_names=CIFAR10_CLASSES,
        save_path=vis_path,
        author_mean=AUTHOR_CIFAR_MEAN,
        author_std=AUTHOR_CIFAR_STD,
        self_mean=CIFAR10_MEAN,
        self_std=CIFAR10_STD,
        length=length,
    )

    demo_path = "outputs/figures/p9_cutout_lengths_demo.png"
    plot_cutout_lengths_demo(
        images=self_raw_batch[:4],
        labels=labels[:4],
        class_names=CIFAR10_CLASSES,
        lengths=(0, 8, 12, 16, 20),
        save_path=demo_path,
        mean=CIFAR10_MEAN,
        std=CIFAR10_STD,
    )

    # Đối chiếu toán học từng pixel khi ép cùng tâm (cy, cx) và cùng tensor đầu vào
    max_abs_diff = 0.0
    for i in range(16):
        state = np.random.get_state()
        np.random.seed(5000 + i)
        cy = int(np.random.randint(32))
        cx = int(np.random.randint(32))
        np.random.seed(5000 + i)
        a_out = author_cutout(self_raw_tensors[i].clone())
        np.random.set_state(state)

        s_out = self_cutout(self_raw_tensors[i].clone(), centers=[(cy, cx)])
        diff = float((a_out - s_out).abs().max().item())
        max_abs_diff = max(max_abs_diff, diff)

    # Kiểm tra hàm vectorized batch GPU/CPU
    batch_zero_fractions: Dict[str, float] = {}
    for l_val in [0, 8, 12, 16, 20]:
        out_b = cutout_cifar10_batch(self_raw_batch, length=l_val, n_holes=1)
        zero_px = float((out_b.abs().sum(dim=1) == 0.0).float().mean().item() * 100.0)
        batch_zero_fractions[f"L={l_val}"] = round(zero_px, 2)

    report = {
        "length": length,
        "num_samples_visualized": len(chosen_indices),
        "paired_center_max_abs_diff": max_abs_diff,
        "exact_match": bool(max_abs_diff == 0.0),
        "batch_zero_pixel_pct": batch_zero_fractions,
        "visual_check_figure": vis_path,
        "lengths_demo_figure": demo_path,
    }
    save_json(report, "outputs/results/p9_cutout_verification.json")
    print(
        f"[Verify Cutout] Paired max_abs_diff={max_abs_diff:.6f} (exact={report['exact_match']}) | "
        f"Đã lưu hình kiểm tra 16 ảnh tại: {vis_path}"
    )
    return report


def _aggregate_author_runs(
    tag: str,
    label: str,
    run_ids: List[str],
    author_out_dir: Path,
    result_dir: Path,
) -> Optional[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for rid in run_ids:
        p = author_out_dir / f"{rid}_result.json"
        if not p.exists():
            return None
        with open(p, "r", encoding="utf-8") as f:
            records.append(json.load(f))

    val_accs = [float(r["best_val_acc"]) for r in records]
    test_accs = [float(r["test_acc"]) for r in records]
    test_errs = [float(r["test_err"]) for r in records]
    epoch_times = [float(r["avg_epoch_time_sec"]) for r in records]

    val_m, val_s = get_mean_std(val_accs)
    acc_m, acc_s = get_mean_std(test_accs)
    err_m, err_s = get_mean_std(test_errs)
    t_m, t_s = get_mean_std(epoch_times)

    summary: Dict[str, Any] = {
        "project_name": tag,
        "label": label,
        "num_parameters": int(records[0]["num_parameters"]),
        "cutout": bool(records[0]["cutout"]),
        "length": int(records[0]["length"]),
        "seeds": [int(r["seed"]) for r in records],
        "val_acc_mean": val_m,
        "val_acc_std": val_s,
        "val_acc_str": summarize_seeds(val_accs, decimals=2),
        "test_acc_mean": acc_m,
        "test_acc_std": acc_s,
        "test_acc_str": summarize_seeds(test_accs, decimals=2),
        "test_err_mean": err_m,
        "test_err_std": err_s,
        "test_err_str": summarize_seeds(test_errs, decimals=2),
        "stopped_epochs": [int(r["stopped_epoch"]) for r in records],
        "best_epochs": [int(r["best_epoch"]) for r in records],
        "epoch_time_mean_sec": t_m,
        "epoch_time_std_sec": t_s,
        "per_seed": records,
    }
    save_json(summary, str(result_dir / f"{tag}.json"))
    return summary


def run_author_repo_suite(args, seeds: List[int], data_dir: str) -> None:
    author_out_dir = Path("outputs/author_repo")
    result_dir = Path("outputs/results")
    author_out_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)

    _precache_cifar10(data_dir)

    variants = [
        ("author_no_cutout", "Author Repo (No Cutout)", False, 0),
        ("author_cutout_len16", "Author Repo Cutout (L=16)", True, 16),
    ]

    tasks: List[Tuple[str, str, List[str]]] = []
    variant_run_ids: Dict[str, Tuple[str, List[str]]] = {}

    for tag, label, use_cutout, length in variants:
        rids: List[str] = []
        for s in seeds:
            cut_str = f"cutout{length}" if use_cutout else "nocutout"
            run_id = f"cifar10_resnet18_aug_{cut_str}_seed{s}"
            rids.append(run_id)
            res_json = author_out_dir / f"{run_id}_result.json"
            if args.skip_existing and res_json.exists():
                print(f"[Skip] {label} seed={s} đã có tại {res_json}", flush=True)
                continue

            cmd = [
                sys.executable,
                "-u",
                "author_repo/train.py",
                "--dataset",
                "cifar10",
                "--model",
                "resnet18",
                "--data_augmentation",
                "--seed",
                str(s),
                "--data_dir",
                data_dir,
                "--output_dir",
                str(author_out_dir),
                "--run_id",
                run_id,
            ]
            if use_cutout:
                cmd.extend(["--cutout", "--length", str(length)])
            if args.epochs is not None:
                cmd.extend(["--epochs", str(args.epochs)])
            if args.patience is not None:
                cmd.extend(["--patience", str(args.patience)])
            if args.batch_size is not None:
                cmd.extend(["--batch_size", str(args.batch_size)])

            tasks.append((f"{label} (seed={s})", run_id, cmd))
        variant_run_ids[tag] = (label, rids)

    _run_commands(
        tasks,
        parallel_2gpu=bool(args.parallel_2gpu),
        heartbeat_sec=float(args.heartbeat_sec),
    )

    for tag, (label, rids) in variant_run_ids.items():
        summary = _aggregate_author_runs(tag, label, rids, author_out_dir, result_dir)
        if summary is not None:
            print(
                f"[Author Summary] {label}: Test Acc = {summary['test_acc_str']}% | "
                f"Test Error = {summary['test_err_str']}%"
            )


def _is_main_completed(
    cfg_path: str,
    expected_seeds: Sequence[int],
    res_dir: Path,
    ckpt_root: Path,
) -> bool:
    cfg = load_config(cfg_path)
    proj_name = str(cfg["project_name"])
    sum_path = res_dir / f"{proj_name}.json"
    if not sum_path.exists():
        return False
    try:
        with open(sum_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return False
    if list(data.get("seeds", [])) != list(expected_seeds):
        return False
    if "test_acc_mean" not in data or "test_err_mean" not in data:
        return False
    # Chỉ bắt buộc checkpoint .pt cho 2 model dùng trong inference.py (len0 và len16)
    if proj_name in ("p9_cutout_len0", "p9_cutout_len16"):
        return (ckpt_root / proj_name / "best_model.pt").exists()
    return True


def run_self_coded_suite(
    args,
    specs: List[Tuple[int, str, str]],
    seeds: List[int],
    data_dir: str,
) -> None:
    res_dir = Path("outputs/results")
    ckpt_root = Path("outputs/checkpoints")
    _precache_cifar10(data_dir)

    tasks: List[Tuple[str, str, List[str]]] = []
    for _, label, cfg_path in specs:
        if args.skip_existing and _is_main_completed(cfg_path, seeds, res_dir, ckpt_root):
            print(f"[Skip] {label} ({cfg_path}) đã hoàn tất trước đó", flush=True)
            continue

        cmd = [
            sys.executable,
            "-u",
            "main.py",
            "--config",
            cfg_path,
            "--data_dir",
            data_dir,
            "--seeds",
            *[str(s) for s in seeds],
        ]
        if args.epochs is not None:
            cmd.extend(["--epochs", str(args.epochs)])
        if args.patience is not None:
            cmd.extend(["--patience", str(args.patience)])
        if args.batch_size is not None:
            cmd.extend(["--batch_size", str(args.batch_size)])
        if args.skip_sanity_check:
            cmd.append("--skip_sanity_check")

        slug = Path(cfg_path).stem
        tasks.append((label, slug, cmd))

    _run_commands(
        tasks,
        parallel_2gpu=bool(args.parallel_2gpu),
        heartbeat_sec=float(args.heartbeat_sec),
    )


def _load_json_if_exists(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_p9_report(
    res_dir: Path = Path("outputs/results"),
    fig_dir: Path = Path("outputs/figures"),
) -> None:
    res_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    author_no = _load_json_if_exists(res_dir / "author_no_cutout.json")
    author_c16 = _load_json_if_exists(res_dir / "author_cutout_len16.json")
    self_len0 = _load_json_if_exists(res_dir / "p9_cutout_len0.json")
    self_len16 = _load_json_if_exists(res_dir / "p9_cutout_len16.json")

    impl_rows: List[Dict[str, Any]] = []
    for label, data in [
        ("Author Repo (No Cutout)", author_no),
        ("Author Repo (Cutout L=16)", author_c16),
        ("Self-Coded (No Cutout)", self_len0),
        ("Self-Coded (Cutout L=16)", self_len16),
    ]:
        if data is None or "test_acc_mean" not in data:
            continue
        impl_rows.append(
            {
                "label": label,
                "num_parameters": int(data["num_parameters"]),
                "val_acc_str": data["val_acc_str"],
                "test_acc_mean": float(data["test_acc_mean"]),
                "test_acc_std": float(data["test_acc_std"]),
                "test_acc_str": data["test_acc_str"],
                "test_err_mean": float(data["test_err_mean"]),
                "test_err_std": float(data["test_err_std"]),
                "test_err_str": data["test_err_str"],
                "stopped_epochs": data["stopped_epochs"],
                "epoch_time_mean_sec": float(data["epoch_time_mean_sec"]),
            }
        )

    if impl_rows:
        plot_p9_impl_comparison(impl_rows, str(fig_dir / "p9_impl_comparison.png"))

    ablation_rows: List[Dict[str, Any]] = []
    for length, label, cfg_path in SELF_ABLATION_SPECS:
        stem = Path(cfg_path).stem
        data = _load_json_if_exists(res_dir / f"{stem}.json")
        if data is None or "test_acc_mean" not in data:
            continue
        ablation_rows.append(
            {
                "length": length,
                "area_pct": round((length * length) / 1024.0 * 100.0, 2),
                "label": label,
                "val_acc_str": data["val_acc_str"],
                "test_acc_mean": float(data["test_acc_mean"]),
                "test_acc_std": float(data["test_acc_std"]),
                "test_acc_str": data["test_acc_str"],
                "test_err_mean": float(data["test_err_mean"]),
                "test_err_std": float(data["test_err_std"]),
                "test_err_str": data["test_err_str"],
                "stopped_epochs": data["stopped_epochs"],
                "epoch_time_mean_sec": float(data["epoch_time_mean_sec"]),
            }
        )

    if ablation_rows:
        plot_p9_length_ablation(
            lengths=[r["length"] for r in ablation_rows],
            acc_means=[r["test_acc_mean"] for r in ablation_rows],
            acc_stds=[r["test_acc_std"] for r in ablation_rows],
            err_means=[r["test_err_mean"] for r in ablation_rows],
            err_stds=[r["test_err_std"] for r in ablation_rows],
            save_path=str(fig_dir / "p9_ablation_length.png"),
        )

    md_lines: List[str] = [
        "# Tổng hợp Kết quả P9 — Tái hiện Paper Cutout (DeVries & Taylor, 2017)\n",
        "## Bảng 1: So sánh Paper vs Repo tác giả vs Bản tự code (ResNet-18, CIFAR-10)\n",
        "| Nguồn / Phiên bản | Dữ liệu & Seeds | Test Accuracy (%) ↑ | Test Error (%) ↓ | Val Acc (%) | Stopped Epochs | Time/Epoch |",
        "| --- | --- | ---: | ---: | ---: | --- | ---: |",
        f"| Paper (No Cutout) | 50k full (5 runs) | {PAPER_RESULTS['no_cutout']['test_acc']:.2f} | {PAPER_RESULTS['no_cutout']['test_err']:.2f} | — | 200 | — |",
        f"| Paper (Cutout L=16) | 50k full (5 runs) | {PAPER_RESULTS['cutout_16']['test_acc']:.2f} | {PAPER_RESULTS['cutout_16']['test_err']:.2f} | — | 200 | — |",
    ]
    for r in impl_rows:
        stopped = ", ".join(str(e) for e in r["stopped_epochs"])
        md_lines.append(
            f"| {r['label']} | 10k P2 subset (3 seeds) | {r['test_acc_str']} | "
            f"{r['test_err_str']} | {r['val_acc_str']} | [{stopped}] | {r['epoch_time_mean_sec']:.2f}s |"
        )
    md_lines.append("")

    # Nhận xét chênh lệch tự động
    if author_c16 and self_len16:
        diff_c16 = abs(float(author_c16["test_acc_mean"]) - float(self_len16["test_acc_mean"]))
        noise_bound = max(float(author_c16["test_acc_std"]), float(self_len16["test_acc_std"]))
        within = diff_c16 <= max(noise_bound, 0.5)
        md_lines.append(
            f"- **Đối chiếu Author vs Self-Coded (Cutout L=16):** "
            f"|Δ Test Acc| = `{diff_c16:.2f}%`, max(std) = `{noise_bound:.2f}%` "
            f"({'nằm trong mức nhiễu giữa các seed' if within else 'cần kiểm tra thêm chênh lệch'})."
        )
    if self_len0 and self_len16:
        gain_self = float(self_len16["test_acc_mean"]) - float(self_len0["test_acc_mean"])
        md_lines.append(
            f"- **Tác động của Cutout L=16 (Bản tự code):** Δ Test Acc = `{gain_self:+.2f}%` "
            f"(Δ Test Error = `{-gain_self:+.2f}%`)."
        )
    if author_no and author_c16:
        gain_auth = float(author_c16["test_acc_mean"]) - float(author_no["test_acc_mean"])
        md_lines.append(
            f"- **Tác động của Cutout L=16 (Repo tác giả):** Δ Test Acc = `{gain_auth:+.2f}%` "
            f"(Δ Test Error = `{-gain_auth:+.2f}%`)."
        )
    md_lines.append("")

    if ablation_rows:
        md_lines.extend(
            [
                "## Bảng 2: Ablation Kích Thước Ô Vuông Cutout (0, 8, 12, 16, 20 px — 3 Seeds)\n",
                "| Cạnh ô vuông (px) | Diện tích che tối đa | Val Acc (%) | Test Accuracy (%) ↑ | Test Error (%) ↓ | Stopped Epochs | Time/Epoch |",
                "| ---: | ---: | ---: | ---: | ---: | --- | ---: |",
            ]
        )
        for r in ablation_rows:
            stopped = ", ".join(str(e) for e in r["stopped_epochs"])
            md_lines.append(
                f"| {r['length']} | {r['area_pct']:.2f}% | {r['val_acc_str']} | "
                f"{r['test_acc_str']} | {r['test_err_str']} | [{stopped}] | {r['epoch_time_mean_sec']:.2f}s |"
            )
        best_row = max(ablation_rows, key=lambda x: x["test_acc_mean"])
        md_lines.append(
            f"\n- **Kích thước tốt nhất trên tập con P2:** `L = {best_row['length']} px` "
            f"(Test Acc = `{best_row['test_acc_str']}%`, Test Error = `{best_row['test_err_str']}%`).\n"
        )

    md_text = "\n".join(md_lines)
    with open(res_dir / "p9_summary.md", "w", encoding="utf-8") as f:
        f.write(md_text)

    save_json(
        {
            "paper_reference": PAPER_RESULTS,
            "implementation_comparison": impl_rows,
            "length_ablation": ablation_rows,
        },
        str(res_dir / "p9_summary.json"),
    )
    print("\n" + md_text)


def main() -> None:
    args = parse_args()
    default_cfg = load_config("configs/default.yaml")
    seeds = list(args.seeds) if args.seeds is not None else list(default_cfg["train"]["seeds"])
    data_dir = args.data_dir if args.data_dir is not None else str(default_cfg["data"]["data_dir"])

    if args.suite in ("all", "verify_cutout"):
        run_verify_cutout(data_dir=data_dir, subset_seed=int(default_cfg["data"]["subset_seed"]))
        if args.suite == "verify_cutout":
            return

    if args.suite in ("all", "author_repo", "compare_impl"):
        run_author_repo_suite(args, seeds=seeds, data_dir=data_dir)
        if args.suite == "author_repo":
            build_p9_report()
            return

    if args.suite in ("compare_impl", "self_coded"):
        pair_specs = [s for s in SELF_ABLATION_SPECS if s[0] in (0, 16)]
        run_self_coded_suite(args, pair_specs, seeds=seeds, data_dir=data_dir)

    if args.suite in ("all", "ablation"):
        run_self_coded_suite(args, SELF_ABLATION_SPECS, seeds=seeds, data_dir=data_dir)

    if args.suite in ("all", "compare_impl", "self_coded", "ablation", "report"):
        build_p9_report()


if __name__ == "__main__":
    main()
