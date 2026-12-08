"""
Khôi phục đúng các file JSON kết quả cho các lần chạy P9 đã hoàn tất đủ 3 seed trên Colab
(Author Repo No-Cutout, Author Repo Cutout L=16, Self-Coded L=8, Self-Coded L=12),
giúp `--skip_existing` trong `run_experiments.py` bỏ qua 12 run đã xong mà không phải train lại.

Lưu ý: Script cố ý KHÔNG khôi phục `p9_cutout_len0.json`, `p9_cutout_len16.json`,
và `p9_cutout_len20.json` để khi chạy `--suite ablation`, hệ thống sẽ chạy thật:
- `p9_cutout_len0` và `p9_cutout_len16`: tạo checkpoint `best_model.pt` thật cho `inference.py`.
- `p9_cutout_len20`: chạy đủ 3 seed (trước đó bị ngắt tại seed 43 epoch 26).
"""

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List


NUM_PARAMETERS = 11173962
SEEDS = [42, 43, 44]


def _mean_std(vals: List[float]) -> tuple[float, float]:
    n = len(vals)
    mean = sum(vals) / n
    var = sum((v - mean) ** 2 for v in vals) / n
    return mean, math.sqrt(var)


def _fmt_mean_std(vals: List[float], decimals: int = 2) -> str:
    m, s = _mean_std(vals)
    return f"{m:.{decimals}f} ± {s:.{decimals}f}"


def _write_json(path: Path, data: Dict[str, Any], force: bool = False) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not force:
        return "skipped"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return "written"


def _build_author_seed_record(
    run_id: str,
    seed: int,
    cutout: bool,
    length: int,
    best_epoch: int,
    stopped_epoch: int,
    best_val_acc: float,
    test_acc: float,
    test_err: float,
    avg_epoch_time_sec: float,
    out_dir: Path,
) -> Dict[str, Any]:
    return {
        "run_id": run_id,
        "dataset": "cifar10",
        "model": "resnet18",
        "num_parameters": NUM_PARAMETERS,
        "seed": seed,
        "subset_seed": 42,
        "samples_per_class": 1000,
        "val_ratio": 0.1,
        "data_augmentation": True,
        "cutout": cutout,
        "n_holes": 1,
        "length": length,
        "patience": 15,
        "best_epoch": best_epoch,
        "stopped_epoch": stopped_epoch,
        "best_val_acc": best_val_acc,
        "best_val_loss": None,
        "test_acc": test_acc,
        "test_err": test_err,
        "test_loss": None,
        "avg_epoch_time_sec": avg_epoch_time_sec,
        "checkpoint_path": str(out_dir / f"{run_id}_best.pt"),
        "csv_path": str(out_dir / f"{run_id}.csv"),
        "restored_from_colab_log": True,
    }


def _build_author_summary(
    tag: str,
    label: str,
    cutout: bool,
    length: int,
    records: List[Dict[str, Any]],
) -> Dict[str, Any]:
    val_accs = [float(r["best_val_acc"]) for r in records]
    test_accs = [float(r["test_acc"]) for r in records]
    test_errs = [float(r["test_err"]) for r in records]
    epoch_times = [float(r["avg_epoch_time_sec"]) for r in records]

    val_m, val_s = _mean_std(val_accs)
    acc_m, acc_s = _mean_std(test_accs)
    err_m, err_s = _mean_std(test_errs)
    t_m, t_s = _mean_std(epoch_times)

    return {
        "project_name": tag,
        "label": label,
        "num_parameters": NUM_PARAMETERS,
        "cutout": cutout,
        "length": length,
        "seeds": [int(r["seed"]) for r in records],
        "val_acc_mean": val_m,
        "val_acc_std": val_s,
        "val_acc_str": _fmt_mean_std(val_accs),
        "test_acc_mean": acc_m,
        "test_acc_std": acc_s,
        "test_acc_str": _fmt_mean_std(test_accs),
        "test_err_mean": err_m,
        "test_err_std": err_s,
        "test_err_str": _fmt_mean_std(test_errs),
        "stopped_epochs": [int(r["stopped_epoch"]) for r in records],
        "best_epochs": [int(r["best_epoch"]) for r in records],
        "epoch_time_mean_sec": t_m,
        "epoch_time_std_sec": t_s,
        "per_seed": records,
        "restored_from_colab_log": True,
    }


def _build_self_coded_summary(
    project_name: str,
    length: int,
    epoch_time_mean_sec: float,
    epoch_time_std_sec: float,
    peak_vram_mean_mb: float,
    peak_vram_std_mb: float,
    per_class_test_acc: Dict[str, str],
    seed_specs: List[Dict[str, Any]],
) -> Dict[str, Any]:
    val_accs = [float(s["best_val_acc"]) for s in seed_specs]
    test_accs = [float(s["test_acc"]) for s in seed_specs]
    test_errs = [float(s["test_err"]) for s in seed_specs]

    val_m, val_s = _mean_std(val_accs)
    acc_m, acc_s = _mean_std(test_accs)
    err_m, err_s = _mean_std(test_errs)

    best_seed_entry = max(seed_specs, key=lambda x: x["best_val_acc"])

    return {
        "project_name": project_name,
        "config": {
            "project_name": project_name,
            "data": {
                "data_dir": "./data/raw",
                "samples_per_class": 1000,
                "subset_seed": 42,
                "val_ratio": 0.1,
                "batch_size": 128,
                "num_classes": 10,
                "use_augmentation": True,
                "cutout_length": length,
                "cutout_holes": 1,
                "num_workers": 0,
            },
            "model": {"name": "resnet18", "use_bn": True, "use_residual": True},
            "train": {
                "seeds": SEEDS,
                "epochs": 200,
                "patience": 15,
                "use_amp": False,
                "optimizer": {
                    "name": "sgd",
                    "lr": 0.1,
                    "momentum": 0.9,
                    "weight_decay": 0.0005,
                    "nesterov": True,
                },
                "scheduler": {
                    "name": "multistep",
                    "milestones": [60, 120, 160],
                    "gamma": 0.2,
                },
            },
        },
        "device": "cuda",
        "num_parameters": NUM_PARAMETERS,
        "seeds": SEEDS,
        "val_acc_mean": val_m,
        "val_acc_std": val_s,
        "val_acc_str": _fmt_mean_std(val_accs),
        "val_loss_mean": None,
        "epoch_time_mean_sec": epoch_time_mean_sec,
        "epoch_time_std_sec": epoch_time_std_sec,
        "peak_vram_mean_mb": peak_vram_mean_mb,
        "peak_vram_std_mb": peak_vram_std_mb,
        "stopped_epochs": [int(s["stopped_epoch"]) for s in seed_specs],
        "best_epochs": [int(s["best_epoch"]) for s in seed_specs],
        "best_seed": int(best_seed_entry["seed"]),
        "best_checkpoint": None,
        "per_seed": seed_specs,
        "test_acc_mean": acc_m,
        "test_acc_std": acc_s,
        "test_acc_str": _fmt_mean_std(test_accs),
        "test_err_mean": err_m,
        "test_err_std": err_s,
        "test_err_str": _fmt_mean_std(test_errs),
        "per_class_test_acc": per_class_test_acc,
        "restored_from_colab_log": True,
    }


def restore_all(output_root: Path = Path("outputs"), force: bool = False) -> Dict[str, str]:
    author_dir = output_root / "author_repo"
    results_dir = output_root / "results"
    status_map: Dict[str, str] = {}

    # 1. Author Repo (No Cutout) — số liệu thật trích nguyên văn từ Colab Cell 8
    author_no_records = [
        _build_author_seed_record(
            run_id="cifar10_resnet18_aug_nocutout_seed42",
            seed=42,
            cutout=False,
            length=0,
            best_epoch=80,
            stopped_epoch=95,
            best_val_acc=84.70,
            test_acc=81.81,
            test_err=18.19,
            avg_epoch_time_sec=7.13,
            out_dir=author_dir,
        ),
        _build_author_seed_record(
            run_id="cifar10_resnet18_aug_nocutout_seed43",
            seed=43,
            cutout=False,
            length=0,
            best_epoch=71,
            stopped_epoch=86,
            best_val_acc=85.90,
            test_acc=84.17,
            test_err=15.83,
            avg_epoch_time_sec=7.13,
            out_dir=author_dir,
        ),
        _build_author_seed_record(
            run_id="cifar10_resnet18_aug_nocutout_seed44",
            seed=44,
            cutout=False,
            length=0,
            best_epoch=71,
            stopped_epoch=86,
            best_val_acc=83.50,
            test_acc=83.07,
            test_err=16.93,
            avg_epoch_time_sec=7.13,
            out_dir=author_dir,
        ),
    ]
    for rec in author_no_records:
        p = author_dir / f"{rec['run_id']}_result.json"
        status_map[str(p)] = _write_json(p, rec, force=force)

    author_no_sum = _build_author_summary(
        tag="author_no_cutout",
        label="Author Repo (No Cutout)",
        cutout=False,
        length=0,
        records=author_no_records,
    )
    p_no_sum = results_dir / "author_no_cutout.json"
    status_map[str(p_no_sum)] = _write_json(p_no_sum, author_no_sum, force=force)

    # 2. Author Repo (Cutout L=16) — số liệu thật trích nguyên văn từ Colab Cell 8
    author_c16_records = [
        _build_author_seed_record(
            run_id="cifar10_resnet18_aug_cutout16_seed42",
            seed=42,
            cutout=True,
            length=16,
            best_epoch=70,
            stopped_epoch=85,
            best_val_acc=85.40,
            test_acc=83.37,
            test_err=16.63,
            avg_epoch_time_sec=7.25,
            out_dir=author_dir,
        ),
        _build_author_seed_record(
            run_id="cifar10_resnet18_aug_cutout16_seed43",
            seed=43,
            cutout=True,
            length=16,
            best_epoch=64,
            stopped_epoch=79,
            best_val_acc=86.10,
            test_acc=84.24,
            test_err=15.76,
            avg_epoch_time_sec=7.25,
            out_dir=author_dir,
        ),
        _build_author_seed_record(
            run_id="cifar10_resnet18_aug_cutout16_seed44",
            seed=44,
            cutout=True,
            length=16,
            best_epoch=77,
            stopped_epoch=92,
            best_val_acc=86.70,
            test_acc=84.50,
            test_err=15.50,
            avg_epoch_time_sec=7.25,
            out_dir=author_dir,
        ),
    ]
    for rec in author_c16_records:
        p = author_dir / f"{rec['run_id']}_result.json"
        status_map[str(p)] = _write_json(p, rec, force=force)

    author_c16_sum = _build_author_summary(
        tag="author_cutout_len16",
        label="Author Repo Cutout (L=16)",
        cutout=True,
        length=16,
        records=author_c16_records,
    )
    p_c16_sum = results_dir / "author_cutout_len16.json"
    status_map[str(p_c16_sum)] = _write_json(p_c16_sum, author_c16_sum, force=force)

    # 3. Self-Coded Cutout L=8 — số liệu thật trích nguyên văn từ Colab Cell 11
    len8_sum = _build_self_coded_summary(
        project_name="p9_cutout_len8",
        length=8,
        epoch_time_mean_sec=7.03,
        epoch_time_std_sec=0.02,
        peak_vram_mean_mb=1720.7,
        peak_vram_std_mb=1370.4,
        per_class_test_acc={
            "airplane": "84.97 ± 1.09",
            "automobile": "93.53 ± 0.76",
            "bird": "78.50 ± 1.18",
            "cat": "68.00 ± 3.83",
            "deer": "83.30 ± 1.39",
            "dog": "78.40 ± 1.98",
            "frog": "89.07 ± 2.04",
            "horse": "86.77 ± 1.72",
            "ship": "91.17 ± 1.47",
            "truck": "90.63 ± 1.82",
        },
        seed_specs=[
            {
                "seed": 42,
                "best_val_acc": 85.00,
                "best_val_loss": None,
                "best_epoch": 63,
                "stopped_epoch": 78,
                "diverged": False,
                "avg_epoch_time_sec": 7.03,
                "peak_vram_mb": 1720.7,
                "test_acc": 84.98,
                "test_err": 15.02,
                "test_loss": 0.5224,
            },
            {
                "seed": 43,
                "best_val_acc": 86.10,
                "best_val_loss": None,
                "best_epoch": 65,
                "stopped_epoch": 80,
                "diverged": False,
                "avg_epoch_time_sec": 7.03,
                "peak_vram_mb": 1720.7,
                "test_acc": 84.57,
                "test_err": 15.43,
                "test_loss": 0.5560,
            },
            {
                "seed": 44,
                "best_val_acc": 85.00,
                "best_val_loss": None,
                "best_epoch": 95,
                "stopped_epoch": 110,
                "diverged": False,
                "avg_epoch_time_sec": 7.03,
                "peak_vram_mb": 1720.7,
                "test_acc": 83.75,
                "test_err": 16.25,
                "test_loss": 0.6906,
            },
        ],
    )
    p_len8 = results_dir / "p9_cutout_len8.json"
    status_map[str(p_len8)] = _write_json(p_len8, len8_sum, force=force)

    # 4. Self-Coded Cutout L=12 — số liệu thật trích nguyên văn từ Colab Cell 11
    len12_sum = _build_self_coded_summary(
        project_name="p9_cutout_len12",
        length=12,
        epoch_time_mean_sec=7.01,
        epoch_time_std_sec=0.01,
        peak_vram_mean_mb=1720.0,
        peak_vram_std_mb=1370.9,
        per_class_test_acc={
            "airplane": "87.37 ± 1.20",
            "automobile": "93.30 ± 0.96",
            "bird": "79.13 ± 1.87",
            "cat": "70.23 ± 3.58",
            "deer": "83.07 ± 1.23",
            "dog": "77.73 ± 0.94",
            "frog": "89.03 ± 0.74",
            "horse": "86.47 ± 0.85",
            "ship": "89.23 ± 1.72",
            "truck": "89.07 ± 3.29",
        },
        seed_specs=[
            {
                "seed": 42,
                "best_val_acc": 87.10,
                "best_val_loss": None,
                "best_epoch": 87,
                "stopped_epoch": 102,
                "diverged": False,
                "avg_epoch_time_sec": 7.01,
                "peak_vram_mb": 1720.0,
                "test_acc": 85.53,
                "test_err": 14.47,
                "test_loss": 0.5690,
            },
            {
                "seed": 43,
                "best_val_acc": 85.70,
                "best_val_loss": None,
                "best_epoch": 74,
                "stopped_epoch": 89,
                "diverged": False,
                "avg_epoch_time_sec": 7.01,
                "peak_vram_mb": 1720.0,
                "test_acc": 83.93,
                "test_err": 16.07,
                "test_loss": 0.6093,
            },
            {
                "seed": 44,
                "best_val_acc": 86.70,
                "best_val_loss": None,
                "best_epoch": 74,
                "stopped_epoch": 89,
                "diverged": False,
                "avg_epoch_time_sec": 7.01,
                "peak_vram_mb": 1720.0,
                "test_acc": 83.93,
                "test_err": 16.07,
                "test_loss": 0.6123,
            },
        ],
    )
    p_len12 = results_dir / "p9_cutout_len12.json"
    status_map[str(p_len12)] = _write_json(p_len12, len12_sum, force=force)

    return status_map


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Khôi phục JSON kết quả P9 đã hoàn tất từ lần chạy Colab trước để skip khi chạy tiếp"
    )
    parser.add_argument(
        "--output_root",
        type=str,
        default="outputs",
        help="Thư mục gốc outputs (mặc định: ./outputs)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Ghi đè kể cả khi file JSON đã tồn tại",
    )
    args = parser.parse_args()

    res = restore_all(output_root=Path(args.output_root), force=bool(args.force))
    written = sum(1 for v in res.values() if v == "written")
    skipped = sum(1 for v in res.values() if v == "skipped")
    print(f"[Restore Colab Results] Written: {written} | Skipped (already exists): {skipped}")
    for path_str, st in res.items():
        print(f"  [{st:7s}] {path_str}")
    print(
        "\nLưu ý: Cố ý KHÔNG tạo p9_cutout_len0/len16/len20 để bước ablation chạy thật 3 cấu hình này "
        "(sinh best_model.pt cho inference.py và hoàn tất đủ 3 seed của len20)."
    )


if __name__ == "__main__":
    main()
