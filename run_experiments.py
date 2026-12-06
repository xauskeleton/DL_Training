import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Dict, List, Optional, Tuple

import torch

from src.dataset import analyze_dataset_eda, download_african_wildlife
from src.metrics import verify_metrics_against_libraries
from src.utils import save_json
from src.visualize import (
    plot_dataset_eda,
    plot_four_model_comparison,
)

FRCNN_CONFIG = ("Faster R-CNN (MobileNetV3-Large-FPN)", "configs/default.yaml")
YOLOV1_CONFIG = ("Mini YOLOv1 (ResNet-18)", "configs/p4_mini_yolov1.yaml")
ULTRALYTICS_CONFIGS = [
    ("YOLOv5n (Ultralytics)", "configs/p4_yolov5n.yaml"),
    ("YOLOv8n (Ultralytics)", "configs/p4_yolov8n.yaml"),
]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Chạy 4 model Detection (mỗi model 1 config): Faster R-CNN, Mini YOLOv1, và tách riêng Ultralytics YOLOv5n/YOLOv8n"
    )
    parser.add_argument(
        "--suite",
        type=str,
        default="all",
        choices=[
            "all",
            "eda",
            "frcnn",
            "yolov1",
            "ultralytics",
            "yolov5n",
            "yolov8n",
            "compare",
        ],
        help="Chọn nhóm thí nghiệm cần chạy (mặc định: all)",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Ghi đè epoch cho Faster R-CNN / Mini YOLOv1")
    parser.add_argument(
        "--ultralytics_epochs",
        type=int,
        default=None,
        help="Ghi đè epoch cho Ultralytics YOLOv5n / YOLOv8n",
    )
    parser.add_argument("--batch_size", type=int, default=None, help="Ghi đè batch size")
    parser.add_argument("--data_dir", type=str, default=None, help="Ghi đè thư mục dữ liệu")
    parser.add_argument("--skip_sanity_check", action="store_true", help="Bỏ qua sanity check")
    parser.add_argument(
        "--parallel_2gpu",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Tự động ghép cặp chạy song song trên 2 GPU nếu có >= 2 GPU (Kaggle 2xT4)",
    )
    return parser.parse_args()


def _build_main_cmd(config_path: str, args) -> List[str]:
    cmd = [sys.executable, "-u", "main.py", "--config", config_path]
    if args.epochs is not None:
        cmd.extend(["--epochs", str(args.epochs)])
    if args.batch_size is not None:
        cmd.extend(["--batch_size", str(args.batch_size)])
    if args.data_dir is not None:
        cmd.extend(["--data_dir", str(args.data_dir)])
    if args.skip_sanity_check:
        cmd.append("--skip_sanity_check")
    return cmd


def _build_ultralytics_cmd(config_path: str, args) -> List[str]:
    cmd = [sys.executable, "-u", "train_ultralytics.py", "--config", config_path]
    if args.ultralytics_epochs is not None:
        cmd.extend(["--epochs", str(args.ultralytics_epochs)])
    if args.batch_size is not None:
        cmd.extend(["--batch_size", str(args.batch_size)])
    if args.data_dir is not None:
        cmd.extend(["--data_dir", str(args.data_dir)])
    return cmd


def _run_commands_paired(cmds: List[Tuple[str, List[str]]], parallel_2gpu: bool) -> None:
    """
    Chạy danh sách `(label, cmd)`.
    Nếu có >= 2 GPU và `parallel_2gpu=True`, ghép cặp chạy song song trên GPU 0 và GPU 1.
    """
    num_gpus = torch.cuda.device_count()
    use_parallel = bool(parallel_2gpu and num_gpus >= 2 and len(cmds) >= 2)

    if not use_parallel:
        for label, cmd in cmds:
            print(f"\n>>> Đang chạy: {label} | CMD: {' '.join(cmd)}")
            subprocess.run(cmd, check=True)
        return

    for idx in range(0, len(cmds), 2):
        pair = cmds[idx : idx + 2]
        if len(pair) == 1:
            label, cmd = pair[0]
            print(f"\n>>> [GPU 0] Đang chạy: {label}")
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = "0"
            subprocess.run(cmd, env=env, check=True)
            continue

        procs: List[Tuple[str, subprocess.Popen]] = []
        for gpu_slot, (label, cmd) in enumerate(pair):
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(gpu_slot)
            print(f"\n>>> [GPU {gpu_slot}] Khởi chạy song song: {label}")
            p = subprocess.Popen(cmd, env=env)
            procs.append((label, p))

        for label, p in procs:
            ret = p.wait()
            if ret != 0:
                raise RuntimeError(f"Tiến trình '{label}' thất bại với mã lỗi {ret}")


def _load_summary_if_exists(json_path: Path) -> Optional[Dict[str, Any]]:
    if not json_path.exists():
        return None
    with open(json_path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_comparison_report(
    res_dir: Path = Path("outputs/results"),
    fig_dir: Path = Path("outputs/figures"),
) -> None:
    """Tổng hợp kết quả của 4 model thành bảng Markdown, JSON và biểu đồ so sánh."""
    res_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    four_models_spec = [
        ("Faster R-CNN (MobileNetV3-FPN)", res_dir / "p3_frcnn_mobilenetv3_baseline_summary.json"),
        ("Mini YOLOv1 (ResNet-18)", res_dir / "p4_mini_yolov1_baseline_summary.json"),
        ("YOLOv5n (Ultralytics)", res_dir / "p4_yolov5n_summary.json"),
        ("YOLOv8n (Ultralytics)", res_dir / "p4_yolov8n_summary.json"),
    ]
    four_rows: List[Dict[str, Any]] = []
    for label, path in four_models_spec:
        data = _load_summary_if_exists(path)
        if data is None:
            continue
        tm = data.get("test_metrics", {})
        four_rows.append(
            {
                "model_label": label,
                "mAP_50": tm.get("mAP_50", 0.0),
                "mAP_50_95": tm.get("mAP_50_95", 0.0),
                "precision": tm.get("precision", 0.0),
                "recall": tm.get("recall", 0.0),
                "small_obj_mAP_50": tm.get("small_obj_mAP_50", 0.0),
                "small_obj_recall_50": tm.get("small_obj_recall_50", 0.0),
                "fps": data.get("fps", 0.0),
                "latency_ms": data.get("latency_ms", 0.0),
                "total_params": data.get("total_params", 0),
                "ap50_per_class": tm.get("ap50_per_class", {}),
            }
        )

    if four_rows:
        plot_four_model_comparison(four_rows, str(fig_dir / "four_model_comparison.png"))

    md_lines = ["# Tổng hợp Kết quả 4 Model Detection (African Wildlife)\n"]
    if four_rows:
        md_lines.append(
            "| Model | Params (M) | mAP@0.5 | mAP@[0.5:0.95] | Small-Obj AP@0.5 | Precision | Recall | FPS (Batch=1) |"
        )
        md_lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for r in four_rows:
            md_lines.append(
                f"| {r['model_label']} | {r['total_params']/1e6:.2f}M | "
                f"{r['mAP_50']*100:.2f}% | {r['mAP_50_95']*100:.2f}% | "
                f"{r['small_obj_mAP_50']*100:.2f}% | {r['precision']*100:.2f}% | "
                f"{r['recall']*100:.2f}% | {r['fps']:.1f} |"
            )
        md_lines.append("")

    md_text = "\n".join(md_lines)
    with open(res_dir / "p3_p4_summary.md", "w", encoding="utf-8") as f:
        f.write(md_text)
    save_json({"four_models": four_rows}, str(res_dir / "p3_p4_summary.json"))
    print("\n" + md_text)


def main() -> None:
    args = parse_args()
    data_dir = args.data_dir or "./data/african-wildlife"
    res_dir = Path("outputs/results")
    fig_dir = Path("outputs/figures")

    if args.suite != "compare":
        download_african_wildlife(data_dir)

    if args.suite in ("all", "eda"):
        eda = analyze_dataset_eda(
            data_dir=data_dir,
            output_json_path=str(res_dir / "african_wildlife_eda.json"),
        )
        plot_dataset_eda(eda, save_path=str(fig_dir / "african_wildlife_eda.png"))
        ver = verify_metrics_against_libraries(seed=42)
        save_json(ver, str(res_dir / "metrics_verification.json"))
        if args.suite == "eda":
            return

    cmds: List[Tuple[str, List[str]]] = []

    if args.suite in ("all", "frcnn"):
        cmds.append((FRCNN_CONFIG[0], _build_main_cmd(FRCNN_CONFIG[1], args)))

    if args.suite in ("all", "yolov1"):
        cmds.append((YOLOV1_CONFIG[0], _build_main_cmd(YOLOV1_CONFIG[1], args)))

    if args.suite in ("all", "ultralytics"):
        for lbl, cfg_path in ULTRALYTICS_CONFIGS:
            cmds.append((lbl, _build_ultralytics_cmd(cfg_path, args)))
    elif args.suite == "yolov5n":
        lbl, cfg_path = ULTRALYTICS_CONFIGS[0]
        cmds.append((lbl, _build_ultralytics_cmd(cfg_path, args)))
    elif args.suite == "yolov8n":
        lbl, cfg_path = ULTRALYTICS_CONFIGS[1]
        cmds.append((lbl, _build_ultralytics_cmd(cfg_path, args)))

    if cmds:
        _run_commands_paired(cmds, parallel_2gpu=args.parallel_2gpu)

    if args.suite in ("all", "compare"):
        build_comparison_report(res_dir=res_dir, fig_dir=fig_dir)


if __name__ == "__main__":
    main()
