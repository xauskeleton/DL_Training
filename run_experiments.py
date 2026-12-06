import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Dict, List, Optional, Tuple

import torch
from tqdm.auto import tqdm

from src.dataset import analyze_vietnews_eda, load_vietnews_subsets
from src.metrics import verify_vietnamese_rouge_tokenizer
from src.models import load_base_model, load_tokenizer
from src.utils import save_json
from src.visualize import (
    plot_p8_efficiency_tradeoff,
    plot_p8_rouge_comparison,
    plot_vietnews_token_lengths,
)

BASELINE_SPEC = [("Zero-Shot (0.5B)", "configs/p8_zero_shot.yaml")]
LORA_QV_SPECS = [
    ("LoRA r=4 (q,v)", "configs/p8_lora_r4_qv.yaml"),
    ("LoRA r=8 (q,v)", "configs/p8_lora_r8_qv.yaml"),
    ("LoRA r=16 (q,v)", "configs/p8_lora_r16_qv.yaml"),
]
LORA_ALL_SPECS = [
    ("LoRA r=4 (all linear)", "configs/p8_lora_r4_all.yaml"),
    ("LoRA r=8 (all linear)", "configs/p8_lora_r8_all.yaml"),
    ("LoRA r=16 (all linear)", "configs/p8_lora_r16_all.yaml"),
]
FULL_FT_SPEC = [("Full Fine-Tune (0.5B)", "configs/p8_full_ft.yaml")]
OPTIONAL_1_5B_SPEC = [
    ("LoRA r=8 all (1.5B FP16)", "configs/p8_qwen1_5b_lora_r8_all_fp16.yaml")
]

ALL_SUMMARY_SPECS = (
    BASELINE_SPEC + LORA_QV_SPECS + LORA_ALL_SPECS + FULL_FT_SPEC + OPTIONAL_1_5B_SPEC
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Chạy chuỗi thí nghiệm P8: Qwen2.5-0.5B Zero-shot, LoRA (r=4/8/16, qv/all), Full FT, Merge & Compare"
    )
    parser.add_argument(
        "--suite",
        type=str,
        default="all",
        choices=[
            "all",
            "eda",
            "baseline",
            "lora_qv",
            "lora_all",
            "full_ft",
            "merge",
            "compare",
            "optional_1_5b",
        ],
        help="Nhóm thí nghiệm cần chạy (mặc định: all)",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Ghi đè số epoch tối đa")
    parser.add_argument("--max_train_samples", type=int, default=None, help="Ghi đè số mẫu train")
    parser.add_argument("--max_eval_samples", type=int, default=None, help="Ghi đè số mẫu val")
    parser.add_argument("--max_test_samples", type=int, default=None, help="Ghi đè số mẫu test")
    parser.add_argument("--skip_sanity_check", action="store_true", help="Bỏ qua sanity check")
    parser.add_argument(
        "--merge_config",
        type=str,
        default=None,
        help="File YAML LoRA cần merge (mặc định tự chọn cấu hình LoRA có ROUGE-L cao nhất)",
    )
    parser.add_argument(
        "--parallel_2gpu",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Tự động ghép cặp chạy song song 2 GPU (tối ưu Kaggle 2×T4)",
    )
    return parser.parse_args()


def _build_main_cmd(config_path: str, args) -> List[str]:
    cmd = [sys.executable, "-u", "main.py", "--config", config_path]
    if args.epochs is not None:
        cmd.extend(["--epochs", str(args.epochs)])
    if args.max_train_samples is not None:
        cmd.extend(["--max_train_samples", str(args.max_train_samples)])
    if args.max_eval_samples is not None:
        cmd.extend(["--max_eval_samples", str(args.max_eval_samples)])
    if args.max_test_samples is not None:
        cmd.extend(["--max_test_samples", str(args.max_test_samples)])
    if args.skip_sanity_check:
        cmd.append("--skip_sanity_check")
    return cmd


def _precache_assets(model_name: str = "Qwen/Qwen2.5-0.5B-Instruct") -> None:
    """Tải sẵn VietNews và Qwen2.5 trước khi tách tiến trình song song 2 GPU."""
    load_vietnews_subsets(train_size=100, val_size=50, test_size=50)
    load_tokenizer(model_name)
    mdl = load_base_model(model_name, precision="fp32", gradient_checkpointing=False)
    del mdl


def _run_commands(cmds: List[Tuple[str, List[str]]], parallel_2gpu: bool) -> None:
    num_gpus = torch.cuda.device_count()
    use_parallel = bool(parallel_2gpu and num_gpus >= 2 and len(cmds) >= 2)

    if not use_parallel:
        for label, cmd in tqdm(cmds, desc="P8 Experiments", dynamic_ncols=True):
            tqdm.write(f"\n>>> Đang chạy: {label}")
            subprocess.run(cmd, check=True)
        return

    log_dir = Path("outputs/console_logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    pbar = tqdm(total=len(cmds), desc="P8 Experiments (2-GPU)", dynamic_ncols=True)

    try:
        for idx in range(0, len(cmds), 2):
            pair = cmds[idx : idx + 2]
            if len(pair) == 1:
                label, cmd = pair[0]
                tqdm.write(f"\n>>> [GPU 0] Đang chạy: {label}")
                env = os.environ.copy()
                env["CUDA_VISIBLE_DEVICES"] = "0"
                subprocess.run(cmd, env=env, check=True)
                pbar.update(1)
                continue

            procs = []
            for gpu_slot, (label, cmd) in enumerate(pair):
                env = os.environ.copy()
                env["CUDA_VISIBLE_DEVICES"] = str(gpu_slot)
                slug = Path(cmd[cmd.index("--config") + 1]).stem
                log_path = log_dir / f"{slug}.log"
                log_f = open(log_path, "w", encoding="utf-8")
                proc = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT)
                procs.append((label, proc, log_f, log_path))
                tqdm.write(f"  [GPU {gpu_slot}] Khởi chạy: {label} -> {log_path}")

            for label, proc, log_f, log_path in procs:
                ret = proc.wait()
                log_f.close()
                if ret != 0:
                    with open(log_path, "r", encoding="utf-8", errors="replace") as f:
                        tail = "".join(f.readlines()[-35:])
                    raise RuntimeError(f"Thí nghiệm '{label}' thất bại (exit={ret}):\n{tail}")
                tqdm.write(f"  [Xong] {label}")
                pbar.update(1)
    finally:
        pbar.close()


def _select_best_lora_config(res_dir: Path) -> str:
    best_cfg = "configs/p8_lora_r8_all.yaml"
    best_rl = -1.0
    for _, cfg_path in LORA_QV_SPECS + LORA_ALL_SPECS:
        stem = Path(cfg_path).stem
        sum_path = res_dir / f"{stem}_summary.json"
        if sum_path.exists():
            with open(sum_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            rl = float(data.get("test_metrics", {}).get("rougeL", 0.0))
            if rl > best_rl:
                best_rl = rl
                best_cfg = cfg_path
    return best_cfg


def build_comparison_report(
    res_dir: Path = Path("outputs/results"),
    fig_dir: Path = Path("outputs/figures"),
) -> None:
    res_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, Any]] = []
    for label, cfg_path in ALL_SUMMARY_SPECS:
        stem = Path(cfg_path).stem
        sum_path = res_dir / f"{stem}_summary.json"
        if not sum_path.exists():
            continue
        with open(sum_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        tm = data.get("test_metrics", {})
        rows.append(
            {
                "label": label,
                "project_name": data["project_name"],
                "trainable_params": data.get("trainable_params", 0),
                "total_params": data.get("total_params", 0),
                "trainable_pct": data.get("trainable_pct", 0.0),
                "best_val_loss": data.get("best_val_loss"),
                "rouge1": tm.get("rouge1", 0.0),
                "rouge2": tm.get("rouge2", 0.0),
                "rougeL": tm.get("rougeL", 0.0),
                "avg_gen_tokens": tm.get("avg_gen_tokens", 0.0),
                "avg_latency_ms": tm.get("avg_latency_ms", 0.0),
                "peak_vram_mb": data.get("peak_vram_mb", 0.0),
                "train_time_sec": data.get("train_time_sec", 0.0),
            }
        )

    if rows:
        plot_p8_rouge_comparison(rows, str(fig_dir / "p8_rouge_comparison.png"))
        plot_p8_efficiency_tradeoff(rows, str(fig_dir / "p8_efficiency_tradeoff.png"))

    md_lines = [
        "# Tổng hợp Kết quả P8 — Qwen2.5 + LoRA Tóm tắt Tin tức Tiếng Việt (VietNews)\n"
    ]
    if rows:
        md_lines.append(
            "| Cấu hình | Trainable Params | % | Val Loss | ROUGE-1 | ROUGE-2 | ROUGE-L | Avg Tok | VRAM (MB) | Train Time |"
        )
        md_lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for r in rows:
            val_loss_str = (
                f"{r['best_val_loss']:.4f}" if r["best_val_loss"] is not None else "—"
            )
            md_lines.append(
                f"| {r['label']} | {r['trainable_params']:,} | {r['trainable_pct']:.3f}% | "
                f"{val_loss_str} | {r['rouge1']:.2f}% | {r['rouge2']:.2f}% | {r['rougeL']:.2f}% | "
                f"{r['avg_gen_tokens']:.1f} | {r['peak_vram_mb']:.0f} | {r['train_time_sec']:.0f}s |"
            )
        md_lines.append("")

    md_text = "\n".join(md_lines)
    with open(res_dir / "p8_summary.md", "w", encoding="utf-8") as f:
        f.write(md_text)
    save_json(rows, str(res_dir / "p8_summary.json"))
    print("\n" + md_text)


def main() -> None:
    args = parse_args()
    res_dir = Path("outputs/results")
    fig_dir = Path("outputs/figures")

    if args.suite in ("all", "eda"):
        ver = verify_vietnamese_rouge_tokenizer()
        save_json(ver, str(res_dir / "vietnamese_rouge_verification.json"))
        tok = load_tokenizer("Qwen/Qwen2.5-0.5B-Instruct")
        tr, va, te = load_vietnews_subsets(
            train_size=args.max_train_samples or 3000,
            val_size=args.max_eval_samples or 300,
            test_size=args.max_test_samples or 500,
            subset_seed=42,
        )
        eda = analyze_vietnews_eda(
            tr,
            va,
            te,
            tokenizer=tok,
            max_article_tokens=640,
            max_seq_length=1024,
            output_json_path=str(res_dir / "vietnews_eda.json"),
        )
        plot_vietnews_token_lengths(eda, str(fig_dir / "vietnews_token_lengths.png"))
        if args.suite == "eda":
            return

    specs: List[Tuple[str, str]] = []
    if args.suite in ("all", "baseline"):
        specs.extend(BASELINE_SPEC)
    if args.suite in ("all", "lora_qv"):
        specs.extend(LORA_QV_SPECS)
    if args.suite in ("all", "lora_all"):
        specs.extend(LORA_ALL_SPECS)
    if args.suite in ("all", "full_ft"):
        specs.extend(FULL_FT_SPEC)
    if args.suite == "optional_1_5b":
        specs.extend(OPTIONAL_1_5B_SPEC)

    if specs:
        if torch.cuda.device_count() >= 2 and args.parallel_2gpu and len(specs) >= 2:
            _precache_assets("Qwen/Qwen2.5-0.5B-Instruct")
        cmds = [(lbl, _build_main_cmd(cfg_p, args)) for lbl, cfg_p in specs]
        _run_commands(cmds, parallel_2gpu=args.parallel_2gpu)

    if args.suite in ("all", "merge"):
        merge_cfg = args.merge_config or _select_best_lora_config(res_dir)
        print(f"\n>>> Đang chạy kiểm chứng Merge LoRA cho: {merge_cfg}")
        subprocess.run(
            [sys.executable, "-u", "main.py", "--config", merge_cfg, "--verify_merge"],
            check=True,
        )

    if args.suite in ("all", "compare"):
        build_comparison_report(res_dir=res_dir, fig_dir=fig_dir)


if __name__ == "__main__":
    main()
