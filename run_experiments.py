import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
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
            "lora_all_full_ft",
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
    parser.add_argument(
        "--skip_existing",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Tự động bỏ qua cấu hình đã có summary JSON hợp lệ",
    )
    parser.add_argument(
        "--heartbeat_sec",
        type=float,
        default=30.0,
        help="Chu kỳ (giây) in dòng tiến độ mới nhất từ log khi chạy song song 2 GPU",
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


def _parse_version_tuple(version_str: str) -> Tuple[int, int, int]:
    base = version_str.split("+")[0]
    parts: List[int] = []
    for seg in base.split(".")[:3]:
        m = re.match(r"^(\d+)", seg.strip())
        parts.append(int(m.group(1)) if m else 0)
    while len(parts) < 3:
        parts.append(0)
    return (parts[0], parts[1], parts[2])


def _ensure_kaggle_torchao_compat() -> None:
    """Tự động gỡ `torchao<=0.16.0` trên Kaggle để tránh lỗi ImportError từ `peft`."""
    is_kaggle = bool(os.environ.get("KAGGLE_KERNEL_RUN_TYPE")) or os.path.exists("/kaggle/working")
    if not is_kaggle:
        return
    try:
        ver = importlib.metadata.version("torchao")
    except importlib.metadata.PackageNotFoundError:
        return
    if _parse_version_tuple(ver) <= (0, 16, 0):
        print(
            f"[Env Fix] Phát hiện torchao=={ver} (<= 0.16.0) xung đột với peft trên Kaggle -> đang gỡ torchao...",
            flush=True,
        )
        subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "torchao"], check=False)


def _copy_if_missing(src: Path, dst: Path) -> bool:
    if dst.exists():
        return False
    try:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        return True
    except OSError:
        return False


def _sync_previous_outputs_from_kaggle_input(
    out_root: Path = Path("outputs"),
    input_root: Path = Path("/kaggle/input"),
) -> int:
    """Đồng bộ tự động kết quả/hình ảnh/checkpoint đã chạy từ `/kaggle/input` sang `outputs/`."""
    if not input_root.exists():
        return 0

    copied = 0
    result_suffixes = (
        "_summary.json",
        "_manual_20.json",
        "_manual_20.md",
        "_merge_verification.json",
    )
    result_exact = ("vietnews_eda.json", "vietnamese_rouge_verification.json")
    skip_dirs = {".git", "__pycache__", "runs"}

    for root, dirs, files in os.walk(input_root):
        dirs[:] = [
            d for d in dirs if d not in skip_dirs and not d.startswith("checkpoint-")
        ]
        root_path = Path(root)
        in_saved_ckpt = (
            root_path.name in ("best_model", "merged_model")
            and root_path.parent.name.startswith("p8_")
        )

        for fname in files:
            src_path = root_path / fname
            if fname.endswith(result_suffixes) or fname in result_exact:
                dst_path = out_root / "results" / fname
            elif fname.endswith(".png") and (
                fname == "vietnews_token_lengths.png" or fname.startswith("p8_")
            ):
                dst_path = out_root / "figures" / fname
            elif in_saved_ckpt:
                dst_path = (
                    out_root
                    / "checkpoints"
                    / root_path.parent.name
                    / root_path.name
                    / fname
                )
            else:
                continue

            if _copy_if_missing(src_path, dst_path):
                copied += 1

    if copied > 0:
        print(
            f"[Resume Sync] Đã đồng bộ {copied} file kết quả/checkpoint cũ từ {input_root} -> {out_root}/",
            flush=True,
        )
    return copied


def _is_experiment_completed(config_path: str, res_dir: Path) -> bool:
    """Kiểm tra thí nghiệm đã có summary JSON hợp lệ kèm `test_metrics.rougeL`."""
    stem = Path(config_path).stem
    sum_path = res_dir / f"{stem}_summary.json"
    if not sum_path.exists():
        return False
    try:
        with open(sum_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return False
    if not isinstance(data, dict):
        return False
    tm = data.get("test_metrics")
    return isinstance(tm, dict) and "rougeL" in tm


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
            matches = [ln.strip() for ln in f if ln.strip().startswith("[TEST RESULT")]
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


def _precache_assets(model_name: str = "Qwen/Qwen2.5-0.5B-Instruct") -> None:
    """Tải sẵn VietNews và Qwen2.5 trước khi tách tiến trình song song 2 GPU."""
    load_vietnews_subsets(train_size=100, val_size=50, test_size=50)
    load_tokenizer(model_name)
    mdl = load_base_model(model_name, precision="fp32", gradient_checkpointing=False)
    del mdl


def _run_commands(
    cmds: List[Tuple[str, List[str]]],
    parallel_2gpu: bool,
    heartbeat_sec: float = 30.0,
) -> None:
    num_gpus = torch.cuda.device_count()
    use_parallel = bool(parallel_2gpu and num_gpus >= 2 and len(cmds) >= 2)

    if not use_parallel:
        for label, cmd in tqdm(cmds, desc="P8 Experiments", dynamic_ncols=True):
            tqdm.write(f"\n>>> Đang chạy: {label}")
            sys.stdout.flush()
            subprocess.run(cmd, env=_single_gpu_env(0, force=False), check=True)
        return

    log_dir = Path("outputs/console_logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    pbar = tqdm(total=len(cmds), desc="P8 Experiments (2-GPU)", dynamic_ncols=True)
    poll_interval = min(2.0, max(0.05, float(heartbeat_sec) / 2.0))

    try:
        for idx in range(0, len(cmds), 2):
            pair = cmds[idx : idx + 2]
            if len(pair) == 1:
                label, cmd = pair[0]
                tqdm.write(f"\n>>> [GPU 0] Đang chạy: {label}")
                sys.stdout.flush()
                subprocess.run(cmd, env=_single_gpu_env(0, force=False), check=True)
                pbar.update(1)
                continue

            procs: List[Tuple[int, str, subprocess.Popen, Any, Path]] = []
            try:
                for gpu_slot, (label, cmd) in enumerate(pair):
                    env = _single_gpu_env(gpu_slot, force=True)
                    slug = Path(cmd[cmd.index("--config") + 1]).stem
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


def _select_best_lora_config(
    res_dir: Path,
    ckpt_root: Path = Path("outputs/checkpoints"),
) -> str:
    best_cfg: Optional[str] = None
    best_rl = -1.0
    for _, cfg_path in LORA_QV_SPECS + LORA_ALL_SPECS:
        stem = Path(cfg_path).stem
        sum_path = res_dir / f"{stem}_summary.json"
        if not sum_path.exists():
            continue
        try:
            with open(sum_path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, ValueError):
            continue
        proj_name = str(data.get("project_name", stem))
        if not (ckpt_root / proj_name / "best_model").exists():
            continue
        rl = float(data.get("test_metrics", {}).get("rougeL", -1.0))
        if rl > best_rl:
            best_rl = rl
            best_cfg = cfg_path

    if best_cfg is not None:
        return best_cfg

    for _, cfg_path in LORA_QV_SPECS + LORA_ALL_SPECS:
        stem = Path(cfg_path).stem
        if (ckpt_root / stem / "best_model").exists():
            return cfg_path

    return "configs/p8_lora_r8_all.yaml"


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
    _ensure_kaggle_torchao_compat()
    args = parse_args()
    res_dir = Path("outputs/results")
    fig_dir = Path("outputs/figures")
    _sync_previous_outputs_from_kaggle_input()

    if args.suite in ("all", "eda"):
        eda_done = (
            args.skip_existing
            and (res_dir / "vietnews_eda.json").exists()
            and (fig_dir / "vietnews_token_lengths.png").exists()
            and (res_dir / "vietnamese_rouge_verification.json").exists()
        )
        if eda_done:
            print("[Skip] EDA & kiểm chứng ROUGE đã hoàn tất trước đó", flush=True)
        else:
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
    if args.suite in ("all", "lora_all", "lora_all_full_ft"):
        specs.extend(LORA_ALL_SPECS)
    if args.suite in ("all", "full_ft", "lora_all_full_ft"):
        specs.extend(FULL_FT_SPEC)
    if args.suite == "optional_1_5b":
        specs.extend(OPTIONAL_1_5B_SPEC)

    if specs and args.skip_existing:
        pending_specs: List[Tuple[str, str]] = []
        for lbl, cfg_p in specs:
            if _is_experiment_completed(cfg_p, res_dir):
                print(f"[Skip] {lbl} đã hoàn tất trước đó ({cfg_p})", flush=True)
            else:
                pending_specs.append((lbl, cfg_p))
        specs = pending_specs

    if specs:
        if torch.cuda.device_count() >= 2 and args.parallel_2gpu and len(specs) >= 2:
            _precache_assets("Qwen/Qwen2.5-0.5B-Instruct")
        cmds = [(lbl, _build_main_cmd(cfg_p, args)) for lbl, cfg_p in specs]
        _run_commands(cmds, parallel_2gpu=args.parallel_2gpu, heartbeat_sec=args.heartbeat_sec)

    if args.suite in ("all", "merge"):
        merge_cfg = args.merge_config or _select_best_lora_config(res_dir)
        print(f"\n>>> Đang chạy kiểm chứng Merge LoRA cho: {merge_cfg}")
        subprocess.run(
            [sys.executable, "-u", "main.py", "--config", merge_cfg, "--verify_merge"],
            env=_single_gpu_env(0, force=False),
            check=True,
        )

    if args.suite in ("all", "compare"):
        build_comparison_report(res_dir=res_dir, fig_dir=fig_dir)


if __name__ == "__main__":
    main()
