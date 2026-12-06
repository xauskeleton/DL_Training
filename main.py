import argparse
import copy
import os
from pathlib import Path
from typing import Any, Dict, Optional

import torch

from src.dataset import (
    CausalLMDataCollator,
    VietNewsSummarizationDataset,
    analyze_vietnews_eda,
    load_vietnews_subsets,
)
from src.engine import evaluate_summarization, train_summarization_model
from src.metrics import verify_vietnamese_rouge_tokenizer
from src.models import (
    build_model_and_tokenizer,
    load_tokenizer,
    merge_and_verify_lora,
)
from src.sanity_check import (
    check_initial_causal_lm_loss,
    check_overfit_tiny_batch,
    check_prompt_and_label_masking,
)
from src.utils import format_param_summary, get_device, load_config, save_json, set_seed
from src.visualize import plot_loss_curves, plot_vietnews_token_lengths


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _default_config() -> Dict[str, Any]:
    return {
        "project_name": "p8_lora_r8_all",
        "description": "",
        "data": {
            "dataset": "harouzie/vietnews",
            "train_size": 3000,
            "val_size": 300,
            "test_size": 500,
            "subset_seed": 42,
            "max_article_tokens": 640,
            "max_target_tokens": 224,
            "max_seq_length": 1024,
            "num_workers": 2,
        },
        "model": {
            "name": "Qwen/Qwen2.5-0.5B-Instruct",
            "mode": "lora",
            "precision": "fp32",
            "lora": {
                "rank": 8,
                "alpha": 16,
                "dropout": 0.05,
                "target_mode": "all_linear",
            },
        },
        "train": {
            "seed": 42,
            "epochs": 3,
            "per_device_train_batch_size": 2,
            "per_device_eval_batch_size": 4,
            "gradient_accumulation_steps": 8,
            "learning_rate": 2e-4,
            "weight_decay": 0.01,
            "warmup_ratio": 0.03,
            "lr_scheduler_type": "cosine",
            "max_grad_norm": 1.0,
            "eval_steps": 100,
            "save_steps": 100,
            "logging_steps": 20,
            "patience": 3,
            "gradient_checkpointing": True,
        },
        "generation": {
            "max_new_tokens": 128,
            "do_sample": False,
            "batch_size": 8,
        },
        "output": {
            "checkpoint_dir": "./outputs/checkpoints",
            "log_dir": "./outputs/logs",
            "figure_dir": "./outputs/figures",
            "result_dir": "./outputs/results",
        },
    }


def parse_args():
    parser = argparse.ArgumentParser(
        description="P8 — Fine-tune Qwen2.5 bằng LoRA / Full FT cho bài tóm tắt tin tức tiếng Việt (VietNews)"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="File YAML cấu hình thí nghiệm",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Ghi đè số epoch tối đa")
    parser.add_argument("--seed", type=int, default=None, help="Ghi đè random seed")
    parser.add_argument("--max_train_samples", type=int, default=None, help="Ghi đè số mẫu train (tiện test nhanh)")
    parser.add_argument("--max_eval_samples", type=int, default=None, help="Ghi đè số mẫu validation")
    parser.add_argument("--max_test_samples", type=int, default=None, help="Ghi đè số mẫu test")
    parser.add_argument("--gen_batch_size", type=int, default=None, help="Ghi đè batch size khi generate")
    parser.add_argument("--skip_sanity_check", action="store_true", help="Bỏ qua Karpathy sanity check")
    parser.add_argument("--eda_only", action="store_true", help="Chỉ chạy thống kê độ dài token VietNews rồi thoát")
    parser.add_argument(
        "--verify_rouge",
        action="store_true",
        help="Chỉ kiểm chứng tokenizer ROUGE tiếng Việt giữ dấu rồi thoát",
    )
    parser.add_argument(
        "--verify_merge",
        action="store_true",
        help="Gộp (merge) trọng số LoRA vào model gốc và kiểm tra output trước/sau không đổi",
    )
    parser.add_argument(
        "--adapter_dir",
        type=str,
        default=None,
        help="Đường dẫn adapter LoRA để merge (mặc định: outputs/checkpoints/{project_name}/best_model)",
    )
    return parser.parse_args()


def run_experiment(
    cfg: Dict[str, Any],
    skip_sanity_check: bool = False,
) -> Dict[str, Any]:
    """Chạy 1 cấu hình P8 (zero_shot, lora, hoặc full_ft)."""
    device = get_device()
    project_name = str(cfg.get("project_name", "p8_exp"))
    data_cfg = cfg["data"]
    model_cfg = cfg["model"]
    train_cfg = cfg["train"]
    out_cfg = cfg["output"]

    mode = str(model_cfg.get("mode", "lora")).lower()
    model_name = str(model_cfg.get("name", "Qwen/Qwen2.5-0.5B-Instruct"))
    precision = str(model_cfg.get("precision", "fp32")).lower()
    seed = int(train_cfg.get("seed", 42))

    ckpt_dir = os.path.join(out_cfg.get("checkpoint_dir", "./outputs/checkpoints"), project_name)
    log_dir = os.path.join(out_cfg.get("log_dir", "./outputs/logs"), project_name)
    fig_dir = out_cfg.get("figure_dir", "./outputs/figures")
    res_dir = out_cfg.get("result_dir", "./outputs/results")
    Path(ckpt_dir).mkdir(parents=True, exist_ok=True)
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    Path(fig_dir).mkdir(parents=True, exist_ok=True)
    Path(res_dir).mkdir(parents=True, exist_ok=True)

    print("=" * 74)
    print(
        f"P8 EXPERIMENT: {project_name} | Model: {model_name} | Mode: {mode} | "
        f"Precision: {precision.upper()} | Device: {device}"
    )
    print("=" * 74)

    set_seed(seed)
    train_recs, val_recs, test_recs = load_vietnews_subsets(
        train_size=int(data_cfg.get("train_size", 3000)),
        val_size=int(data_cfg.get("val_size", 300)),
        test_size=int(data_cfg.get("test_size", 500)),
        subset_seed=int(data_cfg.get("subset_seed", 42)),
    )

    model, tokenizer = build_model_and_tokenizer(cfg)
    model = model.to(device)
    param_stats = format_param_summary(model)
    print(
        f"[Params] Trainable: {param_stats['trainable_params']:,} / "
        f"Total: {param_stats['total_params']:,} ({param_stats['trainable_pct']:.3f}%)"
    )

    max_art_tok = int(data_cfg.get("max_article_tokens", 640))
    max_tgt_tok = int(data_cfg.get("max_target_tokens", 224))
    max_seq_len = int(data_cfg.get("max_seq_length", 1024))

    train_info: Dict[str, Any] = {
        "best_model_dir": None,
        "train_loss": None,
        "best_val_loss": None,
        "stopped_step": 0,
        "epoch_reached": 0.0,
        "train_time_sec": 0.0,
        "peak_vram_mb": 0.0,
    }

    if mode != "zero_shot":
        train_ds = VietNewsSummarizationDataset(
            train_recs,
            tokenizer=tokenizer,
            max_seq_length=max_seq_len,
            max_article_tokens=max_art_tok,
            max_target_tokens=max_tgt_tok,
        )
        val_ds = VietNewsSummarizationDataset(
            val_recs,
            tokenizer=tokenizer,
            max_seq_length=max_seq_len,
            max_article_tokens=max_art_tok,
            max_target_tokens=max_tgt_tok,
        )
        collator = CausalLMDataCollator(pad_token_id=tokenizer.pad_token_id)

        if not skip_sanity_check:
            check_prompt_and_label_masking(train_ds, tokenizer, num_samples=2)
            check_initial_causal_lm_loss(model, val_ds, collator, device, batch_size=2)
            check_overfit_tiny_batch(model, train_ds, collator, device, mode=mode)

        train_info = train_summarization_model(
            model=model,
            tokenizer=tokenizer,
            train_ds=train_ds,
            val_ds=val_ds,
            collator=collator,
            cfg=cfg,
            ckpt_dir=ckpt_dir,
            log_dir=log_dir,
            device=device,
        )
        plot_loss_curves(
            train_info["log_history"],
            exp_name=project_name,
            save_path=os.path.join(fig_dir, f"{project_name}_loss_curve.png"),
        )
    else:
        if not skip_sanity_check:
            val_ds = VietNewsSummarizationDataset(
                val_recs[:8],
                tokenizer=tokenizer,
                max_seq_length=max_seq_len,
                max_article_tokens=max_art_tok,
                max_target_tokens=max_tgt_tok,
            )
            collator = CausalLMDataCollator(pad_token_id=tokenizer.pad_token_id)
            check_prompt_and_label_masking(val_ds, tokenizer, num_samples=1)
            check_initial_causal_lm_loss(model, val_ds, collator, device, batch_size=2)

    test_metrics = evaluate_summarization(
        model=model,
        tokenizer=tokenizer,
        test_records=test_recs,
        device=device,
        cfg=cfg,
        manual_json_path=os.path.join(res_dir, f"{project_name}_manual_20.json"),
        manual_md_path=os.path.join(res_dir, f"{project_name}_manual_20.md"),
        desc=f"[{project_name}] Test Generate",
    )

    print(
        f"\n[TEST RESULT - {project_name}] "
        f"ROUGE-1={test_metrics['rouge1']:.2f}% | "
        f"ROUGE-2={test_metrics['rouge2']:.2f}% | "
        f"ROUGE-L={test_metrics['rougeL']:.2f}% | "
        f"AvgLen={test_metrics['avg_gen_tokens']:.1f} tok | "
        f"Latency={test_metrics['avg_latency_ms']:.1f} ms/bài"
    )
    if train_info["best_val_loss"] is not None:
        print(
            f"  Val Loss={train_info['best_val_loss']:.4f} | "
            f"Stopped step={train_info['stopped_step']} (ep={train_info['epoch_reached']:.2f}) | "
            f"Time={train_info['train_time_sec']:.1f}s | Peak VRAM={train_info['peak_vram_mb']:.0f} MB"
        )

    lora_cfg = model_cfg.get("lora", {})
    summary = {
        "project_name": project_name,
        "description": cfg.get("description", ""),
        "model_name": model_name,
        "mode": mode,
        "precision": precision,
        "lora_rank": lora_cfg.get("rank") if mode == "lora" else None,
        "lora_alpha": lora_cfg.get("alpha") if mode == "lora" else None,
        "lora_target_mode": lora_cfg.get("target_mode") if mode == "lora" else None,
        "trainable_params": param_stats["trainable_params"],
        "total_params": param_stats["total_params"],
        "trainable_pct": param_stats["trainable_pct"],
        "best_val_loss": train_info["best_val_loss"],
        "stopped_step": train_info["stopped_step"],
        "epoch_reached": train_info["epoch_reached"],
        "train_time_sec": train_info["train_time_sec"],
        "peak_vram_mb": train_info["peak_vram_mb"],
        "best_model_dir": train_info["best_model_dir"],
        "test_metrics": test_metrics,
    }
    save_json(summary, os.path.join(res_dir, f"{project_name}_summary.json"))

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return summary


def main() -> None:
    args = parse_args()
    cfg = _deep_merge(_default_config(), load_config(args.config))

    if args.epochs is not None:
        cfg["train"]["epochs"] = args.epochs
    if args.seed is not None:
        cfg["train"]["seed"] = args.seed
    if args.max_train_samples is not None:
        cfg["data"]["train_size"] = args.max_train_samples
    if args.max_eval_samples is not None:
        cfg["data"]["val_size"] = args.max_eval_samples
    if args.max_test_samples is not None:
        cfg["data"]["test_size"] = args.max_test_samples
    if args.gen_batch_size is not None:
        cfg["generation"]["batch_size"] = args.gen_batch_size

    res_dir = cfg["output"].get("result_dir", "./outputs/results")
    fig_dir = cfg["output"].get("figure_dir", "./outputs/figures")

    if args.verify_rouge:
        report = verify_vietnamese_rouge_tokenizer()
        save_json(report, os.path.join(res_dir, "vietnamese_rouge_verification.json"))
        return

    if args.eda_only:
        verify_vietnamese_rouge_tokenizer()
        tokenizer = load_tokenizer(cfg["model"]["name"])
        train_recs, val_recs, test_recs = load_vietnews_subsets(
            train_size=int(cfg["data"]["train_size"]),
            val_size=int(cfg["data"]["val_size"]),
            test_size=int(cfg["data"]["test_size"]),
            subset_seed=int(cfg["data"]["subset_seed"]),
        )
        eda = analyze_vietnews_eda(
            train_records=train_recs,
            val_records=val_recs,
            test_records=test_recs,
            tokenizer=tokenizer,
            max_article_tokens=int(cfg["data"]["max_article_tokens"]),
            max_seq_length=int(cfg["data"]["max_seq_length"]),
            output_json_path=os.path.join(res_dir, "vietnews_eda.json"),
        )
        plot_vietnews_token_lengths(
            eda, save_path=os.path.join(fig_dir, "vietnews_token_lengths.png")
        )
        print(f"[EDA] Train/Val/Test: {len(train_recs)}/{len(val_recs)}/{len(test_recs)}")
        print(f"  Train stats: {eda['splits']['train']}")
        return

    if args.verify_merge:
        device = get_device()
        project_name = cfg["project_name"]
        adapter_dir = args.adapter_dir or os.path.join(
            cfg["output"]["checkpoint_dir"], project_name, "best_model"
        )
        merged_dir = os.path.join(
            cfg["output"]["checkpoint_dir"], project_name, "merged_model"
        )
        tokenizer = load_tokenizer(cfg["model"]["name"])
        _, _, test_recs = load_vietnews_subsets(
            train_size=50,
            val_size=50,
            test_size=int(cfg["data"]["test_size"]),
            subset_seed=int(cfg["data"]["subset_seed"]),
        )
        report = merge_and_verify_lora(
            base_model_name=cfg["model"]["name"],
            adapter_dir=adapter_dir,
            merged_output_dir=merged_dir,
            sample_records=test_recs[:8],
            tokenizer=tokenizer,
            device=device,
            max_article_tokens=int(cfg["data"]["max_article_tokens"]),
            max_new_tokens=int(cfg["generation"]["max_new_tokens"]),
            precision=str(cfg["model"].get("precision", "fp32")),
        )
        save_json(report, os.path.join(res_dir, f"{project_name}_merge_verification.json"))
        return

    run_experiment(cfg, skip_sanity_check=bool(args.skip_sanity_check))


if __name__ == "__main__":
    main()
