import inspect
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import torch
from tqdm.auto import tqdm

from src.dataset import render_prompt_text
from src.metrics import compute_error_heuristics, compute_vietnamese_rouge
from src.utils import get_peak_vram_mb, reset_peak_vram, save_json


def _tqdm_mininterval() -> float:
    return 1.0 if sys.stderr.isatty() else 5.0


def build_training_arguments(
    cfg: Dict[str, Any],
    output_dir: str,
    log_dir: str,
):
    """Khởi tạo `transformers.TrainingArguments` tương thích cả transformers 4.x và 5.x."""
    from transformers import TrainingArguments

    model_cfg = cfg.get("model", {})
    train_cfg = cfg.get("train", {})
    precision = str(model_cfg.get("precision", "fp32")).lower()
    use_fp16 = precision == "fp16"

    eval_steps = int(train_cfg.get("eval_steps", 100))
    save_steps = int(train_cfg.get("save_steps", eval_steps))
    grad_ckpt = bool(train_cfg.get("gradient_checkpointing", True))

    kwargs: Dict[str, Any] = {
        "output_dir": output_dir,
        "logging_dir": log_dir,
        "per_device_train_batch_size": int(train_cfg.get("per_device_train_batch_size", 2)),
        "per_device_eval_batch_size": int(train_cfg.get("per_device_eval_batch_size", 4)),
        "gradient_accumulation_steps": int(train_cfg.get("gradient_accumulation_steps", 8)),
        "learning_rate": float(train_cfg.get("learning_rate", 2e-4)),
        "weight_decay": float(train_cfg.get("weight_decay", 0.01)),
        "warmup_ratio": float(train_cfg.get("warmup_ratio", 0.03)),
        "lr_scheduler_type": str(train_cfg.get("lr_scheduler_type", "cosine")),
        "num_train_epochs": float(train_cfg.get("epochs", 3)),
        "max_grad_norm": float(train_cfg.get("max_grad_norm", 1.0)),
        "eval_steps": eval_steps,
        "save_steps": save_steps,
        "logging_steps": int(train_cfg.get("logging_steps", 20)),
        "save_total_limit": 1 if str(model_cfg.get("mode", "")).lower() == "full_ft" else 2,
        "load_best_model_at_end": True,
        "metric_for_best_model": "eval_loss",
        "greater_is_better": False,
        "gradient_checkpointing": grad_ckpt,
        "fp16": use_fp16,
        "bf16": False,
        "report_to": ["tensorboard"],
        "remove_unused_columns": False,
        "dataloader_num_workers": int(cfg.get("data", {}).get("num_workers", 2)),
        "seed": int(train_cfg.get("seed", 42)),
        "save_safetensors": True,
    }

    sig_params = inspect.signature(TrainingArguments.__init__).parameters
    if "eval_strategy" in sig_params:
        kwargs["eval_strategy"] = "steps"
    else:
        kwargs["evaluation_strategy"] = "steps"

    if "save_strategy" in sig_params:
        kwargs["save_strategy"] = "steps"

    if grad_ckpt and "gradient_checkpointing_kwargs" in sig_params:
        kwargs["gradient_checkpointing_kwargs"] = {"use_reentrant": False}

    # Lọc các key có thể không tồn tại ở phiên bản transformers cụ thể
    filtered = {k: v for k, v in kwargs.items() if k in sig_params}
    return TrainingArguments(**filtered)


def train_summarization_model(
    model,
    tokenizer,
    train_ds,
    val_ds,
    collator,
    cfg: Dict[str, Any],
    ckpt_dir: str,
    log_dir: str,
    device: torch.device,
) -> Dict[str, Any]:
    """
    Huấn luyện Qwen2.5 (LoRA hoặc Full fine-tune) qua Hugging Face `Trainer`:
    - EarlyStoppingCallback theo `eval_loss` (mặc định mỗi 100 bước, patience 3).
    - Tự động giữ checkpoint tốt nhất và lưu vào `ckpt_dir/best_model`.
    """
    from transformers import EarlyStoppingCallback, Trainer

    train_cfg = cfg.get("train", {})
    patience = int(train_cfg.get("patience", 3))

    Path(ckpt_dir).mkdir(parents=True, exist_ok=True)
    Path(log_dir).mkdir(parents=True, exist_ok=True)

    training_args = build_training_arguments(cfg, output_dir=ckpt_dir, log_dir=log_dir)

    trainer_kwargs: Dict[str, Any] = {
        "model": model,
        "args": training_args,
        "train_dataset": train_ds,
        "eval_dataset": val_ds,
        "data_collator": collator,
        "callbacks": [EarlyStoppingCallback(early_stopping_patience=patience)],
    }
    trainer_sig = inspect.signature(Trainer.__init__).parameters
    if "processing_class" in trainer_sig:
        trainer_kwargs["processing_class"] = tokenizer
    else:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = Trainer(**trainer_kwargs)

    reset_peak_vram(device)
    t0 = time.perf_counter()
    train_result = trainer.train()
    train_time_sec = time.perf_counter() - t0
    peak_vram_mb = get_peak_vram_mb(device)

    eval_out = trainer.evaluate()
    best_val_loss = float(
        trainer.state.best_metric
        if trainer.state.best_metric is not None
        else eval_out.get("eval_loss", 0.0)
    )

    best_save_dir = os.path.join(ckpt_dir, "best_model")
    trainer.save_model(best_save_dir)
    tokenizer.save_pretrained(best_save_dir)

    for ckpt_sub in Path(ckpt_dir).glob("checkpoint-*"):
        if ckpt_sub.is_dir():
            shutil.rmtree(ckpt_sub, ignore_errors=True)

    return {
        "best_model_dir": best_save_dir,
        "best_checkpoint_path": trainer.state.best_model_checkpoint,
        "train_loss": float(train_result.training_loss),
        "best_val_loss": best_val_loss,
        "stopped_step": int(trainer.state.global_step),
        "epoch_reached": float(trainer.state.epoch or 0.0),
        "train_time_sec": float(train_time_sec),
        "peak_vram_mb": float(peak_vram_mb),
        "log_history": list(trainer.state.log_history),
    }


@torch.no_grad()
def generate_summaries_batched(
    model,
    tokenizer,
    records: List[Dict[str, Any]],
    device: torch.device,
    max_article_tokens: int = 640,
    max_new_tokens: int = 128,
    batch_size: int = 8,
    do_sample: bool = False,
    temperature: float = 0.7,
    top_p: float = 0.9,
    desc: str = "Generating",
) -> Tuple[List[str], Dict[str, float]]:
    """
    Sinh tóm tắt theo batch (dùng left-padding để batch generate chính xác),
    mặc định dùng greedy decoding (`do_sample=False`, `max_new_tokens=128`).
    """
    model.eval()
    if hasattr(model, "config"):
        model.config.use_cache = True

    orig_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"

    predictions: List[str] = []
    gen_token_counts: List[int] = []

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t_start = time.perf_counter()

    try:
        for start in tqdm(
            range(0, len(records), batch_size),
            desc=desc,
            leave=False,
            dynamic_ncols=True,
            mininterval=_tqdm_mininterval(),
        ):
            batch_recs = records[start : start + batch_size]
            prompts = [
                render_prompt_text(
                    r.get("title", ""),
                    r["article"],
                    tokenizer,
                    max_article_tokens=max_article_tokens,
                )
                for r in batch_recs
            ]
            enc = tokenizer(
                prompts,
                return_tensors="pt",
                padding=True,
                truncation=False,
            ).to(device)

            gen_kwargs: Dict[str, Any] = {
                "max_new_tokens": int(max_new_tokens),
                "do_sample": bool(do_sample),
                "pad_token_id": tokenizer.pad_token_id,
                "eos_token_id": tokenizer.eos_token_id,
            }
            if do_sample:
                gen_kwargs["temperature"] = float(temperature)
                gen_kwargs["top_p"] = float(top_p)
            else:
                gen_kwargs["temperature"] = None
                gen_kwargs["top_p"] = None
                gen_kwargs["top_k"] = None

            out_ids = model.generate(**enc, **gen_kwargs)
            prompt_padded_len = enc["input_ids"].shape[1]

            for i in range(len(batch_recs)):
                new_ids = out_ids[i, prompt_padded_len:]
                # Đếm token thực trước EOS/PAD
                valid_tokens = [
                    int(t)
                    for t in new_ids.tolist()
                    if t not in (tokenizer.pad_token_id, tokenizer.eos_token_id)
                ]
                gen_token_counts.append(len(valid_tokens))
                text = tokenizer.decode(new_ids, skip_special_tokens=True).strip()
                predictions.append(text)
    finally:
        tokenizer.padding_side = orig_padding_side

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - t_start

    n = max(len(records), 1)
    stats = {
        "total_gen_time_sec": float(elapsed),
        "avg_latency_ms": float((elapsed / n) * 1000.0),
        "avg_gen_tokens": float(sum(gen_token_counts) / max(len(gen_token_counts), 1)),
    }
    return predictions, stats


def export_manual_review_samples(
    records: List[Dict[str, Any]],
    predictions: List[str],
    json_path: str,
    md_path: Optional[str] = None,
    num_samples: int = 20,
) -> List[Dict[str, Any]]:
    """
    Xuất 20 bản tóm tắt để đọc tay phân tích lỗi (bịa thông tin, lặp câu, chép nguyên câu đầu bài).
    """
    n = min(num_samples, len(records), len(predictions))
    rows: List[Dict[str, Any]] = []
    md_lines = [f"# Phân tích tay {n} mẫu tóm tắt\n"]

    for i in range(n):
        rec = records[i]
        pred = predictions[i]
        heur = compute_error_heuristics(rec["article"], rec["abstract"], pred)
        item = {
            "index": i,
            "guid": rec.get("guid"),
            "title": rec.get("title", ""),
            "article_excerpt": rec["article"][:450] + ("..." if len(rec["article"]) > 450 else ""),
            "reference": rec["abstract"],
            "prediction": pred,
            "diagnostics": heur,
        }
        rows.append(item)

        flags_str = ", ".join(heur["error_flags"]) if heur["error_flags"] else "none"
        md_lines.append(f"## Mẫu {i + 1} (guid={rec.get('guid')})")
        if rec.get("title"):
            md_lines.append(f"- **Tiêu đề:** {rec['title']}")
        md_lines.append(f"- **Trích bài báo:** {item['article_excerpt']}")
        md_lines.append(f"- **Tóm tắt chuẩn (abstract):** {rec['abstract']}")
        md_lines.append(f"- **Model sinh:** {pred}")
        md_lines.append(
            f"- **Chỉ số:** R1={heur['rouge1']:.1f}% | R2={heur['rouge2']:.1f}% | RL={heur['rougeL']:.1f}% | "
            f"Rep3={heur['trigram_repetition_ratio']:.2f} | LeadR1={heur['lead_sentence_rouge1']:.1f}% | Flags: `{flags_str}`\n"
        )

    save_json(rows, json_path)
    if md_path:
        parent = os.path.dirname(md_path)
        if parent:
            Path(parent).mkdir(parents=True, exist_ok=True)
        with open(md_path, "w", encoding="utf-8") as f:
            f.write("\n".join(md_lines))
    return rows


def evaluate_summarization(
    model,
    tokenizer,
    test_records: List[Dict[str, Any]],
    device: torch.device,
    cfg: Dict[str, Any],
    manual_json_path: Optional[str] = None,
    manual_md_path: Optional[str] = None,
    desc: str = "Test Generate",
) -> Dict[str, Any]:
    """Đánh giá model trên tập Test bằng greedy decoding + ROUGE tiếng Việt có dấu."""
    data_cfg = cfg.get("data", {})
    gen_cfg = cfg.get("generation", {})

    max_article_tokens = int(data_cfg.get("max_article_tokens", 640))
    max_new_tokens = int(gen_cfg.get("max_new_tokens", 128))
    gen_batch_size = int(gen_cfg.get("batch_size", 8))

    preds, gen_stats = generate_summaries_batched(
        model=model,
        tokenizer=tokenizer,
        records=test_records,
        device=device,
        max_article_tokens=max_article_tokens,
        max_new_tokens=max_new_tokens,
        batch_size=gen_batch_size,
        do_sample=False,
        desc=desc,
    )
    refs = [r["abstract"] for r in test_records]
    rouge_metrics = compute_vietnamese_rouge(preds, refs)

    if manual_json_path:
        export_manual_review_samples(
            records=test_records,
            predictions=preds,
            json_path=manual_json_path,
            md_path=manual_md_path,
            num_samples=20,
        )

    return {
        "rouge1": float(rouge_metrics["rouge1"]),
        "rouge2": float(rouge_metrics["rouge2"]),
        "rougeL": float(rouge_metrics["rougeL"]),
        "avg_pred_words": float(rouge_metrics["avg_pred_words"]),
        "avg_ref_words": float(rouge_metrics["avg_ref_words"]),
        "avg_pred_chars": float(rouge_metrics["avg_pred_chars"]),
        "avg_gen_tokens": float(gen_stats["avg_gen_tokens"]),
        "avg_latency_ms": float(gen_stats["avg_latency_ms"]),
        "total_gen_time_sec": float(gen_stats["total_gen_time_sec"]),
    }
