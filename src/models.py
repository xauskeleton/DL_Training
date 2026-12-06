import os
import time
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from src.dataset import render_prompt_text
from src.utils import format_param_summary

TARGET_MODULE_PRESETS: Dict[str, List[str]] = {
    "qv": ["q_proj", "v_proj"],
    "all_linear": [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ],
}


def load_tokenizer(model_name: str = "Qwen/Qwen2.5-0.5B-Instruct"):
    """Nạp tokenizer Qwen2.5 và cấu hình `pad_token` an toàn."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
    return tokenizer


def _resolve_dtype(precision: str) -> torch.dtype:
    prec = str(precision or "fp32").lower()
    if prec == "fp32":
        return torch.float32
    if prec == "fp16":
        return torch.float16
    if prec == "bf16":
        raise ValueError("GPU T4 không hỗ trợ BF16; chỉ dùng 'fp32' (0.5B) hoặc 'fp16' (1.5B tùy chọn).")
    raise ValueError(f"Precision '{precision}' không hợp lệ ('fp32' hoặc 'fp16').")


def load_base_model(
    model_name: str = "Qwen/Qwen2.5-0.5B-Instruct",
    precision: str = "fp32",
    gradient_checkpointing: bool = True,
) -> nn.Module:
    """Nạp mô hình Causal LM gốc từ Hugging Face (FP32 cho 0.5B, FP16 cho 1.5B tùy chọn)."""
    from transformers import AutoModelForCausalLM

    dtype = _resolve_dtype(precision)
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            dtype=dtype,
            trust_remote_code=False,
        )
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=dtype,
            trust_remote_code=False,
        )

    if gradient_checkpointing:
        model.config.use_cache = False
    return model


def attach_lora(
    model: nn.Module,
    rank: int = 8,
    alpha: Optional[int] = None,
    dropout: float = 0.05,
    target_mode: str = "qv",
    gradient_checkpointing: bool = True,
) -> nn.Module:
    """
    Gắn LoRA adapter vào Qwen2.5:
    - `target_mode == "qv"`: chỉ gắn vào `q_proj`, `v_proj`.
    - `target_mode == "all_linear"`: gắn vào mọi lớp linear (`q, k, v, o, gate, up, down`).
    - Khi bật gradient checkpointing với trọng số gốc đóng băng, cần `enable_input_require_grads()`.
    """
    from peft import LoraConfig, TaskType, get_peft_model

    mode_key = str(target_mode).lower()
    if mode_key not in TARGET_MODULE_PRESETS:
        raise ValueError(
            f"target_mode '{target_mode}' không hợp lệ. Chọn 'qv' hoặc 'all_linear'."
        )
    target_modules = TARGET_MODULE_PRESETS[mode_key]
    lora_alpha = int(alpha) if alpha is not None else int(rank) * 2

    if gradient_checkpointing and hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=int(rank),
        lora_alpha=lora_alpha,
        lora_dropout=float(dropout),
        target_modules=target_modules,
        bias="none",
    )
    peft_model = get_peft_model(model, lora_cfg)
    return peft_model


def build_model_and_tokenizer(cfg: Dict[str, Any]) -> Tuple[nn.Module, Any]:
    """Khởi tạo model + tokenizer theo cấu hình YAML (`zero_shot`, `lora`, hoặc `full_ft`)."""
    model_cfg = cfg.get("model", {})
    train_cfg = cfg.get("train", {})

    model_name = str(model_cfg.get("name", "Qwen/Qwen2.5-0.5B-Instruct"))
    mode = str(model_cfg.get("mode", "lora")).lower()
    precision = str(model_cfg.get("precision", "fp32")).lower()
    grad_ckpt = bool(train_cfg.get("gradient_checkpointing", True)) and mode != "zero_shot"

    tokenizer = load_tokenizer(model_name)
    model = load_base_model(
        model_name=model_name,
        precision=precision,
        gradient_checkpointing=grad_ckpt,
    )

    if mode == "zero_shot":
        model.eval()
        for p in model.parameters():
            p.requires_grad = False
        return model, tokenizer

    if mode == "full_ft":
        for p in model.parameters():
            p.requires_grad = True
        return model, tokenizer

    if mode == "lora":
        lora_cfg = model_cfg.get("lora", {})
        model = attach_lora(
            model=model,
            rank=int(lora_cfg.get("rank", 8)),
            alpha=lora_cfg.get("alpha"),
            dropout=float(lora_cfg.get("dropout", 0.05)),
            target_mode=str(lora_cfg.get("target_mode", "qv")),
            gradient_checkpointing=grad_ckpt,
        )
        return model, tokenizer

    raise ValueError(f"mode '{mode}' không được hỗ trợ ('zero_shot', 'lora', 'full_ft').")


def load_model_for_inference(
    base_model_name: str,
    model_or_adapter_path: Optional[str],
    precision: str = "fp32",
    device: Optional[torch.device] = None,
) -> Tuple[nn.Module, Any]:
    """
    Nạp model cho inference:
    - Nếu `model_or_adapter_path` là None -> nạp model gốc zero-shot.
    - Nếu thư mục có `adapter_config.json` -> nạp base + PEFT adapter rồi merge tạm để suy luận.
    - Ngược lại -> nạp thẳng checkpoint full/merged Hugging Face.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = _resolve_dtype(precision)
    if not model_or_adapter_path:
        tok = load_tokenizer(base_model_name)
        mdl = load_base_model(base_model_name, precision=precision, gradient_checkpointing=False)
    elif os.path.exists(os.path.join(model_or_adapter_path, "adapter_config.json")):
        from peft import PeftModel

        tok = load_tokenizer(base_model_name)
        base = load_base_model(base_model_name, precision=precision, gradient_checkpointing=False)
        peft_mdl = PeftModel.from_pretrained(base, model_or_adapter_path)
        mdl = peft_mdl.merge_and_unload()
    else:
        tok = AutoTokenizer.from_pretrained(model_or_adapter_path, trust_remote_code=False)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
            tok.pad_token_id = tok.eos_token_id
        try:
            mdl = AutoModelForCausalLM.from_pretrained(
                model_or_adapter_path, dtype=dtype, trust_remote_code=False
            )
        except TypeError:
            mdl = AutoModelForCausalLM.from_pretrained(
                model_or_adapter_path, torch_dtype=dtype, trust_remote_code=False
            )

    mdl.config.use_cache = True
    mdl.eval()
    if device is not None:
        mdl = mdl.to(device)
    return mdl, tok


@torch.no_grad()
def merge_and_verify_lora(
    base_model_name: str,
    adapter_dir: str,
    merged_output_dir: str,
    sample_records: List[Dict[str, Any]],
    tokenizer,
    device: torch.device,
    max_article_tokens: int = 640,
    max_new_tokens: int = 128,
    precision: str = "fp32",
) -> Dict[str, Any]:
    """
    Gộp (merge) trọng số LoRA (`W = W0 + (alpha/r)*B*A`) vào model gốc bằng `merge_and_unload()`,
    lưu model sau merge và kiểm chứng output + logits trước/sau khi merge khớp nhau.
    """
    from peft import PeftModel

    base = load_base_model(
        model_name=base_model_name,
        precision=precision,
        gradient_checkpointing=False,
    )
    peft_model = PeftModel.from_pretrained(base, adapter_dir).to(device)
    peft_model.eval()
    peft_model.config.use_cache = True

    prompts = [
        render_prompt_text(
            r.get("title", ""), r["article"], tokenizer, max_article_tokens=max_article_tokens
        )
        for r in sample_records
    ]

    # 1. Sinh văn bản & đo logits TRƯỚC khi merge
    before_texts: List[str] = []
    before_logits = None
    t0 = time.perf_counter()
    for idx, p_text in enumerate(prompts):
        enc = tokenizer(p_text, return_tensors="pt").to(device)
        if idx == 0:
            before_logits = peft_model(**enc).logits[:, -1, :].detach().cpu().float()
        gen = peft_model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        new_ids = gen[0, enc["input_ids"].shape[1] :]
        before_texts.append(tokenizer.decode(new_ids, skip_special_tokens=True).strip())
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    latency_before_ms = ((time.perf_counter() - t0) / max(len(prompts), 1)) * 1000.0

    # 2. Merge LoRA vào base model & lưu
    merged_model = peft_model.merge_and_unload()
    os.makedirs(merged_output_dir, exist_ok=True)
    merged_model.save_pretrained(merged_output_dir)
    tokenizer.save_pretrained(merged_output_dir)
    merged_model = merged_model.to(device)
    merged_model.eval()
    merged_model.config.use_cache = True

    # 3. Sinh văn bản & đo logits SAU khi merge
    after_texts: List[str] = []
    after_logits = None
    t1 = time.perf_counter()
    for idx, p_text in enumerate(prompts):
        enc = tokenizer(p_text, return_tensors="pt").to(device)
        if idx == 0:
            after_logits = merged_model(**enc).logits[:, -1, :].detach().cpu().float()
        gen = merged_model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        new_ids = gen[0, enc["input_ids"].shape[1] :]
        after_texts.append(tokenizer.decode(new_ids, skip_special_tokens=True).strip())
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    latency_after_ms = ((time.perf_counter() - t1) / max(len(prompts), 1)) * 1000.0

    exact_matches = sum(1 for a, b in zip(before_texts, after_texts) if a == b)
    max_logit_diff = (
        float(torch.max(torch.abs(before_logits - after_logits)).item())
        if (before_logits is not None and after_logits is not None)
        else 0.0
    )

    param_stats = format_param_summary(merged_model)
    report = {
        "adapter_dir": adapter_dir,
        "merged_output_dir": merged_output_dir,
        "num_checked": len(prompts),
        "exact_text_matches": exact_matches,
        "exact_text_match_rate": (exact_matches / max(len(prompts), 1)) * 100.0,
        "all_outputs_identical": exact_matches == len(prompts),
        "max_logit_abs_diff": max_logit_diff,
        "latency_before_ms": round(latency_before_ms, 2),
        "latency_after_ms": round(latency_after_ms, 2),
        "merged_total_params": param_stats["total_params"],
        "samples": [
            {
                "guid": sample_records[i].get("guid"),
                "before_merge": before_texts[i],
                "after_merge": after_texts[i],
                "identical": before_texts[i] == after_texts[i],
            }
            for i in range(len(prompts))
        ],
    }

    print("\n=== KIỂM CHỨNG MERGE LORA ===")
    print(f"  Adapter -> Merged : {adapter_dir} -> {merged_output_dir}")
    print(f"  Khớp output text  : {exact_matches}/{len(prompts)} ({report['exact_text_match_rate']:.1f}%)")
    print(f"  Max |logit diff|  : {max_logit_diff:.2e}")
    print(f"  Độ trễ trước/sau  : {latency_before_ms:.1f} ms -> {latency_after_ms:.1f} ms / bài")

    del peft_model, merged_model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return report
