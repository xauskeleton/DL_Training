import argparse
import json
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple

import torch
from tqdm.auto import tqdm

from src.dataset import render_prompt_text
from src.models import load_model_for_inference
from src.utils import get_device


def parse_args():
    parser = argparse.ArgumentParser(
        description="Inference P8: Tóm tắt bài báo tiếng Việt (so sánh model gốc vs model đã fine-tune)"
    )
    parser.add_argument("--text", type=str, default=None, help="Nội dung 1 bài báo tiếng Việt truyền trực tiếp")
    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="Đường dẫn tới 1 file .txt/.json hoặc thư mục chứa ~10 bài báo ngoài bộ dữ liệu",
    )
    parser.add_argument(
        "--base_model",
        type=str,
        default="Qwen/Qwen2.5-0.5B-Instruct",
        help="Tên model gốc trên Hugging Face",
    )
    parser.add_argument(
        "--finetuned_path",
        type=str,
        default="outputs/checkpoints/p8_lora_r8_all/merged_model",
        help="Đường dẫn adapter LoRA hoặc model đã merge / full fine-tune",
    )
    parser.add_argument("--precision", type=str, default="fp32", choices=["fp32", "fp16"])
    parser.add_argument("--max_article_tokens", type=int, default=640)
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--do_sample", action="store_true", help="Bật sampling (mặc định dùng greedy decoding)")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument(
        "--save_md",
        type=str,
        default="outputs/results/p8_external_inference.md",
        help="File Markdown lưu kết quả so sánh tóm tắt",
    )
    return parser.parse_args()


def _load_external_articles(
    text_arg: Optional[str], input_arg: Optional[str]
) -> List[Dict[str, str]]:
    if text_arg:
        return [{"name": "inline_article", "title": "", "article": text_arg.strip()}]

    if not input_arg:
        raise ValueError("Cần truyền --text hoặc --input (file .txt/.json hoặc thư mục chứa các bài báo).")

    p = Path(input_arg)
    if not p.exists():
        raise FileNotFoundError(f"Không tìm thấy đường dẫn: {input_arg}")

    articles: List[Dict[str, str]] = []
    if p.is_file():
        if p.suffix.lower() == ".json":
            with open(p, "r", encoding="utf-8") as f:
                raw = json.load(f)
            if isinstance(raw, list):
                for idx, item in enumerate(raw):
                    if isinstance(item, dict):
                        articles.append(
                            {
                                "name": str(item.get("name", f"article_{idx + 1}")),
                                "title": str(item.get("title", "")),
                                "article": str(item.get("article", "")),
                            }
                        )
                    else:
                        articles.append({"name": f"article_{idx + 1}", "title": "", "article": str(item)})
            elif isinstance(raw, dict):
                articles.append(
                    {
                        "name": str(raw.get("name", p.stem)),
                        "title": str(raw.get("title", "")),
                        "article": str(raw.get("article", "")),
                    }
                )
        else:
            articles.append({"name": p.name, "title": "", "article": p.read_text(encoding="utf-8").strip()})
        return articles

    for f_path in sorted(p.iterdir(), key=lambda x: x.name):
        if not f_path.is_file():
            continue
        if f_path.suffix.lower() == ".txt":
            raw_txt = f_path.read_text(encoding="utf-8").strip()
            lines = [ln.strip() for ln in raw_txt.splitlines() if ln.strip()]
            if len(lines) >= 2 and lines[0].lower().startswith("title:"):
                title = lines[0][6:].strip()
                body = "\n".join(lines[1:])
            else:
                title = ""
                body = raw_txt
            articles.append({"name": f_path.name, "title": title, "article": body})
        elif f_path.suffix.lower() == ".json":
            with open(f_path, "r", encoding="utf-8") as f:
                item = json.load(f)
            articles.append(
                {
                    "name": f_path.name,
                    "title": str(item.get("title", "")),
                    "article": str(item.get("article", "")),
                }
            )
    if not articles:
        raise FileNotFoundError(f"Không tìm thấy bài báo .txt/.json nào trong {input_arg}")
    return articles


@torch.no_grad()
def _summarize_list(
    model,
    tokenizer,
    articles: List[Dict[str, str]],
    device: torch.device,
    max_article_tokens: int,
    max_new_tokens: int,
    do_sample: bool,
    temperature: float,
    top_p: float,
    label: str,
) -> List[Tuple[str, float]]:
    outputs: List[Tuple[str, float]] = []
    # Warm-up 1 lượt để đo thời gian suy luận chính xác
    warm_prompt = render_prompt_text(
        articles[0]["title"], articles[0]["article"], tokenizer, max_article_tokens=max_article_tokens
    )
    warm_enc = tokenizer(warm_prompt, return_tensors="pt").to(device)
    _ = model.generate(
        **warm_enc,
        max_new_tokens=16,
        do_sample=False,
        temperature=None,
        top_p=None,
        top_k=None,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    for art in tqdm(articles, desc=f"Infer [{label}]", dynamic_ncols=True):
        prompt = render_prompt_text(
            art["title"], art["article"], tokenizer, max_article_tokens=max_article_tokens
        )
        enc = tokenizer(prompt, return_tensors="pt").to(device)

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

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        gen_ids = model.generate(**enc, **gen_kwargs)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        dt_ms = (time.perf_counter() - t0) * 1000.0

        new_ids = gen_ids[0, enc["input_ids"].shape[1] :]
        text = tokenizer.decode(new_ids, skip_special_tokens=True).strip()
        outputs.append((text, dt_ms))
    return outputs


def _resolve_finetuned_path(finetuned_path: Optional[str]) -> Optional[str]:
    """Nếu đường dẫn mặc định chưa có, tự động tìm merged_model hoặc best_model LoRA hiện có."""
    if not finetuned_path or os.path.exists(finetuned_path):
        return finetuned_path

    candidates: List[str] = []
    res_dir = Path("outputs/results")
    if res_dir.exists():
        for mv_path in sorted(res_dir.glob("*_merge_verification.json")):
            try:
                with open(mv_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                merged_dir = data.get("merged_output_dir")
                if merged_dir and os.path.exists(merged_dir):
                    candidates.append(str(merged_dir))
            except (OSError, ValueError):
                continue

    ckpt_dir = Path("outputs/checkpoints")
    if ckpt_dir.exists():
        candidates.extend(str(p) for p in sorted(ckpt_dir.glob("*/merged_model")) if p.exists())
        r8_best = ckpt_dir / "p8_lora_r8_all" / "best_model"
        if r8_best.exists():
            candidates.append(str(r8_best))
        candidates.extend(str(p) for p in sorted(ckpt_dir.glob("p8_lora_*/best_model")) if p.exists())

    if candidates:
        resolved = candidates[0]
        print(
            f"[Inference] Không thấy '{finetuned_path}', tự động chuyển sang checkpoint: {resolved}"
        )
        return resolved

    return finetuned_path


def main() -> None:
    args = parse_args()
    device = get_device()
    articles = _load_external_articles(args.text, args.input)

    # 1. Model gốc (zero-shot)
    base_model, base_tok = load_model_for_inference(
        base_model_name=args.base_model,
        model_or_adapter_path=None,
        precision=args.precision,
        device=device,
    )
    base_outs = _summarize_list(
        base_model,
        base_tok,
        articles,
        device=device,
        max_article_tokens=args.max_article_tokens,
        max_new_tokens=args.max_new_tokens,
        do_sample=args.do_sample,
        temperature=args.temperature,
        top_p=args.top_p,
        label="Base Zero-Shot",
    )
    del base_model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 2. Model đã fine-tune (nếu có)
    resolved_ft_path = _resolve_finetuned_path(args.finetuned_path)
    ft_outs: Optional[List[Tuple[str, float]]] = None
    if resolved_ft_path and os.path.exists(resolved_ft_path):
        ft_model, ft_tok = load_model_for_inference(
            base_model_name=args.base_model,
            model_or_adapter_path=resolved_ft_path,
            precision=args.precision,
            device=device,
        )
        ft_outs = _summarize_list(
            ft_model,
            ft_tok,
            articles,
            device=device,
            max_article_tokens=args.max_article_tokens,
            max_new_tokens=args.max_new_tokens,
            do_sample=args.do_sample,
            temperature=args.temperature,
            top_p=args.top_p,
            label="Fine-tuned",
        )
        del ft_model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    else:
        print(f"[Cảnh báo] Không tìm thấy checkpoint fine-tuned tại: {resolved_ft_path}")

    md_lines = ["# So sánh Inference Tóm tắt Tin tức Tiếng Việt (Base vs Fine-tuned)\n"]
    for idx, art in enumerate(articles):
        b_text, b_ms = base_outs[idx]
        print("\n" + "-" * 72)
        print(f"[{idx + 1}/{len(articles)}] {art['name']}" + (f" | {art['title']}" if art["title"] else ""))
        print(f"  Base ({b_ms:.1f} ms)      : {b_text}")
        md_lines.append(f"## {idx + 1}. {art['name']}")
        if art["title"]:
            md_lines.append(f"- **Tiêu đề:** {art['title']}")
        md_lines.append(f"- **Model gốc ({b_ms:.1f} ms):** {b_text}")

        if ft_outs is not None:
            f_text, f_ms = ft_outs[idx]
            print(f"  Fine-tuned ({f_ms:.1f} ms): {f_text}")
            md_lines.append(f"- **Model fine-tune ({f_ms:.1f} ms):** {f_text}")
        md_lines.append("")

    base_avg_ms = sum(ms for _, ms in base_outs) / len(base_outs)
    print(f"\n[Thời gian trung bình] Base: {base_avg_ms:.1f} ms/bài", end="")
    if ft_outs is not None:
        ft_avg_ms = sum(ms for _, ms in ft_outs) / len(ft_outs)
        print(f" | Fine-tuned: {ft_avg_ms:.1f} ms/bài")
    else:
        print("")

    if args.save_md:
        parent = os.path.dirname(args.save_md)
        if parent:
            Path(parent).mkdir(parents=True, exist_ok=True)
        with open(args.save_md, "w", encoding="utf-8") as f:
            f.write("\n".join(md_lines))
        print(f"[Inference] Đã lưu báo cáo tại: {args.save_md}")


if __name__ == "__main__":
    main()
