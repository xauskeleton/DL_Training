from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from src.utils import save_json

DATASET_NAME = "harouzie/vietnews"

SYSTEM_PROMPT = (
    "Bạn là trợ lý AI chuyên tóm tắt tin tức tiếng Việt ngắn gọn, chính xác và trung thực với nội dung bài báo."
)


def _clean_text(text: Any) -> str:
    if text is None:
        return ""
    return " ".join(str(text).strip().split())


def _sample_split(
    hf_split,
    target_size: int,
    seed: int,
    min_article_chars: int,
    min_abstract_chars: int,
) -> List[Dict[str, Any]]:
    """Lọc mẫu rỗng/quá ngắn rồi lấy ngẫu nhiên cố định theo seed."""
    shuffled = hf_split.shuffle(seed=seed)
    records: List[Dict[str, Any]] = []
    for row in shuffled:
        article = _clean_text(row.get("article", ""))
        abstract = _clean_text(row.get("abstract", ""))
        title = _clean_text(row.get("title", ""))
        if len(article) < min_article_chars or len(abstract) < min_abstract_chars:
            continue
        records.append(
            {
                "guid": row.get("guid", len(records)),
                "title": title,
                "abstract": abstract,
                "article": article,
            }
        )
        if len(records) >= target_size:
            break
    return records


def load_vietnews_subsets(
    train_size: int = 3000,
    val_size: int = 300,
    test_size: int = 500,
    subset_seed: int = 42,
    min_article_chars: int = 50,
    min_abstract_chars: int = 10,
    cache_dir: Optional[str] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Tải bộ dữ liệu VietNews (`harouzie/vietnews`) từ Hugging Face và trích tập con cố định:
    - Mặc định: 3.000 train / 300 validation / 500 test (seed = 42).
    """
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError(
            "Chưa cài đặt `datasets`. Hãy chạy: pip install datasets>=2.20.0"
        ) from exc

    ds = load_dataset(DATASET_NAME, cache_dir=cache_dir)
    train_records = _sample_split(
        ds["train"], train_size, subset_seed, min_article_chars, min_abstract_chars
    )
    val_records = _sample_split(
        ds["validation"], val_size, subset_seed, min_article_chars, min_abstract_chars
    )
    test_records = _sample_split(
        ds["test"], test_size, subset_seed, min_article_chars, min_abstract_chars
    )
    return train_records, val_records, test_records


def truncate_text_by_tokens(
    text: str, tokenizer, max_tokens: int
) -> str:
    """Cắt văn bản theo đúng số token (không mất ký tự tiếng Việt giữa chừng)."""
    ids = tokenizer.encode(str(text or ""), add_special_tokens=False)
    if len(ids) <= max_tokens:
        return str(text or "")
    return tokenizer.decode(ids[:max_tokens], skip_special_tokens=True).strip()


def build_prompt_messages(
    title: str,
    article: str,
    tokenizer=None,
    max_article_tokens: int = 640,
    max_title_tokens: int = 48,
) -> List[Dict[str, str]]:
    """Tạo danh sách message chuẩn ChatML của Qwen2.5 cho bài tóm tắt tin tức."""
    clean_title = _clean_text(title)
    clean_article = _clean_text(article)
    if tokenizer is not None:
        if clean_title:
            clean_title = truncate_text_by_tokens(clean_title, tokenizer, max_title_tokens)
        clean_article = truncate_text_by_tokens(clean_article, tokenizer, max_article_tokens)

    if clean_title:
        user_content = (
            "Tóm tắt bài báo sau bằng tiếng Việt ngắn gọn, giữ đúng thông tin chính:\n\n"
            f"Tiêu đề: {clean_title}\n\n"
            f"Bài báo: {clean_article}"
        )
    else:
        user_content = (
            "Tóm tắt bài báo sau bằng tiếng Việt ngắn gọn, giữ đúng thông tin chính:\n\n"
            f"{clean_article}"
        )

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def render_prompt_text(
    title: str,
    article: str,
    tokenizer,
    max_article_tokens: int = 640,
) -> str:
    """Áp dụng chat template của Qwen (`add_generation_prompt=True`) trả về chuỗi prompt hoàn chỉnh."""
    messages = build_prompt_messages(
        title=title,
        article=article,
        tokenizer=tokenizer,
        max_article_tokens=max_article_tokens,
    )
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )


class VietNewsSummarizationDataset(Dataset):
    """
    Dataset PyTorch cho bài toán tóm tắt văn bản (Causal LM):
    - Đầu vào `input_ids`: `[prompt_ids + abstract_ids + eos]`
    - Nhãn `labels`: `[-100] * len(prompt_ids) + abstract_ids + [eos]`
      -> Loss chỉ tính trên phần tóm tắt, không tính trên phần prompt/bài báo.
    """

    def __init__(
        self,
        records: List[Dict[str, Any]],
        tokenizer,
        max_seq_length: int = 1024,
        max_article_tokens: int = 640,
        max_target_tokens: int = 224,
    ):
        self.tokenizer = tokenizer
        self.max_seq_length = int(max_seq_length)
        self.max_article_tokens = int(max_article_tokens)
        self.max_target_tokens = int(max_target_tokens)
        self.samples: List[Dict[str, List[int]]] = []

        eos_id = tokenizer.eos_token_id
        if eos_id is None:
            raise ValueError("Tokenizer bắt buộc phải có `eos_token_id`.")

        # Token mở đầu lượt assistant của Qwen để giữ nguyên nếu phải cắt bớt prompt
        suffix_anchor_ids = tokenizer.encode("<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False)
        suffix_keep = max(len(suffix_anchor_ids), 8)

        for rec in records:
            prompt_text = render_prompt_text(
                title=rec.get("title", ""),
                article=rec.get("article", ""),
                tokenizer=tokenizer,
                max_article_tokens=self.max_article_tokens,
            )
            prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
            target_ids = tokenizer.encode(
                _clean_text(rec.get("abstract", "")), add_special_tokens=False
            )
            target_ids = target_ids[: max(1, self.max_target_tokens - 1)] + [eos_id]

            max_prompt_budget = max(16, self.max_seq_length - len(target_ids))
            if len(prompt_ids) > max_prompt_budget:
                head_len = max(1, max_prompt_budget - suffix_keep)
                prompt_ids = prompt_ids[:head_len] + prompt_ids[-suffix_keep:]
                prompt_ids = prompt_ids[:max_prompt_budget]

            input_ids = (prompt_ids + target_ids)[: self.max_seq_length]
            labels = ([-100] * len(prompt_ids) + target_ids)[: self.max_seq_length]
            attention_mask = [1] * len(input_ids)

            self.samples.append(
                {
                    "input_ids": input_ids,
                    "attention_mask": attention_mask,
                    "labels": labels,
                }
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, List[int]]:
        return self.samples[idx]


class CausalLMDataCollator:
    """Pad động theo batch: `input_ids` dùng `pad_token_id`, `attention_mask` dùng 0, `labels` dùng `-100`."""

    def __init__(self, pad_token_id: int):
        self.pad_token_id = int(pad_token_id)

    def __call__(self, features: List[Dict[str, List[int]]]) -> Dict[str, torch.Tensor]:
        max_len = max(len(f["input_ids"]) for f in features)
        bsz = len(features)

        input_ids = torch.full((bsz, max_len), self.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
        labels = torch.full((bsz, max_len), -100, dtype=torch.long)

        for i, feat in enumerate(features):
            seq_len = len(feat["input_ids"])
            input_ids[i, :seq_len] = torch.tensor(feat["input_ids"], dtype=torch.long)
            attention_mask[i, :seq_len] = torch.tensor(feat["attention_mask"], dtype=torch.long)
            labels[i, :seq_len] = torch.tensor(feat["labels"], dtype=torch.long)

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }


def _length_stats(lengths: List[int]) -> Dict[str, Any]:
    if not lengths:
        return {"count": 0, "min": 0, "mean": 0.0, "median": 0.0, "p90": 0.0, "p95": 0.0, "max": 0}
    arr = np.asarray(lengths, dtype=np.float64)
    return {
        "count": int(arr.size),
        "min": int(arr.min()),
        "mean": round(float(arr.mean()), 2),
        "median": round(float(np.median(arr)), 2),
        "p90": round(float(np.percentile(arr, 90)), 2),
        "p95": round(float(np.percentile(arr, 95)), 2),
        "max": int(arr.max()),
    }


def analyze_vietnews_eda(
    train_records: List[Dict[str, Any]],
    val_records: List[Dict[str, Any]],
    test_records: List[Dict[str, Any]],
    tokenizer,
    max_article_tokens: int = 640,
    max_seq_length: int = 1024,
    output_json_path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Thống kê độ dài bài báo và tóm tắt theo token trên các split của tập con VietNews.
    """
    eda: Dict[str, Any] = {
        "dataset": DATASET_NAME,
        "max_article_tokens": int(max_article_tokens),
        "max_seq_length": int(max_seq_length),
        "splits": {},
        "train_raw_article_lengths": [],
        "train_abstract_lengths": [],
        "train_total_seq_lengths": [],
    }

    for split_name, recs in [
        ("train", train_records),
        ("val", val_records),
        ("test", test_records),
    ]:
        raw_art_lens: List[int] = []
        trunc_art_lens: List[int] = []
        abs_lens: List[int] = []
        total_lens: List[int] = []

        for r in recs:
            raw_ids = tokenizer.encode(_clean_text(r["article"]), add_special_tokens=False)
            abs_ids = tokenizer.encode(_clean_text(r["abstract"]), add_special_tokens=False)
            prompt_text = render_prompt_text(
                r.get("title", ""), r["article"], tokenizer, max_article_tokens=max_article_tokens
            )
            prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)

            raw_art_lens.append(len(raw_ids))
            trunc_art_lens.append(min(len(raw_ids), max_article_tokens))
            abs_lens.append(len(abs_ids))
            total_lens.append(len(prompt_ids) + len(abs_ids) + 1)

        over_art = sum(1 for v in raw_art_lens if v > max_article_tokens)
        over_seq = sum(1 for v in total_lens if v > max_seq_length)
        eda["splits"][split_name] = {
            "num_samples": len(recs),
            "raw_article_tokens": _length_stats(raw_art_lens),
            "truncated_article_tokens": _length_stats(trunc_art_lens),
            "abstract_tokens": _length_stats(abs_lens),
            "total_seq_tokens": _length_stats(total_lens),
            "pct_articles_truncated": round((over_art / max(len(recs), 1)) * 100.0, 2),
            "pct_seq_over_max_length": round((over_seq / max(len(recs), 1)) * 100.0, 2),
        }

        if split_name == "train":
            eda["train_raw_article_lengths"] = raw_art_lens
            eda["train_abstract_lengths"] = abs_lens
            eda["train_total_seq_lengths"] = total_lens

    if output_json_path:
        save_json(eda, output_json_path)

    return eda
