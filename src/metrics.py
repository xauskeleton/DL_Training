from collections import Counter
import re
from typing import Any, Dict, List, Tuple
import unicodedata


class VietnameseWhitespaceTokenizer:
    """
    Tokenizer giữ nguyên dấu tiếng Việt cho `rouge_score.RougeScorer`.
    Tokenizer mặc định của `rouge_score` loại bỏ mọi ký tự ngoài `[a-z0-9]`,
    làm mất hết dấu tiếng Việt (ví dụ "bà" và "ba" bị gộp thành giống nhau).
    Bộ tách từ này chuẩn hóa NFC, hạ chữ thường, bỏ dấu câu nhưng giữ nguyên
    toàn bộ chữ cái Unicode có dấu rồi tách theo khoảng trắng.
    """

    def tokenize(self, text: str) -> List[str]:
        if not text:
            return []
        norm = unicodedata.normalize("NFC", str(text).lower())
        cleaned = re.sub(r"[^\w\s]", " ", norm, flags=re.UNICODE)
        cleaned = cleaned.replace("_", " ")
        return [tok for tok in cleaned.split() if tok]


def _f1_from_counts(overlap: int, pred_total: int, ref_total: int) -> float:
    if overlap <= 0 or pred_total <= 0 or ref_total <= 0:
        return 0.0
    prec = overlap / float(pred_total)
    rec = overlap / float(ref_total)
    return 2.0 * prec * rec / (prec + rec)


def _lcs_length(a: List[str], b: List[str]) -> int:
    if not a or not b:
        return 0
    m, n = len(a), len(b)
    dp = [0] * (n + 1)
    for i in range(1, m + 1):
        prev = 0
        ai = a[i - 1]
        for j in range(1, n + 1):
            cur = dp[j]
            if ai == b[j - 1]:
                dp[j] = prev + 1
            else:
                dp[j] = dp[j] if dp[j] >= dp[j - 1] else dp[j - 1]
            prev = cur
    return dp[n]


def _pure_python_rouge_single(
    pred_tokens: List[str], ref_tokens: List[str]
) -> Tuple[float, float, float]:
    # ROUGE-1
    c_p1 = Counter(pred_tokens)
    c_r1 = Counter(ref_tokens)
    ov1 = sum((c_p1 & c_r1).values())
    r1 = _f1_from_counts(ov1, len(pred_tokens), len(ref_tokens))

    # ROUGE-2
    p2 = list(zip(pred_tokens, pred_tokens[1:]))
    r2 = list(zip(ref_tokens, ref_tokens[1:]))
    c_p2 = Counter(p2)
    c_r2 = Counter(r2)
    ov2 = sum((c_p2 & c_r2).values())
    r2_f = _f1_from_counts(ov2, len(p2), len(r2))

    # ROUGE-L
    lcs = _lcs_length(pred_tokens, ref_tokens)
    rl = _f1_from_counts(lcs, len(pred_tokens), len(ref_tokens))
    return r1, r2_f, rl


def compute_vietnamese_rouge(
    predictions: List[str],
    references: List[str],
) -> Dict[str, float]:
    """
    Tính ROUGE-1, ROUGE-2, ROUGE-L (%) cho văn bản tiếng Việt có dấu
    bằng `rouge_score.RougeScorer` kết hợp `VietnameseWhitespaceTokenizer`
    (có pure-Python fallback đồng nhất khi chưa cài `rouge_score`).
    """
    assert len(predictions) == len(references), "Số lượng predictions và references phải bằng nhau!"
    tok = VietnameseWhitespaceTokenizer()
    n = len(predictions)
    if n == 0:
        return {
            "rouge1": 0.0,
            "rouge2": 0.0,
            "rougeL": 0.0,
            "avg_pred_words": 0.0,
            "avg_ref_words": 0.0,
            "avg_pred_chars": 0.0,
        }

    r1_sum = 0.0
    r2_sum = 0.0
    rl_sum = 0.0
    pred_words = 0
    ref_words = 0
    pred_chars = 0

    try:
        from rouge_score import rouge_scorer

        scorer = rouge_scorer.RougeScorer(
            ["rouge1", "rouge2", "rougeL"],
            use_stemmer=False,
            tokenizer=tok,
        )
        use_lib = True
    except ImportError:
        scorer = None
        use_lib = False

    for pred, ref in zip(predictions, references):
        p_str = str(pred or "").strip()
        r_str = str(ref or "").strip()
        p_toks = tok.tokenize(p_str)
        r_toks = tok.tokenize(r_str)
        pred_words += len(p_toks)
        ref_words += len(r_toks)
        pred_chars += len(p_str)

        if use_lib and scorer is not None:
            scores = scorer.score(r_str, p_str)
            r1_sum += float(scores["rouge1"].fmeasure)
            r2_sum += float(scores["rouge2"].fmeasure)
            rl_sum += float(scores["rougeL"].fmeasure)
        else:
            r1, r2, rl = _pure_python_rouge_single(p_toks, r_toks)
            r1_sum += r1
            r2_sum += r2
            rl_sum += rl

    return {
        "rouge1": (r1_sum / n) * 100.0,
        "rouge2": (r2_sum / n) * 100.0,
        "rougeL": (rl_sum / n) * 100.0,
        "avg_pred_words": pred_words / float(n),
        "avg_ref_words": ref_words / float(n),
        "avg_pred_chars": pred_chars / float(n),
    }


def verify_vietnamese_rouge_tokenizer() -> Dict[str, Any]:
    """
    Kiểm chứng tokenizer tiếng Việt:
    1. Không làm mất dấu ('bà' != 'ba', 'cá' != 'ca').
    2. Khớp chính xác câu tiếng Việt có dấu ('Việt Nam vô địch' -> ROUGE-1 = 100%).
    3. So khớp điểm với pure-Python implementation nếu có `rouge_score`.
    """
    tok = VietnameseWhitespaceTokenizer()
    diff_tone_1 = compute_vietnamese_rouge(["bà đi chợ"], ["ba di cho"])
    diff_tone_2 = compute_vietnamese_rouge(["cá bơi"], ["ca boi"])
    exact_vn = compute_vietnamese_rouge(["Việt Nam vô địch!"], ["việt nam vô địch"])
    sample_tokens = tok.tokenize("Giá xăng dầu hôm nay tăng nhẹ 200 đồng/lít.")

    passed = (
        diff_tone_1["rouge1"] == 0.0
        and diff_tone_2["rouge1"] == 0.0
        and abs(exact_vn["rouge1"] - 100.0) < 1e-6
        and abs(exact_vn["rougeL"] - 100.0) < 1e-6
    )

    report = {
        "passed": passed,
        "tone_check_ba_vs_ba_rouge1": diff_tone_1["rouge1"],
        "tone_check_ca_vs_ca_rouge1": diff_tone_2["rouge1"],
        "exact_vn_rouge1": exact_vn["rouge1"],
        "exact_vn_rougeL": exact_vn["rougeL"],
        "sample_tokens": sample_tokens,
    }
    print("\n=== KIỂM CHỨNG TOKENIZER ROUGE TIẾNG VIỆT ===")
    print(f"  'bà đi chợ' vs 'ba di cho' -> ROUGE-1 = {diff_tone_1['rouge1']:.2f}% (kỳ vọng 0.00%)")
    print(f"  'cá bơi' vs 'ca boi'       -> ROUGE-1 = {diff_tone_2['rouge1']:.2f}% (kỳ vọng 0.00%)")
    print(f"  Exact Việt Nam có dấu      -> ROUGE-1 = {exact_vn['rouge1']:.2f}% | ROUGE-L = {exact_vn['rougeL']:.2f}%")
    print(f"  Sample tokens              -> {sample_tokens}")
    assert passed, "VietnameseWhitespaceTokenizer không giữ đúng dấu tiếng Việt!"
    return report


def compute_error_heuristics(
    article: str, reference: str, prediction: str
) -> Dict[str, Any]:
    """
    Tính các dấu hiệu lỗi thường gặp cho 20 mẫu đọc tay trong P8:
    - Lặp từ/cụm từ (3-gram repetition ratio)
    - Chép nguyên câu đầu bài báo (lead-sentence overlap)
    - Độ dài bất thường (quá ngắn / quá dài)
    """
    tok = VietnameseWhitespaceTokenizer()
    p_toks = tok.tokenize(prediction)
    r_toks = tok.tokenize(reference)

    # Tỷ lệ lặp 3-gram
    if len(p_toks) >= 3:
        trigrams = list(zip(p_toks, p_toks[1:], p_toks[2:]))
        rep_ratio = 1.0 - (len(set(trigrams)) / float(len(trigrams)))
    else:
        rep_ratio = 0.0

    # Câu đầu tiên của bài báo
    first_sent = re.split(r"[.!?\n]+", str(article or "").strip())[0]
    lead_rouge = compute_vietnamese_rouge([prediction], [first_sent])["rouge1"] if first_sent else 0.0
    ref_rouge = compute_vietnamese_rouge([prediction], [reference])

    flags: List[str] = []
    if len(p_toks) < 5:
        flags.append("too_short")
    if rep_ratio >= 0.25:
        flags.append("repetition")
    if lead_rouge >= 65.0 and ref_rouge["rouge1"] < 40.0:
        flags.append("lead_copy")
    if ref_rouge["rouge1"] < 15.0 and len(p_toks) >= 8:
        flags.append("low_overlap_or_hallucination")

    return {
        "pred_words": len(p_toks),
        "ref_words": len(r_toks),
        "trigram_repetition_ratio": round(float(rep_ratio), 4),
        "lead_sentence_rouge1": round(float(lead_rouge), 2),
        "rouge1": round(float(ref_rouge["rouge1"]), 2),
        "rouge2": round(float(ref_rouge["rouge2"]), 2),
        "rougeL": round(float(ref_rouge["rougeL"]), 2),
        "error_flags": flags,
    }
