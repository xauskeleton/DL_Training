"""
Thư mục src/ chứa toàn bộ mã nguồn cốt lõi của P8 (Qwen2.5 + LoRA tóm tắt tin tức tiếng Việt):
- dataset.py      : Tải VietNews (harouzie/vietnews), cắt token, chat template Qwen & label masking (-100).
- metrics.py      : Tokenizer giữ dấu tiếng Việt, tính ROUGE-1/2/L, kiểm tra lỗi lặp/copy đầu bài.
- models.py       : Nạp Qwen2.5-0.5B/1.5B, gắn LoRA (q/v hoặc mọi lớp linear), merge & kiểm chứng.
- engine.py       : Huấn luyện qua HF Trainer + EarlyStoppingCallback + sinh greedy & đánh giá test.
- sanity_check.py : Kiểm tra mask nhãn (-100), initial loss, gradient flow & overfit 1 batch nhỏ.
- utils.py        : Cố định seed, đọc YAML/JSON, thống kê tham số, theo dõi Peak VRAM.
- visualize.py    : Vẽ phân bố độ dài token, đường cong loss, so sánh ROUGE & đánh đổi hiệu năng.
"""
