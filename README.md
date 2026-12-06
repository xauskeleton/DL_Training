# Giai đoạn 5 — P8 (`p8-qwen-lora`): Fine-tune Qwen2.5 Nhỏ bằng LoRA cho Tóm tắt Tin tức Tiếng Việt

Branch `p8-qwen-lora` triển khai đầy đủ bài **P8 — Fine-tune Qwen2.5 nhỏ bằng LoRA cho bài tóm tắt tin tức tiếng Việt** trong [lo-trinh-project-deep-learning.md](lo-trinh-project-deep-learning.md) trên bộ dữ liệu **VietNews (`harouzie/vietnews`)**, chạy **FP32** cho `Qwen2.5-0.5B-Instruct` (và có cấu hình tùy chọn FP16 cho `Qwen2.5-1.5B-Instruct`).

---

## 1. Cấu Trúc Thư Mục & Mã Nguồn

```text
DL_Training/
├── configs/
│   ├── default.yaml                         # Mặc định: Qwen2.5-0.5B LoRA r=8 (all_linear), FP32
│   ├── p8_zero_shot.yaml                    # Baseline: Qwen2.5-0.5B Zero-Shot (chưa fine-tune)
│   ├── p8_lora_r4_qv.yaml                   # LoRA rank=4, alpha=8, [q_proj, v_proj]
│   ├── p8_lora_r8_qv.yaml                   # LoRA rank=8, alpha=16, [q_proj, v_proj]
│   ├── p8_lora_r16_qv.yaml                  # LoRA rank=16, alpha=32, [q_proj, v_proj]
│   ├── p8_lora_r4_all.yaml                  # LoRA rank=4, alpha=8, mọi lớp linear
│   ├── p8_lora_r8_all.yaml                  # LoRA rank=8, alpha=16, mọi lớp linear
│   ├── p8_lora_r16_all.yaml                 # LoRA rank=16, alpha=32, mọi lớp linear
│   ├── p8_full_ft.yaml                      # Full fine-tune 0.5B (lr=2e-5, FP32)
│   └── p8_qwen1_5b_lora_r8_all_fp16.yaml    # Tùy chọn: Qwen2.5-1.5B-Instruct (base FP16 + LoRA FP32)
├── src/
│   ├── dataset.py                           # VietNews subset (3000/300/500), chat template Qwen & label masking (-100)
│   ├── metrics.py                           # VietnameseWhitespaceTokenizer (giữ dấu), ROUGE-1/2/L & error heuristics
│   ├── models.py                            # Nạp Qwen2.5, gắn LoRA (qv / all_linear), merge_and_unload & kiểm chứng
│   ├── engine.py                            # HF Trainer + EarlyStoppingCallback (val_loss), greedy generate & export 20 mẫu
│   ├── sanity_check.py                      # Kiểm tra mask -100, initial loss, grad flow & tiny-batch overfit
│   ├── utils.py                             # Seed, YAML/JSON, đếm tham số, theo dõi Peak VRAM
│   └── visualize.py                         # Biểu đồ độ dài token, loss curve, so sánh ROUGE & đánh đổi VRAM/Time
├── main.py                                  # Chạy 1 cấu hình bất kỳ + EDA / verify ROUGE / verify merge
├── run_experiments.py                       # Chạy trọn bộ hoặc theo suite (hỗ trợ song song 2×T4)
├── inference.py                             # Suy luận so sánh model gốc vs fine-tune + đo độ trễ
├── infer.py                                 # Wrapper theo đúng tên `infer.py` trong lộ trình
├── p8_qwen_lora.ipynb                       # Notebook chạy trên Kaggle (2×T4) / Colab
├── requirements.txt                         # transformers, peft, datasets, accelerate, rouge-score...
└── README.md                                # Hướng dẫn chạy lại, dự đoán trước, checklist & báo cáo
```

---

## 2. Hướng Dẫn Cài Đặt & Chạy Lại

```bash
pip install -r requirements.txt
```

### Chạy từng bước hoặc trọn bộ 1 lệnh
```bash
# 1. EDA độ dài token + kiểm chứng tokenizer ROUGE giữ dấu tiếng Việt
python run_experiments.py --suite eda

# 2. Chạy từng nhóm thí nghiệm (hoặc --suite all để chạy hết + merge + compare)
python run_experiments.py --suite baseline
python run_experiments.py --suite lora_qv
python run_experiments.py --suite lora_all
python run_experiments.py --suite full_ft
python run_experiments.py --suite merge
python run_experiments.py --suite compare

# 3. Chạy lẻ một cấu hình bất kỳ
python main.py --config configs/p8_lora_r8_all.yaml

# 4. Suy luận trên ~10 bài báo ngoài bộ dữ liệu (so sánh base vs fine-tuned)
python infer.py --input path/to/articles.json --finetuned_path outputs/checkpoints/p8_lora_r8_all/merged_model
```

---

## 3. Dữ Liệu, Prompt & Quy Mô Tham Số

- **Nguồn:** `harouzie/vietnews` trên Hugging Face (~99k train / 22k val / 22k test).
- **Tập con cố định (`subset_seed=42`):** `3.000` train / `300` validation / `500` test (lọc bỏ mẫu quá ngắn/rỗng).
- **Cắt & chuẩn hóa chuỗi:** Cắt bài báo về tối đa `640` token (nằm trong khoảng `512–768` token), ghép theo chat template của Qwen2.5 với `max_seq_length=1024`.
- **Label masking (`-100`):** Toàn bộ token thuộc system prompt, user prompt và bài báo đều gán nhãn `-100`; loss chỉ tính trên phần `abstract` + `<|im_end|>` (`eos_token`).
- **ROUGE giữ dấu tiếng Việt:** `VietnameseWhitespaceTokenizer` trong [src/metrics.py](src/metrics.py) chuẩn hóa NFC và tách từ giữ nguyên toàn bộ chữ cái Unicode có dấu (khắc phục lỗi tokenizer mặc định của `rouge_score` xóa hết dấu tiếng Việt).
- **Số tham số trên `Qwen/Qwen2.5-0.5B-Instruct` (Tổng: `494,032,768` ~ `494.03M`):**
  - `q_proj, v_proj`: `270,336` (`0.055%`, r=4) | `540,672` (`0.109%`, r=8) | `1,081,344` (`0.219%`, r=16).
  - `all_linear` (7 lớp/tầng): `2,199,552` (`0.445%`, r=4) | `4,399,104` (`0.890%`, r=8) | `8,798,208` (`1.781%`, r=16).
  - Full Fine-tune: `494,032,768` (`100%`).

---

## 4. Dự Đoán Trước Khi Chạy (Bắt Buộc Trước Khi Có Số Liệu Thực Tế)

| Cấu hình | Dự đoán trước khi chạy | Lý do dự đoán | Kết quả thực tế |
| :--- | :--- | :--- | :--- |
| **Zero-Shot (0.5B)** | ROUGE-1 thấp hơn rõ bản fine-tune, văn phong hay dài dòng hoặc trả lời theo kiểu chatbot chung | Model instruct chưa học format sapo súc tích đặc trưng của báo chí tiếng Việt (VietNews) | *(Điền sau khi chạy)* |
| **LoRA `q,v` (r=4, 8, 16)** | Vượt rõ Zero-shot về ROUGE; `r=8` hoặc `r=16` nhỉnh nhẹ hơn `r=4` | Điều chỉnh attention đủ giúp model nắm format tóm tắt và giữ trọng tâm thông tin chính | *(Điền sau khi chạy)* |
| **LoRA `all_linear` (r=4, 8, 16)** | Vượt `q,v` về ROUGE và Val Loss thấp hơn nhẹ; VRAM/thời gian tăng vừa phải | Các lớp MLP (`gate, up, down`) và `o_proj` giữ phần lớn tri thức ngữ nghĩa & diễn đạt tiếng Việt | *(Điền sau khi chạy)* |
| **Full Fine-tune (0.5B)** | ROUGE ngang hoặc chỉ nhỉnh rất nhẹ `LoRA all_linear`, nhưng **VRAM & thời gian train cao hơn nhiều**, dễ overfit nhẹ sau epoch 2 | Cập nhật 494M tham số tốn AdamW states (~8GB riêng weights+grads+states ở FP32) trên 3.000 mẫu nhỏ | *(Điền sau khi chạy)* |
| **Merge LoRA** | Output text & logits trước/sau merge **trùng khớp ~100%** (sai số dấu phẩy động rất nhỏ) | $W_0 x + \frac{\alpha}{r} B A x = (W_0 + \frac{\alpha}{r}BA)x$ về mặt toán học là tuyến tính tương đương | *(Điền sau khi chạy)* |

---

## 5. Checklist Sanity Check Trước Khi Train (Karpathy Recipe)

Tích hợp tự động trong [src/sanity_check.py](src/sanity_check.py):
- [x] **Sanity Check 0 (Prompt & Masking `-100`):** Xác nhận mọi token bài báo/prompt có `label == -100`, phần `abstract + EOS` khớp `input_ids` và in preview giải mã.
- [x] **Sanity Check 1 (Initial Loss):** Chạy 1 batch không gradient xác nhận loss ban đầu hữu hạn và dương.
- [x] **Sanity Check 2 (Grad Flow & Tiny Overfit):** Chạy thử vài bước trên batch 2 mẫu, kiểm tra gradient > 0, `zero_grad()`, loss giảm, rồi khôi phục nguyên trạng trọng số trước khi `Trainer` chạy thật.

---

## 6. Bảng Kết Quả Thực Nghiệm *(Cập nhật sau khi chạy Kaggle)*

*(Sau khi chạy `python run_experiments.py --suite compare`, dán bảng từ `outputs/results/p8_summary.md` vào đây.)*

| Cấu hình | Trainable Params | % | Val Loss | ROUGE-1 | ROUGE-2 | ROUGE-L | Avg Tok | VRAM (MB) | Train Time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Zero-Shot (0.5B) | 0 | 0.000% | — | | | | | | |
| LoRA r=4 (`q,v`) | 270,336 | 0.055% | | | | | | | |
| LoRA r=8 (`q,v`) | 540,672 | 0.109% | | | | | | | |
| LoRA r=16 (`q,v`) | 1,081,344 | 0.219% | | | | | | | |
| LoRA r=4 (`all_linear`) | 2,199,552 | 0.445% | | | | | | | |
| LoRA r=8 (`all_linear`) | 4,399,104 | 0.890% | | | | | | | |
| LoRA r=16 (`all_linear`) | 8,798,208 | 1.781% | | | | | | | |
| Full Fine-Tune (0.5B) | 494,032,768 | 100.000% | | | | | | | |

---

## 7. Câu Hỏi Kiểm Tra Trọng Tâm (P8)

- **Vì sao loss chỉ nên tính trên phần tóm tắt?** Nếu tính loss trên cả bài báo, mô hình sẽ lãng phí dung lượng học phân phối của hàng trăm token đầu vào (vốn đã được cho sẵn lúc inference) thay vì tập trung học cách tổng hợp tóm tắt; với LoRA dung lượng nhỏ điều này càng làm giảm chất lượng tóm tắt và lệch mục tiêu sinh.
- **LoRA thêm gì vào một lớp linear và vì sao khởi tạo $B = 0$?** LoRA giữ nguyên $W_0$ đóng băng và cộng thêm nhánh song song hạng thấp $\frac{\alpha}{r} B A$ ($A \in \mathbb{R}^{r \times d_{\text{in}}}$, $B \in \mathbb{R}^{d_{\text{out}} \times r}$). Khởi tạo $B = 0$ (còn $A$ ngẫu nhiên) để tại bước `0`, $\Delta W = BA = 0$ — tức mô hình giữ nguyên hành vi pretrained ban đầu và vẫn có gradient đi ngược vào $B$ ngay từ bước đầu.
- **Vì sao LoRA không làm chậm suy luận sau khi merge?** Nhờ phép phân phối của phép nhân ma trận tuyến tính, $W_0 x + \frac{\alpha}{r} B A x = \left(W_0 + \frac{\alpha}{r} B A\right) x$; sau khi cộng gộp vào $W_0$, kiến trúc mạng lúc suy luận hoàn toàn không còn nhánh phụ.
- **ROUGE đo được gì và không đo được gì?** ROUGE đo mức trùng lặp n-gram (ROUGE-1/2) và chuỗi con chung dài nhất (ROUGE-L) ở bề mặt từ ngữ; nó **không đo được** tính đúng sự thật (hallucination/bịa số liệu), diễn đạt đồng nghĩa (paraphrase), hay độ mạch lạc ngữ pháp.
- **Greedy decoding vs Sampling:** Greedy decoding (`do_sample=False`) luôn chọn token xác suất cao nhất nên ổn định, bám sát ý chính và tái lập 100% (phù hợp bài tóm tắt tin tức cần độ chính xác), nhưng đôi khi hơi cứng hoặc dễ lặp cụm từ; Sampling tạo văn phong đa dạng hơn nhưng dễ tăng nguy cơ bịa chi tiết không có trong bài báo.
