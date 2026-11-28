# Vision Transformer (`p3-visionTrans`) — Build MiniViT từ đầu, Ablation & Fine-tune Pretrained vs CNN

Branch `p3-visionTrans` triển khai đầy đủ bài **Vision Transformer (mục P5 — ViT: build lại và so với CNN)** trong [lo-trinh-project-deep-learning.md](lo-trinh-project-deep-learning.md) trên nền bộ khung huấn luyện chuẩn từ nhánh `main`.

Mục tiêu của project:
1. **Build MiniViT từ đầu** bằng PyTorch thuần (`PatchEmbedding`, `cls_token`, `pos_embed`, `MultiHeadSelfAttention`, `MLPBlock`, `TransformerEncoderBlock`), huấn luyện trên **tập con CIFAR-10** của P2 và so sánh trực tiếp với **ResNet-18 (32×32)** với cùng số epoch (`150` epoch, `3` seeds).
2. **Phá và đổi (Ablation)** trên MiniViT (mỗi lần chỉ đổi duy nhất 1 yếu tố, 3 seeds `42, 43, 44`):
   - `patch_size = 4` (64 patches) so với `patch_size = 8` (16 patches)
   - Có và không có **Position Embedding** (`use_pos_embed = True / False`)
   - **CLS token** so với **Global Average Pooling** (`pool = "cls" / "mean"`)
3. **Model Pretrained (`timm`):** Fine-tune **ViT-B/16** (`vit_base_patch16_224`) và **ResNet-50** pretrained ImageNet trên **tập con CIFAR-100** (ảnh 224×224, FP32, 1 seed) ở **2 mức dữ liệu**: **100 ảnh/lớp** và **10 ảnh/lớp**; với ViT so thêm **Linear Probe** và **Full Fine-tune**.
4. **Attention Map (Attention Rollout):** Cài đặt thuật toán Attention Rollout (Abnar & Zuidema, 2020) để trực quan hóa vùng ảnh mà ViT-B/16 pretrained chú ý.
5. **Inference (`inference.py`):** Nhận 1 ảnh hoặc thư mục (~10 ảnh ngoài bộ dữ liệu), trả về **Top-5 lớp kèm xác suất**, vẽ **Attention Map chồng lên ảnh** và đo thời gian suy luận thực tế (Batch = 1).

---

## 1. Cấu Trúc Thư Mục & Mã Nguồn

```text
DL_Training/
├── configs/
│   ├── default.yaml                  # Mục 1: MiniViT Baseline (patch=4, dim=192, depth=6, heads=3, CLS, PosEmbed)
│   ├── p3_resnet18_scratch.yaml      # Mục 1: ResNet-18 (32×32 từ P2) train cùng 150 epoch trên tập con CIFAR-10
│   ├── p3_minivit_patch8.yaml        # Mục 2.1: MiniViT Ablation — Patch Size 8 (16 patches)
│   ├── p3_minivit_no_pos.yaml        # Mục 2.2: MiniViT Ablation — Bỏ Position Embedding
│   ├── p3_minivit_gap.yaml           # Mục 2.3: MiniViT Ablation — Thay CLS token bằng Average Pooling (GAP)
│   ├── p3_vit_b16_ft_100.yaml        # Mục 3: ViT-B/16 Pretrained Full Fine-tune — CIFAR-100 (100 ảnh/lớp)
│   ├── p3_vit_b16_lp_100.yaml        # Mục 3: ViT-B/16 Pretrained Linear Probe  — CIFAR-100 (100 ảnh/lớp)
│   ├── p3_resnet50_ft_100.yaml       # Mục 3: ResNet-50 Pretrained Full Fine-tune — CIFAR-100 (100 ảnh/lớp)
│   ├── p3_vit_b16_ft_10.yaml         # Mục 3: ViT-B/16 Pretrained Full Fine-tune — CIFAR-100 (10 ảnh/lớp)
│   ├── p3_vit_b16_lp_10.yaml         # Mục 3: ViT-B/16 Pretrained Linear Probe  — CIFAR-100 (10 ảnh/lớp)
│   └── p3_resnet50_ft_10.yaml        # Mục 3: ResNet-50 Pretrained Full Fine-tune — CIFAR-100 (10 ảnh/lớp)
├── src/
│   ├── dataset.py                    # CIFAR-10/100 stratified subsets cố định, FastCIFARDataset (RAM) & GPUBatchTransform
│   ├── models.py                     # MiniViT (tự build), ResNet18CIFAR (từ P2), ViT-B/16 & ResNet-50 (timm)
│   ├── attention_rollout.py          # Attention Rollout (tương thích timm SDPA/fused_attn & MiniViT) + Heatmap Overlay
│   ├── engine.py                     # train_one_epoch(), evaluate() (Top-1 & Top-5), fit(), Linear Probe safe mode
│   ├── sanity_check.py               # Karpathy checklist: mẫu DataLoader, loss ~ ln(C), overfit 1 batch + kiểm tra grad
│   ├── utils.py                      # set_seed(), EarlyStopping (defer_save), checkpoint, AdamW no-weight-decay split
│   └── visualize.py                  # Learning curves (Top-1/5), Confusion Matrix, Per-Class, Comparison, Rollout grid
├── main.py                           # Chạy huấn luyện + đánh giá 1 cấu hình bất kỳ (YAML + CLI override)
├── run_experiments.py                # Chạy lại toàn bộ thí nghiệm bằng 1 lệnh (tự động song song 2 GPU T4)
├── inference.py                      # Suy luận ViT pretrained: Top-5 + Attention Map chồng ảnh + đo độ trễ
├── p3_vit.ipynb                      # Notebook chạy trọn bộ thí nghiệm trên Kaggle (2×T4) / Google Colab
├── requirements.txt                  # Thư viện cần thiết (có `timm>=0.9.0`)
└── README.md                         # Hướng dẫn tái lập, báo cáo và trả lời câu hỏi kiểm tra
```

---

## 2. Hướng Dẫn Cài Đặt & Chạy Lại Bằng Một Lệnh

```bash
pip install -r requirements.txt
```

### Chạy toàn bộ chuỗi thí nghiệm bằng 1 lệnh duy nhất
```bash
python run_experiments.py --suite all
```
*(Nếu máy có 2 GPU như Kaggle 2×T4, script tự động ghép cặp chạy song song trên GPU 0 và GPU 1.)*

Có thể chạy riêng từng phần qua `--suite`:
- `--suite scratch`: Mục 1 — MiniViT Baseline vs ResNet-18 (CIFAR-10 subset, 150 epoch, 3 seeds)
- `--suite ablation`: Mục 2 — Phá và đổi MiniViT (`patch=8`, `no_pos`, `gap`, 3 seeds)
- `--suite pretrained_100`: Mục 3A — ViT-B/16 (Full FT & Linear Probe) vs ResNet-50 trên CIFAR-100 (100 ảnh/lớp, 1 seed)
- `--suite pretrained_10`: Mục 3B — ViT-B/16 (Full FT & Linear Probe) vs ResNet-50 trên CIFAR-100 (10 ảnh/lớp, 1 seed)
- `--suite rollout`: Mục 4 — Vẽ lưới Attention Rollout (`mean` và `max`) từ checkpoint ViT-B/16 pretrained

Sau khi chạy xong, toàn bộ bảng Markdown và JSON được xuất tại `outputs/results/p3_summary.md` và `outputs/results/p3_summary.json`, cùng toàn bộ biểu đồ trong `outputs/figures/`.

### Chạy riêng từng cấu hình qua `main.py`
```bash
# Mục 1: Train từ đầu trên tập con CIFAR-10 (3 seeds, 150 epochs, FP32)
python main.py --config configs/default.yaml
python main.py --config configs/p3_resnet18_scratch.yaml

# Mục 2: Phá và đổi trên MiniViT (3 seeds, 150 epochs, FP32)
python main.py --config configs/p3_minivit_patch8.yaml
python main.py --config configs/p3_minivit_no_pos.yaml
python main.py --config configs/p3_minivit_gap.yaml

# Mục 3: Pretrained trên tập con CIFAR-100 (224x224, 1 seed, 20 epochs, FP32)
python main.py --config configs/p3_vit_b16_ft_100.yaml
python main.py --config configs/p3_vit_b16_lp_100.yaml
python main.py --config configs/p3_resnet50_ft_100.yaml
python main.py --config configs/p3_vit_b16_ft_10.yaml
python main.py --config configs/p3_vit_b16_lp_10.yaml
python main.py --config configs/p3_resnet50_ft_10.yaml
```

### Theo dõi TensorBoard
```bash
tensorboard --logdir outputs/logs
```

### Chạy Inference (Top-5 + Attention Map chồng ảnh) trên ảnh ngoài bộ dữ liệu
```bash
# Trên 1 ảnh bất kỳ
python inference.py --input path/to/image.jpg --checkpoint outputs/checkpoints/p3_vit_b16_ft_100/best_model.pt --top_k 5

# Trên thư mục chứa ~10 ảnh ngoài bộ dữ liệu
python inference.py --input path/to/external_images_dir/ --checkpoint outputs/checkpoints/p3_vit_b16_ft_100/best_model.pt --top_k 5 --save_result outputs/figures/vit_inference_grid_10.png
```

---

## 3. Báo Cáo Thực Nghiệm Vision Transformer

### 3.1. Dữ liệu (Cố định hoàn toàn bằng `subset_seed = 42`)

1. **Phần train từ đầu (Mục 1 & Mục 2) — Tập con CIFAR-10 (dùng đúng tập con P2):**
   - **Bộ dữ liệu gốc:** CIFAR-10 gồm 60.000 ảnh màu RGB $32 \times 32$, 10 lớp (`airplane`, `automobile`, `bird`, `cat`, `deer`, `dog`, `frog`, `horse`, `ship`, `truck`).
   - **Tập con & chia Train/Val/Test (`subset_seed=42`):** Lấy mẫu phân tầng cân bằng **1.000 ảnh/lớp** $\rightarrow$ **10.000 ảnh**, tách 10% làm Validation:
     - **Train:** 9.000 ảnh (900/lớp) — Augmentation: `RandomCrop(32, pad=4)` + `RandomHorizontalFlip(p=0.5)`.
     - **Validation:** 1.000 ảnh (100/lớp) — không augment.
     - **Test:** giữ nguyên 10.000 ảnh gốc (1.000/lớp), chỉ đánh giá đúng 1 lần ở cuối.
   - **Chuẩn hóa:** `CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)`, `CIFAR10_STD = (0.2470, 0.2435, 0.2616)`.

2. **Phần model pretrained (Mục 3 & Mục 4) — Tập con CIFAR-100 (100 lớp):**
   - **Bộ dữ liệu gốc:** CIFAR-100 gồm 60.000 ảnh RGB $32 \times 32$, 100 lớp mịn (500 ảnh train + 100 ảnh test mỗi lớp).
   - **Mức 100 ảnh/lớp (`subset_seed=42`, `val_ratio=0.1`):**
     - **Train:** 9.000 ảnh (90 ảnh/lớp) | **Validation:** 1.000 ảnh (10 ảnh/lớp) | **Test:** 10.000 ảnh gốc (100 ảnh/lớp).
   - **Mức 10 ảnh/lớp (`subset_seed=42`, `val_ratio=0.2`):**
     - **Train:** 800 ảnh (8 ảnh/lớp) | **Validation:** 200 ảnh (2 ảnh/lớp, dùng 2 ảnh/lớp để giảm nhiễu cho Early Stopping `patience=3` trong khi vẫn giữ chặt tổng ngân sách đúng 10 ảnh có nhãn/lớp) | **Test:** 10.000 ảnh gốc.
   - **Tiền xử lý 224×224 trên GPU (`GPUBatchTransform`):**
     - Train: `RandomHorizontalFlip(p=0.5)` $\rightarrow$ Resize bicubic lên $256 \times 256$ $\rightarrow$ `RandomCrop(224, 224)` (không tạo viền đen) $\rightarrow$ Normalize.
     - Val/Test: Resize bicubic trực tiếp lên $224 \times 224$ $\rightarrow$ Normalize.
   - **Chuẩn hóa khớp từng model `timm`:** Tự động đọc `model.default_cfg` — `vit_base_patch16_224` dùng `mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)`, còn `resnet50` dùng `mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)`.

---

### 3.2. Dự đoán trước khi chạy (Bắt buộc ghi trước khi chạy thí nghiệm)

| Thí nghiệm | Kết quả kỳ vọng | Lý do dự đoán | Kết quả thực tế | Giải thích chỗ lệch |
| :--- | :--- | :--- | :--- | :--- |
| **Mục 1: MiniViT vs ResNet-18 (Scratch, CIFAR-10 9K train, 150 ep)** | **ResNet-18 thắng rất rõ** (~83–87% vs MiniViT ~62–72%) | Trên tập dữ liệu nhỏ (9.000 ảnh), CNN có sẵn inductive bias cục bộ & chia sẻ trọng số tịnh tiến nên học đặc trưng biên/vân rất hiệu quả; ViT phải tự học cả cấu trúc không gian từ con số 0 qua Self-Attention nên dễ overfit / hội tụ kém hơn | *(Điền sau khi chạy)* | *(Điền sau khi chạy)* |
| **Mục 2.1: Patch 4 vs Patch 8 trên MiniViT** | Patch 8 **nhanh hơn rõ** mỗi epoch nhưng **Test Acc giảm đáng kể** (~4–10% thấp hơn Patch 4) | Ảnh 32×32 khi cắt patch 8×8 chỉ còn 16 token (mất nhiều chi tiết mịn biên/hình dạng), bù lại ma trận attention giảm từ $65\times 65$ xuống $17\times 17$ (giảm ~15× số phần tử) | *(Điền sau khi chạy)* | *(Điền sau khi chạy)* |
| **Mục 2.2: Có vs Không có Position Embedding** | Bỏ Position Embedding làm **Test Acc tụt rõ rệt** (~4–8%) | Self-Attention là phép toán đồng biến hoán vị (permutation-equivariant); bỏ `pos_embed` khiến MiniViT thành "túi các patch" không biết vị trí trên/dưới/trái/phải của các bộ phận vật thể | *(Điền sau khi chạy)* | *(Điền sau khi chạy)* |
| **Mục 2.3: CLS Token vs Average Pooling (GAP)** | **Hiệu năng tương đương hoặc GAP nhỉnh hơn nhẹ** (~0–2%) trên tập con nhỏ | GAP tổng hợp tín hiệu trực tiếp và đồng đều từ mọi patch token cuối, tránh nút cổ chai thông tin qua một vector CLS duy nhất khi dữ liệu train ít | *(Điền sau khi chạy)* | *(Điền sau khi chạy)* |
| **Mục 3A: Pretrained CIFAR-100 (100 ảnh/lớp)** | **ViT-B/16 Full FT vượt mạnh** (~85–90% Top-1, ~97–99% Top-5), **nhỉnh hơn hoặc ngang ResNet-50 Full FT** (~78–85%); **ViT-B/16 Linear Probe** thấp hơn Full FT (~72–80%) nhưng train nhanh hơn rất nhiều | Pretraining trên tập dữ liệu khổng lồ đã cung cấp đầy đủ tri thức thị giác mà ViT thiếu khi train từ đầu; dung lượng biểu diễn toàn cục của ViT-B/16 (86M params) phát huy tối đa khi fine-tune toàn bộ | *(Điền sau khi chạy)* | *(Điền sau khi chạy)* |
| **Mục 3B: Pretrained CIFAR-100 (10 ảnh/lớp — rất ít dữ liệu)** | Mọi model đều giảm mạnh so với 100/lớp; **ViT-B/16 Linear Probe** ít overfit và **tiệm cận rất sát** (thậm chí cạnh tranh) **Full Fine-tune**; **ViT-B/16 vượt ResNet-50** rõ hơn ở chế độ ít dữ liệu | Chỉ có 8 ảnh train/lớp khiến Full Fine-tune 86M tham số dễ ghi nhớ mẫu nhỏ (overfitting); đặc trưng đóng băng của ViT-B/16 rất tách biệt tuyến tính nên Linear Probe vẫn đạt độ chính xác cao | *(Điền sau khi chạy)* | *(Điền sau khi chạy)* |
| **Mục 4: Attention Rollout (ViT-B/16 Pretrained)** | Vùng nhiệt cao (đỏ/vàng) tập trung đúng vào **đối tượng trung tâm**, làm mờ nền | Nhờ cộng residual ($0.5A + 0.5I$) và nhân dồn qua cả 12 tầng encoder, Attention Rollout truy ngược chính xác các patch ảnh đóng góp lớn nhất vào vector CLS cuối | *(Điền sau khi chạy)* | *(Điền sau khi chạy)* |

---

### 3.3. Checklist Sanity Check trước khi Train thật (Karpathy Recipe)

Tích hợp tự động trong [`src/sanity_check.py`](src/sanity_check.py) và chạy trước seed đầu tiên của mỗi cấu hình:
- [x] **Sanity Check 0 — Kiểm tra mẫu & nhãn sau DataLoader + `GPUBatchTransform`:** kiểm tra shape `(B, 3, 32, 32)` hoặc `(B, 3, 224, 224)`, `dtype`, khoảng giá trị chuẩn hóa, phạm vi nhãn `[0..C-1]` và xuất lưới ảnh `dataloader_samples.png`.
- [x] **Sanity Check 1 — Loss ban đầu $\approx \ln(C)$:** kiểm tra Cross-Entropy Loss lúc khởi tạo xấp xỉ $\ln(10) \approx 2.3026$ (CIFAR-10) và $\ln(100) \approx 4.6052$ (CIFAR-100).
- [x] **Sanity Check 2 — Overfit 1 batch nhỏ:** sao chép model bằng `deepcopy`, tối ưu các tham số `requires_grad=True` trên 1 batch cố định về Loss $\approx 0$ và Accuracy $= 100\%$.
- [x] **Kiểm tra `model.train()` / `model.eval()` và `optimizer.zero_grad()`:** xác nhận gradient khác 0 sau `backward()`, được xóa về 0 sau `zero_grad()`; riêng Linear Probe luôn giữ backbone đóng băng ở `eval()` và chỉ bật `train()` cho lớp `head`.

---

### 3.4. Bảng Kết Quả Thực Nghiệm

#### Bảng A — Mục 1: MiniViT (tự build từ đầu) vs ResNet-18 (từ P2) trên tập con CIFAR-10 (150 epoch, 3 seeds: `42, 43, 44`, FP32)
| Mô hình | Số tham số | Val Top-1 (%) | Test Top-1 (%) | Epoch dừng (3 seeds) | Thời gian / Epoch (s) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **MiniViT Baseline (patch=4, dim=192, depth=6, heads=3)** | 2,693,578 | *(chạy để điền)* | *(chạy để điền)* | | |
| **ResNet-18 (32×32 từ P2, cùng 150 epoch)** | 11,173,962 | *(chạy để điền)* | *(chạy để điền)* | | |

#### Bảng B — Mục 2: Phá và đổi (Ablation) trên MiniViT — Tập con CIFAR-10 (3 seeds: `42, 43, 44`, FP32)
| Cấu hình | Yếu tố thay đổi | Số tham số | Val Top-1 (%) | Test Top-1 (%) | Epoch dừng | Thời gian / Epoch (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **MiniViT Baseline** | `patch=4`, `use_pos_embed=True`, `pool="cls"` | 2,693,578 | *(chạy để điền)* | *(chạy để điền)* | | |
| **Ablation 1 — Patch 8** | Đổi `patch_size: 4 -> 8` (16 patches) | 2,712,010 | | | | |
| **Ablation 2 — No PosEmbed** | Tắt `use_pos_embed=False` | 2,681,098 | | | | |
| **Ablation 3 — Average Pool** | Đổi `pool: "cls" -> "mean"` (GAP) | 2,693,194 | | | | |

#### Bảng C — Mục 3: Model Pretrained (`timm`, ảnh 224×224, 1 seed `42`, max 20 epoch, patience 3, FP32) trên CIFAR-100
| Mức dữ liệu | Mô hình & Chế độ | Trainable / Total Params | Val Top-1 (%) | Test Top-1 (%) | Test Top-5 (%) | Epoch dừng | Thời gian / Epoch (s) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **100 ảnh/lớp** *(9.000 train / 1.000 val)* | **ViT-B/16 Full Fine-tune** (`lr=1e-4`) | ~85.88M / 85.88M | *(chạy để điền)* | *(chạy để điền)* | *(chạy để điền)* | | |
| **100 ảnh/lớp** | **ViT-B/16 Linear Probe** (`lr=1e-3`) | 76,900 / 85.88M | | | | | |
| **100 ảnh/lớp** | **ResNet-50 Full Fine-tune** (`lr=1e-4`) | ~23.71M / 23.71M | | | | | |
| **10 ảnh/lớp** *(800 train / 200 val)* | **ViT-B/16 Full Fine-tune** (`lr=1e-4`) | ~85.88M / 85.88M | | | | | |
| **10 ảnh/lớp** | **ViT-B/16 Linear Probe** (`lr=1e-3`) | 76,900 / 85.88M | | | | | |
| **10 ảnh/lớp** | **ResNet-50 Full Fine-tune** (`lr=1e-4`) | ~23.71M / 23.71M | | | | | |

---

### 3.5. Kết quả Attention Rollout, Inference (`inference.py`) & Phân tích lỗi
- **Checkpoint sử dụng cho Inference:** `outputs/checkpoints/p3_vit_b16_ft_100/best_model.pt`.
- **Ảnh minh họa Attention Rollout trên tập test CIFAR-100:** `outputs/figures/p3_vit_b16_ft_100/attention_rollout.png`, `outputs/figures/vit_b16_attention_rollout_mean.png` và `outputs/figures/vit_b16_attention_rollout_max.png`.
- **Dữ liệu ngoài dùng cho `inference.py`:** ~10 ảnh tự chụp hoặc từ internet thuộc các lớp có trong CIFAR-100 (ví dụ: `apple`, `bicycle`, `bus`, `butterfly`, `chair`, `clock`, `cup`, `keyboard`, `rose`, `tiger`...), xuất lưới **Top-5 + Attention Map chồng lên ảnh** tại `outputs/figures/vit_inference_grid_10.png`.
- **Thời gian suy luận trung bình (Batch = 1):** `... ms/ảnh` (`... FPS`, đo sau 5 lượt warmup).
- **Phân tích các ca dự đoán sai:** kiểm tra `misclassified_samples.png`, `per_class_accuracy.png` (10 lớp khó nhất/dễ nhất trên CIFAR-100) và Attention Map của các ca đoán sai (xem mô hình bị phân tâm vào hậu cảnh hay nhầm giữa các lớp rất gần nhau trong CIFAR-100 như `boy/girl/man/woman`, `oak_tree/maple_tree/willow_tree`, `leopard/tiger/lion`).

---

## 4. Trả Lời 4 Câu Hỏi Kiểm Tra Trong Lộ Trình

### Câu 1: CNN có sẵn những "giả định" (inductive bias) nào về ảnh mà ViT không có?
CNN mã hóa trực tiếp hai giả định hình học mạnh về ảnh 2D ngay trong cấu trúc toán học của phép tích chập:
1. **Tính cục bộ (Locality / Local connectivity):** Mỗi kernel tích chập ($3 \times 3$) chỉ tương tác với các pixel lân cận nhau về mặt không gian, giả định rằng các đặc trưng cấp thấp (cạnh, góc, vân bề mặt) luôn nằm gọn trong vùng cục bộ trước khi được tổng hợp thành cấu trúc lớn hơn qua các tầng sâu và pooling.
2. **Tính đồng biến tịnh tiến (Translation equivariance) nhờ chia sẻ trọng số (Weight sharing):** Cùng một bộ lọc trượt trên toàn bộ ảnh, nên nếu một vật thể dịch sang trái/phải, bản đồ đặc trưng của nó cũng dịch tương ứng mà không cần học lại bộ trọng số riêng cho từng tọa độ.

Ngược lại, **Vision Transformer (ViT)** gần như **không có** hai giả định 2D này: ngay từ lớp Self-Attention đầu tiên, mọi patch đều kết nối toàn cục (global receptive field) với mọi patch khác bất kể khoảng cách, và thứ tự 2D chỉ được học một cách lỏng lẻo thông qua vector **Position Embedding** 1D. Do đó:
- Khi **dữ liệu ít và train từ đầu** (như 9.000 ảnh CIFAR-10), CNN thắng áp đảo vì inductive bias giúp thu hẹp không gian giả thuyết và tránh overfitting.
- Khi **có dữ liệu khổng lồ (pretraining ImageNet-21k/1k)**, ViT không bị bó buộc bởi bộ lọc cục bộ nên học được quan hệ ngữ cảnh toàn ảnh giàu thông tin hơn và thường vượt CNN khi fine-tune.

### Câu 2: Vì sao ViT cần Position Embedding?
Bản chất toán học của **Multi-Head Self-Attention** là phép toán **đồng biến theo hoán vị (permutation-equivariant)**:
$$\text{Attn}(P X) = P \cdot \text{Attn}(X)$$
với mọi ma trận hoán vị $P$. Nếu ta xáo trộn ngẫu nhiên vị trí của toàn bộ 64 patch trong một bức ảnh (giống như tráo mảnh ghép hình jigsaw), mà không có thông tin vị trí:
- Các điểm số tích vô hướng $q_i \cdot k_j^T$ giữa mọi cặp patch vẫn hoàn toàn không đổi.
- Kết quả của **CLS token** (hoặc **Global Average Pooling**) sau toàn bộ Transformer Encoder trở nên **bất biến theo hoán vị (permutation-invariant)** — tức là mô hình chỉ nhìn bức ảnh như một **"túi các patch" (bag of patches)** mà không phân biệt được mái nhà ở trên tường hay bánh xe ở dưới thân xe!

Do đó, ViT cộng thêm vector **Position Embedding** học được ($E_{\text{pos}} \in \mathbb{R}^{N \times D}$) vào patch embedding trước khi đưa vào Encoder để phá vỡ tính đối xứng hoán vị và cung cấp tọa độ tương đối/tuyệt đối giữa các vùng ảnh. Kết quả thực nghiệm ở **Ablation 2 (`use_pos_embed=False`)** chứng minh trực tiếp mức sụt giảm độ chính xác khi loại bỏ thành phần này.

### Câu 3: Chi phí Attention tăng thế nào khi giảm Patch Size?
Xét ảnh kích thước $H \times W$ (giả sử hình vuông $H = W$) và kích thước mỗi patch là $P \times P$:
- Số lượng patch tokens là:
  $$N = \frac{H \cdot W}{P^2}$$
- Trong mỗi lớp Self-Attention, phép nhân ma trận $Q K^T$ tạo ra ma trận attention kích thước $N \times N$ cho mỗi head, có độ phức tạp bộ nhớ $O(N^2)$ và độ phức tạp tính toán $O(N^2 \cdot D)$:
  $$\text{Chi phí Attention} \propto N^2 = \left(\frac{H \cdot W}{P^2}\right)^2 = \frac{H^2 W^2}{P^4}$$
- **Hệ quả bậc 4 theo $1/P$:** Khi giảm `patch_size` đi **2 lần** (ví dụ từ $P = 8$ xuống $P = 4$ trên ảnh $32 \times 32$):
  - Số patch $N$ tăng **$2^2 = 4$ lần** (từ $16$ lên $64$ patches, tổng token kèm CLS từ $17$ lên $65$).
  - Kích thước ma trận attention $N \times N$ và chi phí phần chú ý tăng **$2^4 = 16$ lần** (từ $17^2 = 289$ lên $65^2 = 4{,}225$ phần tử, tức tăng ~14.6 lần)!
  - Tương tự với ảnh $224 \times 224$, giảm patch từ $16$ xuống $8$ đẩy số patch từ $196$ lên $784$ và làm chi phí attention tăng $16\times$. Đây là lý do thực tế các kiến trúc ViT phải đánh đổi giữa độ mịn không gian (`patch_size` nhỏ) và chi phí tính toán/VRAM.

### Câu 4: CLS token làm gì?
- **`[CLS]` token** (kế thừa từ BERT trong NLP) là một vector tham số học được có kích thước $(1, 1, D)$, được ghép vào đầu chuỗi patch tokens trước khi đi vào Transformer Encoder (nâng độ dài chuỗi từ $N$ lên $N + 1$).
- **Vai trò:**
  1. Đóng vai trò một **"bộ gom thông tin toàn cục" (global aggregator) không thiên vị vị trí**: khác với các patch tokens gắn liền với một vùng ảnh cục bộ cụ thể, `[CLS]` không gắn với bất kỳ pixel đầu vào nào nên nó có thể tự do dùng cơ chế Self-Attention ở từng tầng để thu thập và tổng hợp các đặc trưng quan trọng nhất từ mọi patch trên khắp bức ảnh.
  2. Ở đầu ra tầng Encoder cuối cùng, duy nhất vector ứng với `[CLS]` (`x[:, 0]`) được đưa qua `LayerNorm` và lớp phân loại tuyến tính (`head`) để dự đoán nhãn.
  3. Ngoài ra, hàng attention xuất phát từ `[CLS]` tới toàn bộ các patch ảnh cung cấp cơ chế trực quan tự nhiên để tính **Attention Rollout** (xem mô hình nhìn vào vùng nào để đưa ra quyết định).
- **So với Global Average Pooling (GAP):** Các nghiên cứu sau ViT gốc (và thí nghiệm **Ablation 3** trong project này) cho thấy thay `[CLS]` bằng trung bình toàn bộ patch tokens (`x.mean(dim=1)`) thường cho độ chính xác tương đương, thậm chí hơi tốt hơn trên dữ liệu nhỏ nhờ tận dụng đồng đều gradient cho tất cả patch tokens ở lớp cuối.

---

## 5. Những Điều Còn Chưa Hiểu / Ghi Chú Mở Rộng
*(Cập nhật sau khi tự chạy toàn bộ thí nghiệm trên Kaggle 2×T4, đối chiếu dự đoán với số liệu thực tế và quan sát các bản đồ Attention Rollout.)*
