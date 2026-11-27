# Project 2: CNN — Training Loop & Ablation Study (CIFAR-10 Subset)

Branch `p2-cnn` triển khai toàn bộ **P2 — CNN: training loop và ablation** theo [lo-trinh-project-deep-learning.md](lo-trinh-project-deep-learning.md) trên nền bộ khung chuẩn từ nhánh `main`.

Mục tiêu của P2:
1. Hoàn thiện bộ khung huấn luyện chuẩn dùng lại cho các project sau (Dataset/DataLoader, training/eval loop, cố định seed, Early Stopping, TensorBoard, lưu/nạp checkpoint, YAML + CLI).
2. So sánh **MLP (từ P1)** với **SmallCNN** có số tham số tương đương trên cùng tập con CIFAR-10.
3. Thử nghiệm **Mixed Precision** (`torch.autocast` + `GradScaler`) so với **FP32** về thời gian/epoch, Peak VRAM và accuracy *(toàn bộ thí nghiệm chính trong lộ trình vẫn chạy FP32)*.
4. Huấn luyện **ResNet-18 (bản 32×32)** và thực hiện **Ablation Study** (mỗi lần chỉ đổi đúng 1 yếu tố, 3 seed `42, 43, 44`): Optimizer, LR schedule, BatchNorm, Residual connection, Data Augmentation.
5. Quét **5 giá trị Learning Rate theo thang log** chọn trên Validation.
6. Lưu giữ checkpoint **ResNet-18 tốt nhất** để tái sử dụng trực tiếp ở **P6 (Pruning)** và **P7 (Quantization)**.

---

## 1. Cấu Trúc Thư Mục & Mã Nguồn

```text
DL_Training/
├── configs/
│   ├── default.yaml                  # ResNet-18 Baseline (32×32, SGD+WarmupCosine, BN, Residual, Aug, FP32)
│   ├── p2_mlp.yaml                   # Mục 2: MLP từ P1 (820,874 tham số, Adam lr=1e-3, 50 epochs)
│   ├── p2_small_cnn.yaml             # Mục 2: SmallCNN tương đương tham số (815,946 tham số, Adam lr=1e-3, 50 epochs)
│   ├── p2_resnet18_amp.yaml          # Mục 3: ResNet-18 Mixed Precision (torch.autocast + GradScaler)
│   ├── p2_ablation_adamw.yaml        # Mục 4.1: Đổi Optimizer -> AdamW (lr=1e-3, wd=0.05)
│   ├── p2_ablation_fixed_lr.yaml     # Mục 4.2: Đổi LR Schedule -> LR cố định (none)
│   ├── p2_ablation_no_bn.yaml        # Mục 4.3: Tắt BatchNorm (use_bn=false)
│   ├── p2_ablation_no_residual.yaml  # Mục 4.4: Tắt Residual Connection / PlainNet-18 (use_residual=false)
│   └── p2_ablation_no_aug.yaml       # Mục 4.5: Tắt Data Augmentation (use_augmentation=false)
├── src/
│   ├── dataset.py                    # Tập con CIFAR-10 (1.000/lớp), chia stratified 90/10 cố định, chống rò rỉ aug
│   ├── models.py                     # MLP, SmallCNN, ResNet18CIFAR (32×32, tương thích P6 Pruning & P7 Quantization)
│   ├── engine.py                     # train_one_epoch(), evaluate(), fit(), per-class accuracy, AMP & Peak VRAM tracking
│   ├── sanity_check.py               # Karpathy checklist: mẫu DataLoader, loss ~ ln(10), overfit 1 batch + kiểm tra grad
│   ├── utils.py                      # set_seed(), EarlyStopping, checkpoint kèm config, optimizer/scheduler factory
│   └── visualize.py                  # Learning curves, Confusion Matrix, Per-class Acc, Misclassified, Ablation & LR sweep
├── main.py                           # Chạy huấn luyện + đánh giá 1 cấu hình bất kỳ (YAML + CLI override)
├── run_experiments.py                # Chạy lại toàn bộ thí nghiệm P2 bằng 1 lệnh duy nhất
├── inference.py                      # Suy luận trên 1 ảnh hoặc thư mục (~20 ảnh ngoài CIFAR-10), trả về Top-3 + độ trễ
├── p2_cnn.ipynb                      # Notebook chạy toàn bộ P2 trên Kaggle / Google Colab
└── README.md                         # Hướng dẫn tái lập, báo cáo và trả lời câu hỏi kiểm tra
```

---

## 2. Hướng Dẫn Cài Đặt & Chạy Lại Bằng Một Lệnh

```bash
pip install -r requirements.txt
```

### Chạy toàn bộ chuỗi thí nghiệm P2 bằng 1 lệnh duy nhất
```bash
python run_experiments.py --suite all
```
Lệnh trên sẽ lần lượt chạy:
- Mục 2: `MLP` vs `SmallCNN` (`--suite mlp_vs_cnn`)
- Mục 3: `ResNet-18 FP32` vs `Mixed Precision (AMP)` (`--suite amp`)
- Mục 4: `ResNet-18 Baseline` + 5 biến thể Ablation (`--suite ablation`)
- Mục 5: Quét 5 giá trị LR theo thang log `0.001, 0.005, 0.02, 0.1, 0.5` (`--suite lr_sweep`)

Sau khi chạy xong, toàn bộ bảng Markdown và file tổng hợp được xuất tại `outputs/results/p2_summary.md` và `outputs/results/p2_summary.json`, cùng biểu đồ trong `outputs/figures/`.

### Chạy riêng từng thí nghiệm qua `main.py`
```bash
# Mục 2: MLP (P1) vs SmallCNN (số tham số tương đương)
python main.py --config configs/p2_mlp.yaml
python main.py --config configs/p2_small_cnn.yaml

# Mục 3: FP32 Baseline vs Mixed Precision (AMP)
python main.py --config configs/default.yaml
python main.py --config configs/p2_resnet18_amp.yaml

# Mục 4: ResNet-18 Ablation (mỗi lần chỉ đổi 1 yếu tố so với default.yaml)
python main.py --config configs/p2_ablation_adamw.yaml
python main.py --config configs/p2_ablation_fixed_lr.yaml
python main.py --config configs/p2_ablation_no_bn.yaml
python main.py --config configs/p2_ablation_no_residual.yaml
python main.py --config configs/p2_ablation_no_aug.yaml

# Mục 5: Quét 5 giá trị LR theo thang log (chọn theo Validation, chỉ test 1 lần ở cuối)
python run_experiments.py --suite lr_sweep --lrs 0.001 0.005 0.02 0.1 0.5
```

### Xem biểu đồ quá trình huấn luyện trên TensorBoard
```bash
tensorboard --logdir outputs/logs
```

### Chạy Inference trên 1 ảnh hoặc thư mục ~20 ảnh ngoài CIFAR-10
```bash
# Trên 1 ảnh bất kỳ
python inference.py --input path/to/image.jpg --checkpoint outputs/checkpoints/p2_resnet18_baseline/best_model.pt

# Trên cả thư mục chứa ~20 ảnh ngoài bộ dữ liệu
python inference.py --input path/to/external_images_dir/ --checkpoint outputs/checkpoints/p2_resnet18_baseline/best_model.pt --save_result outputs/figures/inference_grid_20.png
```

---

## 3. Báo Cáo Thực Nghiệm P2

### 3.1. Dữ liệu (CIFAR-10 Subset cố định bằng seed)
- **Bộ dữ liệu gốc:** CIFAR-10 gồm 60,000 ảnh màu RGB kích thước $32 \times 32$ thuộc 10 lớp: `airplane`, `automobile`, `bird`, `cat`, `deer`, `dog`, `frog`, `horse`, `ship`, `truck` (50,000 train + 10,000 test).
- **Cách lấy tập con & chia Train / Val / Test (cố định bằng `subset_seed = 42`):**
  - Lấy mẫu phân tầng cân bằng (stratified sampling) đúng **1,000 ảnh/lớp** từ 50,000 ảnh train gốc $\rightarrow$ **10,000 ảnh** tập con.
  - Trong từng lớp, tách đúng **10%** (100 ảnh/lớp) làm tập Validation và **90%** (900 ảnh/lớp) làm tập Train:
    - **Train Set:** **9,000 ảnh** (900 ảnh/lớp, 10 lớp cân bằng).
    - **Validation Set:** **1,000 ảnh** (100 ảnh/lớp, 10 lớp cân bằng).
    - **Test Set:** giữ nguyên **10,000 ảnh** gốc của CIFAR-10 (1,000 ảnh/lớp), chỉ đánh giá **đúng 1 lần ở cuối**.
  - Hai đối tượng `datasets.CIFAR10` riêng biệt được khởi tạo cho Train và Val để đảm bảo Data Augmentation (`RandomCrop(32, padding=4)` + `RandomHorizontalFlip(p=0.5)`) **chỉ** áp dụng trên tập Train, không rò rỉ sang Val/Test.
- **Chuẩn hóa:** `ToTensor()` rồi `Normalize(mean=(0.4914, 0.4822, 0.4465), std=(0.2470, 0.2435, 0.2616))`.
- **Ảnh minh họa mẫu sau DataLoader:** tự động sinh tại `outputs/figures/<project_name>/dataloader_samples.png`.

### 3.2. Dự đoán trước khi chạy (Ghi trước khi chạy thí nghiệm)

| Thí nghiệm | Kết quả kỳ vọng | Lý do dự đoán | Kết quả thực tế | Giải thích chỗ lệch |
| :--- | :--- | :--- | :--- | :--- |
| **Mục 2: MLP vs SmallCNN** (~821K vs ~816K tham số) | SmallCNN vượt MLP rất rõ (MLP ~45–52%, SmallCNN ~72–78%) | MLP làm phẳng ảnh thành vector 3,072 chiều nên phá vỡ cấu trúc không gian 2D và không có tính bất biến tịnh tiến; CNN chia sẻ bộ lọc cục bộ học biên/hình khối hiệu quả hơn hẳn với cùng số tham số | *(Điền sau khi chạy)* | *(Điền sau khi chạy)* |
| **Mục 3: FP32 vs Mixed Precision (AMP)** | Accuracy tương đương nhau (chênh < 0.5%); AMP nhanh hơn ~1.3×–1.8× trên GPU Tensor Core (T4) và giảm Peak VRAM ~20–35% | `autocast(float16)` tận dụng Tensor Core và giảm một nửa bộ nhớ activation; `GradScaler` giữ gradient nhỏ không bị underflow | *(Điền sau khi chạy)* | *(Điền sau khi chạy)* |
| **Mục 4.1: SGD+Momentum vs AdamW** | SGD+Momentum+Cosine đạt test accuracy cao hơn AdamW một chút (~1–3%) và tổng quát hóa tốt hơn, dù AdamW hội tụ nhanh hơn ở các epoch đầu | Trên các bài phân loại ảnh cổ điển (CIFAR/ImageNet) với ResNet, SGD+momentum thường tìm được cực tiểu phẳng hơn (flatter minima) so với AdamW | *(Điền sau khi chạy)* | *(Điền sau khi chạy)* |
| **Mục 4.2: Warmup+Cosine vs LR cố định (0.1)** | LR cố định (0.1) tụt accuracy đáng kể (~5–12% thấp hơn) và đường val loss/acc dao động mạnh | Giữ LR = 0.1 suốt quá trình khiến trọng số nhảy quanh đáy cực tiểu, không thể tinh chỉnh mượt xuống vùng tối ưu như lịch giảm Cosine | *(Điền sau khi chạy)* | *(Điền sau khi chạy)* |
| **Mục 4.3: Có vs Không có BatchNorm** | Không có BatchNorm ở `lr=0.1` sẽ rất khó học hoặc phân kỳ (NaN/loss nổ), accuracy tụt sâu | Không có chuẩn hóa activation giữa 18 lớp, phương sai tín hiệu và gradient phình to theo chiều sâu khi dùng LR cao `0.1` | *(Điền sau khi chạy)* | *(Điền sau khi chạy)* |
| **Mục 4.4: Có vs Không có Residual (PlainNet-18)** | Bỏ skip connection làm accuracy giảm rõ rệt (~3–8%) và hội tụ chậm hơn | Mạng 18 lớp không có đường tắt gradient gặp hiện tượng suy giảm (degradation problem) và mặt loss gồ ghề hơn hẳn ResNet | *(Điền sau khi chạy)* | *(Điền sau khi chạy)* |
| **Mục 4.5: Có vs Không có Data Augmentation** | Không có RandomCrop + Flip gây overfitting nặng (train acc ~100% sớm) và test accuracy tụt mạnh (~5–10%) | Tập train chỉ có 9,000 ảnh trong khi ResNet-18 có 11.17M tham số; không tăng cường dữ liệu khiến model học thuộc ảnh train thay vì đặc trưng tổng quát | *(Điền sau khi chạy)* | *(Điền sau khi chạy)* |
| **Mục 5: LR Sweep 5 giá trị (`0.001..0.5`)** | Đồ thị Val Acc dạng chữ U ngược: `0.001` quá chậm (underfit), đỉnh tốt nhất quanh `0.02–0.1`, `0.5` dao động hoặc tụt mạnh | LR quá nhỏ khiến bước cập nhật quá bé trong 100 epoch; LR quá lớn vượt ngưỡng ổn định của gradient descent | *(Điền sau khi chạy)* | *(Điền sau khi chạy)* |

### 3.3. Checklist Sanity Check trước khi Train thật (Karpathy Recipe)
Tất cả được tích hợp tự động trong [`src/sanity_check.py`](src/sanity_check.py) và chạy trước seed đầu tiên của mỗi cấu hình:
- [x] **Sanity Check 0 — Kiểm tra mẫu & nhãn sau DataLoader:** in `shape=(B, 3, 32, 32)`, `dtype`, khoảng giá trị pixel, kiểm tra nhãn nằm trong `[0..9]` và xuất lưới ảnh `dataloader_samples.png`.
- [x] **Sanity Check 1 — Loss ban đầu $\approx \ln(C)$:** kiểm tra Cross-Entropy Loss lúc khởi tạo xấp xỉ $\ln(10) \approx 2.3026$.
- [x] **Sanity Check 2 — Overfit 1 batch nhỏ (32 mẫu):** sao chép model bằng `deepcopy`, train tối đa 200 bước về Loss $\approx 0$ và Accuracy $= 100\%$.
- [x] **Kiểm tra `model.train()` / `model.eval()` và `optimizer.zero_grad()`:** xác nhận gradient khác 0 sau `loss.backward()`, được xóa về 0 sau `zero_grad()`, và bật đúng chế độ `train()` / `eval()` trong `src/engine.py`.

---

### 3.4. Bảng Kết Quả Thực Nghiệm (`mean ± std` qua 3 seed: `42, 43, 44`)

#### Bảng A — So sánh MLP (P1) và SmallCNN có số tham số tương đương (Adam lr=1e-3, max 50 epochs)
| Mô hình | Số tham số | Val Accuracy (%) | Test Accuracy (%) | Epoch dừng (3 seeds) | Thời gian / Epoch (s) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **MLP (P1: 3072 → 256 → 128 → 10)** | 820,874 | *(chạy để điền)* | *(chạy để điền)* | | |
| **SmallCNN (4 Conv + 3 MaxPool + GAP)** | 815,946 | *(chạy để điền)* | *(chạy để điền)* | | |

#### Bảng B — So sánh FP32 và Mixed Precision (`torch.autocast` + `GradScaler`) trên ResNet-18
| Chế độ | Val Accuracy (%) | Test Accuracy (%) | Thời gian / Epoch (s) | Peak VRAM (MB) | Epoch dừng |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **ResNet-18 FP32 (Baseline)** | *(chạy để điền)* | *(chạy để điền)* | | | |
| **ResNet-18 Mixed Precision (AMP FP16)** | *(chạy để điền)* | *(chạy để điền)* | | | |

#### Bảng C — ResNet-18 (32×32) Ablation Study (mỗi hàng chỉ đổi DUY NHẤT 1 yếu tố so với Baseline, FP32)
| Cấu hình | Yếu tố thay đổi | Số tham số | Val Acc (%) | Test Acc (%) | Epoch dừng (3 seeds) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Baseline** | SGD (lr=0.1, mom=0.9, wd=5e-4) + WarmupCosine + BN + Residual + Aug | 11,173,962 | *(chạy để điền)* | *(chạy để điền)* | |
| **Ablation 1 — Optimizer** | Đổi sang **AdamW** (`lr=1e-3, wd=0.05`) | 11,173,962 | | | |
| **Ablation 2 — LR Schedule** | Đổi sang **LR cố định** (`scheduler=none`) | 11,173,962 | | | |
| **Ablation 3 — BatchNorm** | Tắt **BatchNorm** (`use_bn=False`) | 11,169,162 | | | |
| **Ablation 4 — Residual** | Tắt **Residual Connection** (PlainNet-18) | 11,000,138 | | | |
| **Ablation 5 — Augmentation** | Tắt **Data Augmentation** (`use_augmentation=False`) | 11,173,962 | | | |

#### Bảng D — Quét 5 giá trị Learning Rate theo thang log (ResNet-18 SGD, chọn trên Validation)
| Learning Rate | Best Val Accuracy (%) | Best Val Loss | Epoch dừng | Ghi chú |
| :---: | :---: | :---: | :---: | :--- |
| `0.001` | *(chạy để điền)* | | | |
| `0.005` | | | | |
| `0.02` | | | | |
| `0.1` | | | | |
| `0.5` | | | | |

#### Bảng E — Accuracy từng lớp trên tập Test (ResNet-18 cấu hình tốt nhất)
| Lớp | airplane | automobile | bird | cat | deer | dog | frog | horse | ship | truck |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Test Acc (%)** | | | | | | | | | | |

---

### 3.5. Kết quả Inference (`inference.py`) & Phân tích lỗi
- **Checkpoint sử dụng:** `outputs/checkpoints/p2_resnet18_baseline/best_model.pt` *(giữ lại checkpoint này để dùng trực tiếp cho P6 Pruning và P7 Quantization)*.
- **Dữ liệu ngoài dùng để test:** ~20 ảnh tự chụp hoặc sưu tầm ngoài CIFAR-10 thuộc 10 lớp đối tượng (đưa vào một thư mục rồi chạy `python inference.py --input <folder>`).
- **Thời gian suy luận trung bình:** `... ms/ảnh` (Batch = 1, đo sau 5 lượt warmup).
- **Phân tích các ca dự đoán sai:** đối chiếu biểu đồ `outputs/figures/p2_resnet18_baseline/confusion_matrix.png`, `misclassified_samples.png` và kết quả trên ảnh ngoài (thường hay nhầm các cặp có hình dạng gần nhau khi bị thu nhỏ về 32×32 như `cat ↔ dog`, `deer ↔ horse`, `automobile ↔ truck`, hoặc ảnh ngoài có hậu cảnh phức tạp / tỷ lệ khung hình lệch chuẩn 1:1).

### 3.6. Lưu giữ Checkpoint ResNet-18 cho P6 và P7
- Checkpoint tốt nhất của ResNet-18 Baseline được tự động lưu tại `outputs/checkpoints/p2_resnet18_baseline/best_model.pt` (kèm sẵn `config` bên trong file `.pt`).
- Kiến trúc `ResNet18CIFAR` trong [`src/models.py`](src/models.py) giữ nguyên tên lớp chuẩn (`conv1`, `bn1`, `layer1..4`, `BasicBlock.conv1`, `BasicBlock.conv2`, `downsample`, `fc`) và tách riêng `relu1`/`relu2` để:
  - **P6 (Pruning):** cắt chính xác kênh đầu ra của `conv1` bên trong mỗi `BasicBlock` mà không phá cấu trúc cộng residual.
  - **P7 (Quantization):** chuyển đổi sang FP16 và static INT8 PTQ (`torch.ao.quantization`) không gặp lỗi tái sử dụng module ReLU.

---

## 4. Trả Lời 5 Câu Hỏi Kiểm Tra P2

### Câu 1: Vì sao CNN ít tham số hơn mà lại tốt hơn MLP trên ảnh? Weight sharing và local connectivity nghĩa là gì?
- **Local connectivity (Kết nối cục bộ):** Trong MLP, mỗi nơ-ron tầng đầu phải nối với toàn bộ $32 \times 32 \times 3 = 3{,}072$ pixel (tốn gần 787K tham số chỉ riêng `fc1` cho 256 nơ-ron) và coi hai pixel kề nhau không khác gì hai pixel ở hai góc đối diện. Ngược lại, mỗi bộ lọc tích chập (kernel $3 \times 3$) chỉ nhìn vào một vùng lân cận cục bộ $3 \times 3$, tận dụng trực tiếp giả định rằng các pixel gần nhau trong ảnh có tương quan không gian chặt chẽ (cạnh, góc, vân bề mặt).
- **Weight sharing (Chia sẻ trọng số):** Cùng một kernel $3 \times 3$ được trượt qua toàn bộ chiều rộng và chiều cao của ảnh. Thay vì học bộ trọng số riêng cho từng vị trí pixel, CNN chỉ dùng $3 \times 3 \times C_{\text{in}}$ tham số cho mỗi kênh đặc trưng để phát hiện cùng một mẫu hình (ví dụ cạnh dọc hay mắt mèo) bất kể nó xuất hiện ở đâu trong ảnh — tạo ra tính **đồng biến tịnh tiến (translation equivariance)**.
- Nhờ hai tính chất này (inductive bias phù hợp với ảnh) kết hợp pooling tạo phân cấp đặc trưng từ thấp đến cao (cạnh $\rightarrow$ bộ phận $\rightarrow$ vật thể), CNN vừa tiết kiệm tham số mạnh mẽ vừa tổng quát hóa vượt trội MLP trên dữ liệu thị giác.

### Câu 2: `model.train()` và `model.eval()` khác nhau ở đâu với BatchNorm và Dropout?
- **Với BatchNorm (`nn.BatchNorm2d`):**
  - Ở chế độ **`model.train()`**: chuẩn hóa activation bằng **mean và variance tính trực tiếp trên mini-batch hiện tại**, đồng thời cập nhật trung bình trượt (`running_mean`, `running_var`) theo công thức momentum.
  - Ở chế độ **`model.eval()`**: không tính thống kê trên batch đầu vào nữa mà sử dụng **`running_mean` và `running_var` cố định** đã tích lũy trong lúc train. Nếu quên bật `model.eval()` khi inference (đặc biệt với batch = 1), BatchNorm sẽ tính phương sai trên 1 mẫu duy nhất gây ra dự đoán sai lệch nghiêm trọng hoặc lỗi.
- **Với Dropout (`nn.Dropout`):**
  - Ở chế độ **`model.train()`**: ngẫu nhiên tắt (gán 0) các phần tử với xác suất $p$ và nhân các phần tử còn lại với $\frac{1}{1-p}$ (inverted dropout) để giữ nguyên kỳ vọng đầu ra.
  - Ở chế độ **`model.eval()`**: **tắt hoàn toàn Dropout** (trở thành phép đồng nhất, giữ nguyên 100% nơ-ron) để kết quả suy luận ổn định, tất định và dùng toàn bộ năng lực của mạng.

### Câu 3: Bỏ residual connection thì ResNet-18 gặp vấn đề gì khi train?
- Khi bỏ skip connection (`out = F(x)` thay vì `out = F(x) + x`), ResNet-18 biến thành mạng thẳng **PlainNet-18**. Mạng gặp **vấn đề suy giảm hiệu năng (Degradation Problem)** như trong bài báo He et al. (2015): không chỉ độ chính xác trên tập Validation/Test giảm mà ngay cả **Training Loss cũng khó giảm và hội tụ chậm hơn**.
- Nguyên nhân cốt lõi:
  1. **Suy giảm dòng chảy gradient (Vanishing / attenuated gradients):** Trong ResNet, đạo hàm theo $x$ có dạng $\frac{\partial \mathcal{L}}{\partial x} = \frac{\partial \mathcal{L}}{\partial y}\left(1 + \frac{\partial F(x)}{\partial x}\right)$ — số hạng $+1$ đóng vai trò "đường cao tốc" truyền gradient trực tiếp về các lớp nông. Bỏ đường tắt làm gradient phải nhân qua chuỗi nhiều phép tích chập liên tiếp nên dễ suy yếu.
  2. **Khó học ánh xạ đồng nhất (Identity mapping):** Với mạng sâu không có đường tắt, nhiều tầng phi tuyến nối tiếp rất khó xấp xỉ hàm đồng nhất khi tầng sâu chưa cần biến đổi mạnh.
  3. **Bề mặt hàm mất mát (Loss landscape) gồ ghề hơn:** Nghiên cứu trực quan hóa loss landscape (Li et al., 2018) chỉ ra skip connection giúp bề mặt hàm loss mượt hơn nhiều, giúp SGD hội tụ ổn định hơn.

### Câu 4: Mixed precision làm gì, và vì sao dùng float16 thì cần `GradScaler`?
- **Mixed precision (`torch.autocast`):** Tự động giữ các trọng số chính (master weights) và các phép toán nhạy cảm số học (như Softmax, Cross-Entropy, BatchNorm, phép cộng cập nhật trọng số) ở **FP32**, trong khi chạy các phép nhân ma trận và tích chập nặng tính toán (`Conv2d`, `Linear`) ở **FP16**. Nhờ đó giảm gần một nửa dung lượng bộ nhớ activation (VRAM) và tăng tốc đáng kể trên GPU có Tensor Core (như NVIDIA T4).
- **Vì sao FP16 cần `GradScaler`?** Dải biểu diễn của **FP16** rất hẹp (số dương bình thường nhỏ nhất chỉ khoảng $6.1 \times 10^{-5}$, và dưới $5.96 \times 10^{-8}$ sẽ bị làm tròn thành đúng **0** — hiện tượng **underflow**). Trong quá trình lan truyền ngược, rất nhiều gradient có biên độ nhỏ hơn ngưỡng này sẽ biến thành 0, khiến trọng số không được cập nhật.
- **`GradScaler` giải quyết bằng cách:**
  1. Nhân `loss` với một hệ số khuếch đại lớn $S$ (ví dụ $2^{16}$) trước khi gọi `backward()`, đẩy các gradient nhỏ lên vùng biểu diễn an toàn của FP16.
  2. Trước khi cập nhật trọng số (`scaler.step(optimizer)`), tự động chia lại gradient cho $S$ (`unscale`) ở độ chính xác FP32.
  3. Nếu phát hiện `Inf`/`NaN` (overflow do $S$ quá lớn), bỏ qua bước cập nhật đó và tự giảm $S$; nếu nhiều bước liên tiếp ổn định thì tự tăng $S$ trở lại.

### Câu 5: Chênh lệch giữa hai cấu hình nhỏ hơn std thì kết luận được gì?
- Khi $|\mu_A - \mu_B| < \sigma$ (chênh lệch giữa trung bình hai cấu hình nhỏ hơn độ lệch chuẩn giữa các seed), ta **KHÔNG thể kết luận** cấu hình nào thực sự tốt hơn cấu hình kia — sự khác biệt quan sát được **không có ý nghĩa thống kê** và hoàn toàn nằm trong phạm vi nhiễu ngẫu nhiên do khởi tạo trọng số, thứ tự xáo trộn batch hay augmentation ngẫu nhiên.
- Trong báo cáo khoa học, trường hợp này cần kết luận hai cấu hình cho **hiệu năng tương đương nhau trong mức nhiễu thí nghiệm** (và nếu muốn phân biệt nhỏ hơn nữa thì phải tăng số seed hoặc ưu tiên cấu hình đơn giản/nhanh/ít tài nguyên hơn).

---

## 5. Những Điều Còn Chưa Hiểu / Ghi Chú Mở Rộng
*(Cập nhật sau khi tự chạy toàn bộ thí nghiệm trên Kaggle/GPU và phân tích biểu đồ thực tế.)*
