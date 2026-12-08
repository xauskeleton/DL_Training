# Giai đoạn 6 — P9 (`p9_cutout`): Tái hiện Paper Cutout (DeVries & Taylor, 2017)

Branch `p9_cutout` triển khai và hoàn tất toàn bộ **P9 — Tái hiện paper Cutout** (*DeVries & Taylor, 2017 — "Improved Regularization of Convolutional Neural Networks with Cutout"*, [arXiv:1708.04552](https://arxiv.org/abs/1708.04552), repo chính thức [uoguelph-mlrg/Cutout](https://github.com/uoguelph-mlrg/Cutout)) dựa trực tiếp trên bộ khung **P2 (`p2-cnn`)** và tập con **CIFAR-10 (10.000 ảnh train+val, giữ nguyên 10.000 ảnh test)**.

---

## 1. Cấu Trúc Thư Mục & Mã Nguồn

```text
DL_Training/
├── author_repo/                    # Bản chuyển thể từ repo chính thức uoguelph-mlrg/Cutout
│   ├── model/resnet.py             # ResNet-18 bản 32x32 (11,173,962 params), gỡ Variable lỗi thời
│   ├── util/cutout.py              # Lớp Cutout(n_holes, length) nguyên bản từ repo tác giả
│   ├── util/misc.py              # CSVLogger cập nhật tương thích Python 3
│   ├── train.py                    # Giữ nguyên CLI README + tập con P2 + Early Stopping (patience=15)
│   └── PATCH_NOTES.md              # Ghi chép chi tiết toàn bộ lỗi PyTorch 2.x và chỗ phải sửa
├── configs/
│   ├── default.yaml                # Mặc định: ResNet-18 + Cutout tự code L=16 (SGD Nesterov + MultiStepLR)
│   ├── p9_cutout_len0.yaml         # Không Cutout (baseline tự code, length=0)
│   ├── p9_cutout_len8.yaml         # Ablation Cutout cạnh 8 px (tối đa 6.25% diện tích)
│   ├── p9_cutout_len12.yaml        # Ablation Cutout cạnh 12 px (tối đa 14.06% diện tích)
│   ├── p9_cutout_len16.yaml        # Cutout cạnh 16 px (tối đa 25.00% diện tích — chuẩn paper cho CIFAR-10)
│   └── p9_cutout_len20.yaml        # Ablation Cutout cạnh 20 px (tối đa 39.06% diện tích)
├── src/
│   ├── cutout.py                   # Bản tự code Cutout (PaperCutout + cutout_cifar10_batch GPU vectorized)
│   ├── dataset.py                  # Tập con CIFAR-10 cố định của P2 (9.000 train / 1.000 val / 10.000 test)
│   ├── models.py                   # ResNet18CIFAR (32x32, 11,173,962 params)
│   ├── engine.py                   # Training loop + Early Stopping + GPU Augmentation + Cutout + TensorBoard
│   ├── sanity_check.py             # Karpathy checklist trước train
│   ├── utils.py                    # Seed, YAML, EarlyStopping, SGD Nesterov, MultiStepLR
│   └── visualize.py                # Lưới 16 ảnh đối chiếu, biểu đồ so sánh bản cài đặt & ablation length
├── outputs/
│   ├── results/                    # Toàn bộ số liệu JSON/Markdown (p9_summary.md, per-seed & inference)
│   └── figures/                    # Toàn bộ biểu đồ so sánh, ablation, 16 ảnh check & inference
├── main.py                         # Huấn luyện & đánh giá 1 cấu hình YAML (+ báo cáo cả Test Acc & Test Error)
├── run_experiments.py              # Chạy trọn bộ P9 bằng 1 lệnh (hỗ trợ song song 2×T4 + heartbeat)
├── restore_colab_results.py        # Khôi phục JSON kết quả đã chạy khi Colab reset VM
├── inference.py                    # Suy luận đơn lẻ hoặc so sánh No-Cutout vs Cutout (ảnh sạch & che khuất)
├── p9_cutout.ipynb                 # Notebook Colab / Kaggle đã chạy hoàn tất kèm output & biểu đồ
└── README.md                       # Tài liệu hướng dẫn, báo cáo thực nghiệm đầy đủ & trả lời câu hỏi P9
```

---

## 2. Hướng Dẫn Cài Đặt & Chạy Lại

```bash
pip install -r requirements.txt
```

### Chạy trọn bộ thí nghiệm P9 bằng 1 lệnh duy nhất
```bash
python run_experiments.py --suite all
```
Chuỗi trên thực hiện tuần tự:
1. `--suite verify_cutout`: vẽ lưới 16 ảnh đối chiếu bản repo tác giả vs bản tự code (`outputs/figures/p9_cutout_visual_check_16.png`) và kiểm tra sai số số học tuyệt đối = `0.0`.
2. `--suite author_repo`: chạy repo tác giả (`author_repo/train.py`) có và không Cutout qua 3 seed `[42, 43, 44]`.
3. `--suite ablation`: chạy bản tự code với 5 kích thước `0, 8, 12, 16, 20` px qua 3 seed `[42, 43, 44]`.
4. `--suite report`: tổng hợp Bảng 1, Bảng 2 và vẽ biểu đồ tại [outputs/results/p9_summary.md](outputs/results/p9_summary.md) và `outputs/figures/`.

### Chạy trực tiếp repo tác giả đúng theo lệnh README của paper
```bash
cd author_repo
# Có Cutout (L=16):
python train.py --dataset cifar10 --model resnet18 --data_augmentation --cutout --length 16
# Không Cutout:
python train.py --dataset cifar10 --model resnet18 --data_augmentation
```

### Chạy suy luận so sánh trên ảnh ngoài CIFAR-10 (bao gồm ảnh bị che khuất một phần)
```bash
python inference.py --prepare_demo_external --input ./data/external_p9 \
  --checkpoint outputs/checkpoints/p9_cutout_len0/best_model.pt \
  --checkpoint_cutout outputs/checkpoints/p9_cutout_len16/best_model.pt \
  --save_result outputs/figures/p9_inference_comparison.png
```

---

## 3. Dữ Liệu & Hyperparameters (Cố Định Khớp P2 & Repo Cutout)

- **Dữ liệu (`subset_seed=42`):** Lấy từ tập train gốc CIFAR-10 (`50.000` ảnh, 10 lớp) đúng `1.000` ảnh/lớp = `10.000` ảnh, chia stratified `90/10` thành **`9.000` ảnh train** (`900`/lớp) và **`1.000` ảnh validation** (`100`/lớp); giữ nguyên **`10.000` ảnh test** gốc chỉ dùng 1 lần ở cuối.
- **Data Augmentation:** `RandomCrop(32, padding=4)` + `RandomHorizontalFlip(p=0.5)` chỉ áp dụng cho tập train.
- **Model:** ResNet-18 bản 32×32 (`conv1` 3×3 stride 1, không MaxPool đầu), **`11,173,962` tham số**, chạy **FP32** trên Google Colab (1× Tesla T4).
- **Hyperparams (theo repo tác giả + Early Stopping P9):**
  - Optimizer: `SGD`, `lr=0.1`, `momentum=0.9`, `weight_decay=5e-4`, `nesterov=True`.
  - LR Scheduler: `MultiStepLR(milestones=[60, 120, 160], gamma=0.2)`.
  - Batch size: `128`, tối đa `200` epoch, **Early Stopping theo Validation Accuracy với `patience=15`**.
  - Seeds: `[42, 43, 44]` (báo cáo **Test Accuracy** và **Test Error** dưới dạng `mean ± std`).

---

## 4. Ghi Chép Nghiên Cứu Bắt Buộc

### 4.1. Các lỗi gặp & chỗ phải sửa khi chạy repo của tác giả (`uoguelph-mlrg/Cutout`)
*(Chi tiết đầy đủ nằm tại [author_repo/PATCH_NOTES.md](author_repo/PATCH_NOTES.md)):*

1. **`IndexError: invalid index of a 0-dim tensor` tại `loss.data[0]`:** PyTorch 2.x trả tensor 0-chiều cho scalar loss; sửa thành `float(loss.item())`.
2. **`Variable(images, volatile=True)` lỗi thời khi đánh giá:** `volatile=True` không còn tắt autograd trong PyTorch 2.x khiến eval dựng đồ thị tính toán gây tốn VRAM; gỡ `Variable` và dùng `model.eval()` + `@torch.no_grad()`.
3. **`scheduler.step(epoch)` đặt đầu vòng lặp epoch:** Bị deprecated và gây cảnh báo bỏ qua bước LR đầu trên PyTorch >= 1.1; chuyển `scheduler.step()` xuống cuối epoch sau `optimizer.step()`.
4. **`(pred == labels.data).sum()` trả về GPU Tensor:** Khi ghi vào `CSVLogger` thành chuỗi `tensor(..., device='cuda:0')`; sửa bằng `.sum().item()`.
5. **Gọi `.cuda()` cứng, `open(..., 'w')` thiếu `newline=""` & lỗi `--help`:** Sửa dùng `device = torch.device(...)`, thêm `newline=""` cho CSV, và loại bỏ ký tự `%` không escape trong `help` của `argparse` (trước đó gây `ValueError: unsupported format character 'v'`).
6. **Rò rỉ tập Test & thiếu Early Stopping:** Repo gốc train đủ 50.000 ảnh và đánh giá `test_loader` ở **mỗi epoch** (không có tập validation). Đã sửa sang tách đúng `9.000` train / `1.000` val (`subset_seed=42`) với tập Val hoàn toàn sạch (không aug/Cutout), thêm Early Stopping `patience=15` theo `val_acc`, và chỉ đánh giá `test_loader` **1 lần** ở cuối bằng checkpoint validation tốt nhất.

### 4.2. Danh sách những chỗ paper không nói rõ (phải đối chiếu repo mới chắc chắn)
1. **Che trước hay sau khi chuẩn hóa (`Normalize`), và giá trị điền là gì?**
   - Paper nói gán pixel bị che về `0` (zero-masking), nhưng nếu gán `0` *trước* `Normalize` thì sau chuẩn hóa sẽ thành `-mean/std ≈ -1.99` (ô đen gắt).
   - Đối chiếu `train.py` cho thấy `Cutout` đặt **sau** `ToTensor()` và `Normalize(...)`, tức `0.0` trong tensor đã chuẩn hóa tương ứng với **màu xám trung bình của tập dữ liệu**, giữ phân phối kích hoạt có trung bình xấp xỉ 0.
2. **Ô vuông có được phép tràn ra ngoài biên ảnh và xác suất áp dụng là bao nhiêu?**
   - Paper nêu ở Section 3 rằng việc cho phép ô vuông không nhất thiết nằm trọn trong ảnh giúp tăng hiệu quả, nhưng không ghi chi tiết cách lấy mẫu tọa độ.
   - Xem `util/cutout.py`: tâm `(x, y)` lấy ngẫu nhiên đều trên toàn lưới `[0, W) × [0, H)`, tọa độ hộp `y ± length//2` được `np.clip(..., 0, H/W)`, và **áp dụng với xác suất `p = 1.0`** trên mọi ảnh train (khác với Random Erasing mặc định `p = 0.5`).
3. **Cách xử lý khi `length` là số lẻ:**
   - Repo viết `y1 = clip(y - length // 2, 0, h)` và `y2 = clip(y + length // 2, 0, h)`, nên nếu `length` lẻ sẽ che cạnh `length - 1`. Với các kích thước chẵn của P9 (`8, 12, 16, 20`) thì hoàn toàn khớp từng pixel.
4. **Hằng số chuẩn hóa CIFAR-10 và chi tiết kiến trúc ResNet-18 / lịch LR:**
   - Paper không ghi rõ bộ `(mean, std)` chính xác và hệ số giảm LR `gamma`.
   - Trong `train.py`: repo dùng `[125.3, 123.0, 113.9]/255` và `[63.0, 62.1, 66.7]/255` (bộ P2 dùng `0.4914, 0.4822, 0.4465` / `0.2470, 0.2435, 0.2616`), lịch LR giảm tại `[60, 120, 160]` với **`gamma = 0.2`** (không phải 0.1), và ResNet-18 dùng stem Conv 3×3 stride 1 (`11,173,962` params) thay vì stem ImageNet 7×7 + MaxPool.

---

## 5. Dự Đoán Trước Khi Chạy & Đối Chiếu Thực Tế

| Thí nghiệm | Dự đoán trước khi chạy | Lý do dự đoán | Kết quả thực tế & Đối chiếu |
| --- | --- | --- | --- |
| **Author Repo vs Bản tự code (`L=16`)** | Chênh lệch Test Accuracy / Error nằm trong phạm vi `± std` giữa 3 seed | Cả hai dùng cùng ResNet-18 32×32 (`11.17M` params), cùng 9.000 train / 1.000 val, cùng SGD Nesterov + MultiStepLR và cùng toán tử che `0.0` sau Normalize | **Khớp dự đoán:** Author `84.04 ± 0.48%` vs Self `84.27 ± 0.75%` (`\|Δ\| = 0.23% < 0.75% std`; Val Acc gần như y hệt: `86.07%` vs `86.03%`). |
| **Cutout (`L=16`) vs Không Cutout (`L=0`)** | Cutout cải thiện Test Acc trên tập con 10k so với không Cutout | Tập train chỉ có 9.000 ảnh nên ResNet-18 dễ overfit vào vài vùng đặc trưng cục bộ; Cutout ép mạng học đặc trưng phân tán | **Khớp dự đoán:** Cải thiện trên cả hai bản — Author `+1.02%` (`83.02% → 84.04%`), Self `+0.39%` ở `L=16` (`83.88% → 84.27%`) và `+0.58%` ở `L=12` (`83.88% → 84.46%`). |
| **Ablation cạnh `0, 8, 12, 16, 20` px** | Tốt nhất tại **`L=12` hoặc `L=16`**; `L=8` nhẹ hơn; `L=20` (~39% diện tích) có thể quá gắt trên 9.000 ảnh | Ảnh 32×32 nhỏ; che tới ~39% khung hình khi tập train nhỏ có thể xóa trọn đặc trưng phân biệt của các lớp khó | **Khớp hoàn toàn:** Đỉnh tại **`L = 12 px`** (`84.46 ± 0.75%`), `L=8` (`84.43 ± 0.51%`) và `L=16` (`84.27 ± 0.75%`) sát nhau, còn **`L = 20 px` tụt mạnh xuống `82.26 ± 0.59%`** (`-1.62%` dưới baseline `L=0`). |
| **Inference ngoài CIFAR & ảnh che khuất** | Model Cutout bền vững hơn khi bị che khuất một phần; latency 2 model bằng nhau | Cutout tắt hoàn toàn lúc suy luận (không đổi FLOPs) nhưng giúp backbone tận dụng các bộ phận biên thay vì phụ thuộc 1 vùng | **Khớp phần lớn:** Top-3 tăng `+10%` trên cả tập sạch (`70% → 80%`) và tập che khuất (`30% → 40%`), xác suất nhãn đúng tập che khuất tăng `19.81% → 26.08%`, latency tương đương (`4.26 ms` vs `5.31 ms`). |

---

## 6. Kết Quả Thực Nghiệm Chi Tiết

### 6.1. Kiểm chứng bản tự code: Lưới 16 ảnh & đối chiếu toán học
Từ kết quả [outputs/results/p9_cutout_verification.json](outputs/results/p9_cutout_verification.json):
- Khi ép cùng tọa độ tâm `(cy, cx)` trên cùng tensor đầu vào trên 16 ảnh mẫu, sai số tuyệt đối lớn nhất giữa `author_repo.util.cutout.Cutout` và `src.cutout.PaperCutout` là **`0.0`** (`exact_match = true`).
- Vùng bị che hiển thị màu **xám trung tính** (giá trị `0.0` sau `Normalize`) và các ô vuông sát rìa đều được cắt biên tự nhiên khi tràn khỏi ảnh `32×32`.
- Tỷ lệ pixel thực tế bị che trung bình trên batch đo được là: `L=0: 0.0%`, `L=8: 5.96%` *(lý thuyết 6.25%)*, `L=12: 11.15%` *(lý thuyết 14.06%)*, `L=16: 19.56%` *(lý thuyết 25.00%)*, `L=20: 29.10%` *(lý thuyết 39.06%)* — chứng minh định lượng trực tiếp hiệu ứng **tràn biên** làm giảm diện tích che trung bình thực tế.

![Visual Check 16 Images](outputs/figures/p9_cutout_visual_check_16.png)
![Cutout Length Demo](outputs/figures/p9_cutout_lengths_demo.png)

### 6.2. Bảng 1: So sánh Paper vs Repo Tác Giả vs Bản Tự Code (ResNet-18, CIFAR-10)

| Nguồn / Phiên bản | Dữ liệu & Số seed | Test Accuracy (%) ↑ | Test Error (%) ↓ | Val Acc (%) | Stopped Epochs | Time/Epoch (T4) |
| --- | --- | ---: | ---: | ---: | --- | ---: |
| **Paper (No Cutout)** | 50k full, 5 runs | 95.28 | 4.72 | — | 200 | — |
| **Paper (Cutout L=16)** | 50k full, 5 runs | 96.01 | 3.99 | — | 200 | — |
| **Author Repo (No Cutout)** | 10k P2 subset, 3 seeds | 83.02 ± 0.96 | 16.98 ± 0.96 | 84.70 ± 0.98 | [95, 86, 86] | 7.13s |
| **Author Repo (Cutout L=16)** | 10k P2 subset, 3 seeds | 84.04 ± 0.48 | 15.96 ± 0.48 | 86.07 ± 0.53 | [85, 79, 92] | 7.25s |
| **Self-Coded (No Cutout)** | 10k P2 subset, 3 seeds | 83.88 ± 0.56 | 16.12 ± 0.56 | 85.37 ± 0.82 | [80, 109, 86] | 7.49s |
| **Self-Coded (Cutout L=16)** | 10k P2 subset, 3 seeds | 84.27 ± 0.75 | 15.73 ± 0.75 | 86.03 ± 0.52 | [105, 88, 85] | 7.53s |

- **Đối chiếu 2 bản cài đặt (`L=16`):** Chênh lệch giữa bản Repo tác giả (`84.04 ± 0.48%`) và bản Tự code (`84.27 ± 0.75%`) chỉ là **`0.23%`**, nhỏ hơn nhiều so với độ lệch chuẩn giữa các seed (`max std = 0.75%`). Độ chính xác trên tập Validation gần như trùng khớp (`86.07 ± 0.53%` vs `86.03 ± 0.52%`).
- **Tác động của Cutout (`L=16`):** Đều cải thiện so với baseline không Cutout trên cả bản repo tác giả (`+1.02%` Test Acc, giảm `1.02%` Test Error) lẫn bản tự code (`+0.39%` Test Acc tại `L=16`, và đạt tới `+0.58%` tại kích thước tối ưu `L=12`).

![Author vs Self-Coded Comparison](outputs/figures/p9_impl_comparison.png)

### 6.3. Bảng 2: Ablation Kích Thước Ô Vuông Cutout (Bản Tự Code, 3 Seeds)

| Cạnh ô vuông (px) | Diện tích che tối đa (thực tế TB) | Val Acc (%) | Test Accuracy (%) ↑ | Test Error (%) ↓ | Stopped Epochs (Best) | Time/Epoch |
| ---: | ---: | ---: | ---: | ---: | --- | ---: |
| **0 (No Cutout)** | 0.00% (0.00%) | 85.37 ± 0.82 | 83.88 ± 0.56 | 16.12 ± 0.56 | [80, 109, 86] ([65, 94, 71]) | 7.49s |
| **8** | 6.25% (5.96%) | 85.37 ± 0.52 | 84.43 ± 0.51 | 15.57 ± 0.51 | [78, 80, 110] ([63, 65, 95]) | 7.03s |
| **12** | 14.06% (11.15%) | **86.50 ± 0.59** | **84.46 ± 0.75** | **15.54 ± 0.75** | [102, 89, 89] ([87, 74, 74]) | 7.01s |
| **16** | 25.00% (19.56%) | 86.03 ± 0.52 | 84.27 ± 0.75 | 15.73 ± 0.75 | [105, 88, 85] ([90, 73, 70]) | 7.53s |
| **20** | 39.06% (29.10%) | 84.47 ± 0.37 | 82.26 ± 0.59 | 17.74 ± 0.59 | [101, 80, 79] ([86, 65, 64]) | 7.53s |

**Phân tích kết quả Ablation & theo từng lớp (`per_class_test_acc`):**
- Đường cong hiệu năng có dạng **chữ U ngược** rõ rệt: tăng từ `L=0` (`83.88%`) lên vùng tối ưu `L=8–16 px` và đạt đỉnh tại **`L = 12 px` (`84.46 ± 0.75%` Test Acc, `86.50 ± 0.59%` Val Acc)**.
- Khi tăng lên **`L = 20 px`**, Test Accuracy rơi mạnh xuống **`82.26 ± 0.59%`** (kém baseline `1.62%`). Nhìn vào độ chính xác từng lớp thấy rõ nguyên nhân: lớp khó và nhiều chi tiết mảnh như **`cat`** tụt từ `71.63 ± 1.08%` (`L=0`) và `70.23 ± 3.58%` (`L=12`) xuống còn **`60.67 ± 8.57%`** (`L=20`); tương tự **`deer`** giảm từ `83.07%` (`L=12`) xuống `77.87%` (`L=20`), **`bird`** giảm từ `79.13%` xuống `75.93%` vì ô `20×20` che mất gần như trọn vẹn thân/mặt động vật nhỏ trên ảnh `32×32`.

![Cutout Square Length Ablation](outputs/figures/p9_ablation_length.png)

### 6.4. Kết quả Inference (`inference.py`) trên 20 ảnh ngoài CIFAR-10 & Phân tích lỗi

Chạy `inference.py` so sánh trực tiếp `p9_cutout_len0/best_model.pt` vs `p9_cutout_len16/best_model.pt` trên bộ 20 ảnh ngoài CIFAR (`10` ảnh sạch + `10` ảnh bị che khuất một phần ~32–46% vùng trung tâm; trong phiên Colab offline ảnh dùng bộ mẫu `synthetic_fallback` lưu tại [outputs/results/p9_inference_comparison.json](outputs/results/p9_inference_comparison.json)):

| Tập ảnh đánh giá | Top-1 (No-Cutout vs Cutout L=16) | Top-3 (No-Cutout vs Cutout L=16) | Mean True-Class Prob | Độ trễ batch=1 (T4) |
| --- | ---: | ---: | ---: | ---: |
| **10 ảnh sạch (`clean`)** | 40.0% vs **40.0%** | 70.0% vs **80.0%** | 42.55% vs 39.12% | No-Cutout: `5.31 ± 3.60 ms` |
| **10 ảnh che khuất (`occluded`)** | 20.0% vs **20.0%** | 30.0% vs **40.0%** | 19.81% vs **26.08%** (`+6.27%`) | Cutout L=16: **`4.26 ± 0.48 ms`** (~235 FPS) |
| **Tổng 20 ảnh** | 30.0% vs 30.0% | 50.0% vs **60.0%** | 31.18% vs **32.60%** | Chênh lệch Top-1: `12/20` ảnh |

**Phân tích các ca điển hình & vì sao sai:**
- **Ca minh họa rõ lợi ích Cutout khi bị che khuất (`12_automobile_occluded`, `11_airplane_occluded`):** Trên ảnh ô tô bị khối đen che kín phần thân giữa chỉ chừa 2 bánh xe và đầu/đuôi, model **No-Cutout** sụp xuống đoán nhầm `ship (92.16%, prob đúng automobile = 0.14%)`; ngược lại model **Cutout `L=16` vẫn nhận đúng `automobile` với độ tin cậy `87.52%`** nhờ quen suy luận từ chi tiết rìa. Ở `11_airplane_occluded`, xác suất đúng gán cho `airplane` tăng gấp gần 4 lần (`8.78% → 32.84%`). Trên ảnh sạch `02_automobile_clean`, Cutout sửa sai `truck (58.3%)` thành `automobile (99.82%)`.
- **Ca sai & hạn chế domain shift:**
  1. Do 20 ảnh demo là ảnh vẽ hình học nền trơn (khi Colab không tải được Wikimedia) rồi nén xuống `32×32`, phân phối kết cấu khác xa ảnh tự nhiên CIFAR-10 nên cả hai model chỉ đạt Top-1 `40%` (sạch) và `20%` (che khuất) — đặc biệt các lớp động vật (`cat`, `deer`, `dog`, `frog`) dễ bị nhầm sang `ship`/`truck` khi có mảng màu đồng nhất.
  2. Ở `20_truck_occluded` (khối đen che đúng thùng xe tải phía sau chỉ còn lộ đầu kéo trắng và 2 bánh), Cutout `L=16` phân vân và nhầm sang `automobile (40.98% vs truck 37.74%)`, trong khi `No-Cutout` vẫn đoán `truck (89.06%)`. Điều này cho thấy khi phần đặc trưng phân biệt duy nhất giữa 2 lớp gần nhau (`truck` vs `automobile`) bị che mất, tính bất biến với che khuất cũng có giới hạn tự nhiên.

![Inference Comparison](outputs/figures/p9_inference_comparison.png)

---

## 7. Trả Lời 4 Câu Hỏi Kiểm Tra P9

### Câu 1: Cutout giống và khác Dropout ở điểm nào?
- **Giống nhau:** Cả hai đều là kỹ thuật regularization **ngẫu nhiên làm mất (zero-out) thông tin** trong quá trình train để tránh mạng phụ thuộc quá mức vào một tập nhỏ đặc trưng (ngăn co-adaptation), và đều **tắt hoàn toàn lúc inference**.
- **Khác nhau:**
  1. **Vị trí áp dụng:** Dropout đặt ở tầng ẩn/FC (hoặc SpatialDropout trên feature map); Cutout áp dụng trực tiếp lên **ảnh đầu vào** ở tầng dữ liệu.
  2. **Cấu trúc vùng xóa:** Dropout bỏ các neuron/pixel **rời rạc, độc lập** nên với ảnh tự nhiên có tương quan không gian cao, CNN dễ nội suy lại từ pixel kề bên; Cutout xóa cả một **khối vuông liên tục**, buộc CNN phải tìm bằng chứng ở vùng khác của vật thể hoặc ngữ cảnh xung quanh.
  3. **Hệ số tỷ lệ:** Dropout phải scale kích hoạt theo $\frac{1}{1-p}$ khi train/eval; Cutout gán `0.0` trong không gian đã chuẩn hóa 0-mean nên không scale lại cường độ phần còn lại.

### Câu 2: Vì sao paper cho phép ô vuông tràn ra ngoài biên ảnh?
1. **Tránh thiên vị phân phối vị trí (center bias):** Nếu ép ô vuông nằm trọn trong `[L/2, W - L/2]`, vùng trung tâm ảnh bị che với xác suất cao hơn hẳn vùng rìa. Lấy mẫu tâm đều trên `[0, W) × [0, H)` và clip ở biên giữ phân phối vị trí che đồng đều hơn.
2. **Đa dạng mức độ che khuất:** Khi ô vuông tràn biên, ảnh chỉ bị che một phần góc/cạnh thay vì mất trọn $L^2$ pixel trên mọi ảnh train. Bằng chứng thực nghiệm ở Mục 6.1 cho thấy ở `L=16`, tỷ lệ diện tích che trung bình thực tế là **`19.56%`** thay vì `25.00%`, giúp giảm nguy cơ xóa sạch vật thể trong ảnh.

### Câu 3: Mức cải thiện trên tập con nhỏ lớn hơn hay nhỏ hơn trên dữ liệu đầy đủ, vì sao?
- Trên CIFAR-10 đầy đủ (`50.000` train, 200 epoch), paper báo cáo test error giảm **`0.73%`** (`4.72% → 3.99%`).
- Trên tập con P2 (`9.000` train + Early Stopping `patience=15`):
  - **Bản repo tác giả (`L=16`):** giảm **`1.02%`** error (`16.98% → 15.96%`) — **lớn hơn** mức `0.73%` của paper vì trên tập nhỏ 9.000 ảnh, ResNet-18 (11.17M tham số) overfit mạnh hơn (Test Error nền cao ~16–17%), nên regularization đem lại biên cải thiện tuyệt đối rộng hơn.
  - **Bản tự code:** giảm **`0.39%`** ở `L=16` (`16.12% → 15.73%`) và **`0.58%`** ở `L=12` (`16.12% → 15.54%`) — thấp hơn nhẹ so với bản repo tác giả chủ yếu vì baseline `Self-Coded (No Cutout)` đã đạt tốt (`83.88 ± 0.56%` so với `83.02 ± 0.96%`) và phương sai giữa 3 seed trên tập nhỏ (`~0.5–0.96%`) lớn hơn đáng kể so với trên 50.000 ảnh.

### Câu 4: Kích thước ô vuông tốt nhất phụ thuộc vào điều gì?
1. **Độ phân giải ảnh & kích thước tương đối của vật thể:** Với `32×32`, số liệu Ablation cho thấy `L=12 px` (`11.15%` diện tích che thực tế) là tối ưu trên tập con 9.000 ảnh (`84.46%` Acc), trong khi `L=20 px` (`29.10%` thực tế) phá hủy quá nhiều thông tin của các lớp chi tiết nhỏ như `cat` (tụt `-10.96%`) và `deer`.
2. **Số lượng dữ liệu train & độ phức tạp bài toán (số lớp):** Khi dữ liệu đầy đủ (50k ảnh), mạng đủ mẫu để bù đắp mức che mạnh hơn (`L=16` tối ưu cho CIFAR-10), còn với ít dữ liệu mỗi lớp (tập con 10k hoặc CIFAR-100 chỉ 500 ảnh/lớp — paper cũng hạ xuống `L=8` cho CIFAR-100), ô vuông vừa phải (`L=12`) tránh làm mất hoàn toàn mẫu đặc trưng hiếm.
3. **Số lượng lỗ che (`n_holes`) và các phép augmentation đi kèm:** Tăng `n_holes` hoặc kết hợp RandomCrop mạnh đòi hỏi giảm `L` tương ứng để tổng diện tích mất mát không làm sai lệch nhãn ảnh.

---

## 8. Đánh Giá Tiêu Chí Đạt & Ghi Chú Mở Rộng

- **Tiêu chí 1 (Chênh lệch giữa bản tự code và bản repo trong mức nhiễu giữa các seed):** **Đạt** (`|84.27 - 84.04| = 0.23% < 0.75% std`).
- **Tiêu chí 2 (Cutout cải thiện so với không Cutout trên tập con):** **Đạt** (cải thiện trên cả repo tác giả `+1.02%` lẫn bản tự code `+0.39%` ở `L=16` và `+0.58%` ở `L=12`).
- **Tiêu chí 3 (Có bảng Ablation & đối chiếu paper/repo/self-coded, danh sách chỗ paper không nói rõ, inference):** **Đạt đầy đủ**.
- **Ghi chú mở rộng từ thực nghiệm:**
  1. Ở tất cả các cấu hình trên tập con 10k, Early Stopping `patience=15` thường dừng quanh epoch `78–110` (chỉ mới đi qua mốc giảm LR đầu tiên ở epoch `60`, chưa chạm mốc `120` và `160`). Trong một lần chạy thử nghiệm trước đó khi chưa ổn định, seed `42` thậm chí từng bị dừng sớm ngay tại epoch `54–60` trước cả khi LR giảm xuống `0.02`. Điều này cho thấy khi kết hợp `EarlyStopping` với `MultiStepLR` trên tập dữ liệu nhỏ, có thể cân nhắc đặt `patience` lớn hơn mốc giảm LR đầu tiên hoặc dùng Cosine Annealing để tránh dừng trước khi mô hình hội tụ sâu.
  2. Trên tập Val chỉ `1.000` ảnh, một biến động nhỏ `±0.5%` (5 ảnh) có thể dịch chuyển thời điểm dừng vài epoch; việc kiểm tra `3 seeds` là bắt buộc để tách hiệu ứng thật của thuật toán khỏi nhiễu khởi tạo.
