# Giai đoạn 6 — P9 (`p9_cutout`): Tái hiện Paper Cutout (DeVries & Taylor, 2017)

Branch `p9_cutout` triển khai đầy đủ **P9 — Tái hiện paper Cutout** (*DeVries & Taylor, 2017 — "Improved Regularization of Convolutional Neural Networks with Cutout"*, [arXiv:1708.04552](https://arxiv.org/abs/1708.04552), repo chính thức [uoguelph-mlrg/Cutout](https://github.com/uoguelph-mlrg/Cutout)) dựa trực tiếp trên bộ khung **P2 (`p2-cnn`)** và tập con **CIFAR-10 (10.000 ảnh train+val, giữ nguyên 10.000 ảnh test)**.

---

## 1. Cấu Trúc Thư Mục & Mã Nguồn

```text
DL_Training/
├── author_repo/                    # Bản chuyển thể từ repo chính thức uoguelph-mlrg/Cutout
│   ├── model/resnet.py             # ResNet-18 bản 32x32 (11,173,962 params), gỡ Variable lỗi thời
│   ├── util/cutout.py              # Lớp Cutout(n_holes, length) nguyên bản từ repo tác giả
│   ├── util/misc.py                # CSVLogger cập nhật tương thích Python 3
│   ├── train.py                    # Giữ nguyên CLI README + tập con P2 + Early Stopping (patience=15)
│   └── PATCH_NOTES.md              # Ghi chép chi tiết toàn bộ lỗi PyTorch 2.x và chỗ phải sửa
├── configs/
│   ├── default.yaml                # Mặc định: ResNet-18 + Cutout tự code L=16 (SGD Nesterov + MultiStepLR)
│   ├── p9_cutout_len0.yaml         # Không Cutout (baseline tự code, length=0)
│   ├── p9_cutout_len8.yaml         # Ablation Cutout cạnh 8 px (6.25% diện tích)
│   ├── p9_cutout_len12.yaml        # Ablation Cutout cạnh 12 px (14.06% diện tích)
│   ├── p9_cutout_len16.yaml        # Cutout cạnh 16 px (25.00% diện tích — chuẩn paper cho CIFAR-10)
│   └── p9_cutout_len20.yaml        # Ablation Cutout cạnh 20 px (39.06% diện tích)
├── src/
│   ├── cutout.py                   # Bản tự code Cutout (PaperCutout + cutout_cifar10_batch GPU vectorized)
│   ├── dataset.py                  # Tập con CIFAR-10 cố định của P2 (9.000 train / 1.000 val / 10.000 test)
│   ├── models.py                   # ResNet18CIFAR (32x32, 11,173,962 params)
│   ├── engine.py                   # Training loop + Early Stopping + GPU Augmentation + Cutout + TensorBoard
│   ├── sanity_check.py             # Karpathy checklist trước train
│   ├── utils.py                    # Seed, YAML, EarlyStopping, SGD Nesterov, MultiStepLR
│   └── visualize.py                # Lưới 16 ảnh đối chiếu, biểu đồ so sánh bản cài đặt & ablation length
├── main.py                         # Huấn luyện & đánh giá 1 cấu hình YAML (+ báo cáo cả Test Acc & Test Error)
├── run_experiments.py              # Chạy trọn bộ P9 bằng 1 lệnh (hỗ trợ song song 2×T4 + heartbeat)
├── inference.py                    # Suy luận đơn lẻ hoặc so sánh trực tiếp No-Cutout vs Cutout (ảnh sạch & che khuất)
├── p9_cutout.ipynb                 # Notebook Kaggle 2×T4 / Colab thực thi toàn bộ P9
└── README.md                       # Tài liệu hướng dẫn, báo cáo đối chiếu & trả lời câu hỏi kiểm tra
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
Chuỗi trên sẽ tự động thực hiện tuần tự:
1. `--suite verify_cutout`: vẽ lưới 16 ảnh đối chiếu bản repo tác giả vs bản tự code (`outputs/figures/p9_cutout_visual_check_16.png`) và kiểm tra sai số số học tuyệt đối = `0.0`.
2. `--suite author_repo`: chạy repo tác giả (`author_repo/train.py`) có và không Cutout qua 3 seed `[42, 43, 44]`.
3. `--suite ablation`: chạy bản tự code với 5 kích thước `0, 8, 12, 16, 20` px qua 3 seed `[42, 43, 44]`.
4. `--suite report`: tổng hợp Bảng 1, Bảng 2 và vẽ biểu đồ tại `outputs/results/p9_summary.md` và `outputs/figures/`.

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
- **Model:** ResNet-18 bản 32×32 (`conv1` 3×3 stride 1, không MaxPool đầu), **`11,173,962` tham số**, chạy **FP32**.
- **Hyperparams (theo repo tác giả + Early Stopping P9):**
  - Optimizer: `SGD`, `lr=0.1`, `momentum=0.9`, `weight_decay=5e-4`, `nesterov=True`.
  - LR Scheduler: `MultiStepLR(milestones=[60, 120, 160], gamma=0.2)`.
  - Batch size: `128`, tối đa `200` epoch, **Early Stopping theo Validation Accuracy với `patience=15`**.
  - Seeds: `[42, 43, 44]` (báo cáo **Test Accuracy** và **Test Error** dưới dạng `mean ± std`).

---

## 4. Ghi Chép Nghiên Cứu Bắt Buộc

### 4.1. Các lỗi gặp & chỗ phải sửa khi chạy repo của tác giả (`uoguelph-mlrg/Cutout`)
*(Chi tiết đầy đủ nằm tại [author_repo/PATCH_NOTES.md](author_repo/PATCH_NOTES.md)):*

1. **`IndexError: invalid index of a 0-dim tensor` tại `loss.data[0]`:** PyTorch hiện đại trả tensor 0-chiều cho scalar loss; sửa thành `loss.item()`.
2. **`Variable(images, volatile=True)` lỗi thời khi đánh giá:** `volatile=True` không còn tác dụng trong PyTorch 2.x khiến eval vẫn giữ đồ thị tính toán gây tốn VRAM; gỡ `Variable` và dùng `model.eval()` + `@torch.no_grad()`.
3. **`scheduler.step(epoch)` đặt đầu vòng lặp epoch:** Bị deprecated và gây lỗi bỏ qua bước LR đầu trên PyTorch >= 1.1; chuyển `scheduler.step()` xuống cuối epoch sau `optimizer.step()`.
4. **`(pred == labels.data).sum()` trả về GPU Tensor:** Khi ghi vào `CSVLogger` thành chuỗi `tensor(...)`; sửa bằng `.sum().item()`.
5. **Gọi `.cuda()` cứng & `open(..., 'w')` không `newline=""`:** Chuyển sang `device = torch.device(...)` để không lỗi nếu test trên CPU và thêm `newline=""` cho CSV.
6. **Rò rỉ tập Test & thiếu Early Stopping:** Repo gốc dùng toàn bộ 50.000 ảnh train và đánh giá `test_loader` ở **mỗi epoch** (không có tập validation). Đã sửa sang tách đúng 9.000 train / 1.000 val (`subset_seed=42`) với hai instance dataset riêng (val không dính aug/Cutout), thêm Early Stopping `patience=15` theo `val_acc`, và chỉ đánh giá `test_loader` **1 lần** ở cuối bằng checkpoint validation tốt nhất.

### 4.2. Danh sách những chỗ paper không nói rõ (phải đối chiếu repo mới chắc chắn)
1. **Che trước hay sau khi chuẩn hóa (`Normalize`), và giá trị điền là gì?**
   - Paper nói gán pixel bị che về `0` (zero-masking), nhưng nếu gán `0` *trước* `Normalize` thì sau chuẩn hóa sẽ thành `-mean/std ≈ -1.99` (ô đen gắt).
   - Đối chiếu `train.py` cho thấy `Cutout` đặt **sau** `ToTensor()` và `Normalize(...)`, tức `0.0` trong tensor đã chuẩn hóa tương ứng với **màu trung bình của toàn bộ tập dữ liệu** (xám nhạt trung tính), giữ phân phối kích hoạt có trung bình xấp xỉ 0.
2. **Ô vuông có được phép tràn ra ngoài biên ảnh và xác suất áp dụng là bao nhiêu?**
   - Paper giải thích ngắn gọn ở Section 3 rằng việc đặt tâm ở bất kỳ vị trí nào (cho phép ô vuông không hoàn toàn nằm trong ảnh) giúp tăng hiệu quả.
   - Xem `util/cutout.py` thấy cụ thể: tâm `(x, y)` lấy ngẫu nhiên đều trên `[0, W) × [0, H)`, tọa độ hộp `y ± length//2` được `np.clip(..., 0, H/W)`, và **mọi ảnh train đều áp dụng Cutout với xác suất `p = 1.0`** (khác với Random Erasing mặc định `p = 0.5`).
3. **Cách xử lý khi `length` là số lẻ:**
   - Repo viết `y1 = clip(y - length // 2, 0, h)` và `y2 = clip(y + length // 2, 0, h)`, nên nếu `length` lẻ sẽ che cạnh `length - 1`. Với các kích thước chẵn của P9 (`8, 12, 16, 20`) thì hoàn toàn chính xác tuyệt đối.
4. **Hằng số chuẩn hóa CIFAR-10 và chi tiết kiến trúc ResNet-18 / lịch LR:**
   - Paper không ghi rõ bộ `(mean, std)` chính xác đến chữ số thập phân nào và hệ số giảm LR của `MultiStepLR`.
   - Trong `train.py`: repo dùng `[125.3, 123.0, 113.9]/255` và `[63.0, 62.1, 66.7]/255` (bộ P2 dùng chuẩn `0.4914, 0.4822, 0.4465` / `0.2470, 0.2435, 0.2616`), lịch LR giảm tại `[60, 120, 160]` với **`gamma = 0.2`** (không phải 0.1), và ResNet-18 dùng stem Conv 3×3 stride 1 (chuẩn CIFAR, `11.17M` params) chứ không phải stem ImageNet 7×7 + MaxPool.

---

## 5. Dự Đoán Trước Khi Chạy (Pre-Experiment Predictions)

| Thí nghiệm | Dự đoán trước khi chạy | Lý do dự đoán |
| --- | --- | --- |
| **Author Repo vs Bản tự code (`L=16`)** | Chênh lệch Test Accuracy / Error nằm trong phạm vi `± std` giữa 3 seed | Cả hai dùng cùng ResNet-18 32×32, cùng 9.000 train / 1.000 val, cùng SGD Nesterov + MultiStepLR và cùng toán tử che `0.0` sau Normalize |
| **Cutout (`L=16`) vs Không Cutout (`L=0`)** | Cutout `L=16` cải thiện khoảng `+0.8%` đến `+2.0%` Test Acc so với không Cutout trên tập con 10k | Tập train chỉ có 9.000 ảnh nên ResNet-18 (11.17M params) rất dễ học tủ vùng đặc trưng cục bộ; Cutout giúp regularization và tổng quát hóa tốt hơn |
| **Ablation cạnh `0, 8, 12, 16, 20` px** | Tốt nhất tại **`L=12` hoặc `L=16`**; `L=8` cải thiện ít; `L=20` bắt đầu giảm nhẹ hoặc mất ổn định | `L=8` (6.25% diện tích) có thể chưa che đủ trọn một bộ phận đặc trưng; `L=20` (39.06%) xóa quá lớn trên ảnh 32×32 khi dữ liệu train ít |
| **Inference ngoài CIFAR & ảnh che khuất** | Model Cutout giữ độ chính xác/độ tự tin cao hơn trên ảnh bị che khuất một phần; latency 2 model bằng nhau | Cutout không thay đổi kiến trúc lúc infer nên latency bằng nhau, nhưng buộc trọng số tận dụng đa vùng đặc trưng nên bền vững hơn trước vật cản |

---

## 6. Bảng Kết Quả Thực Nghiệm *(Điền sau khi chạy `python run_experiments.py --suite all` trên GPU)*

### Bảng 1: Đối chiếu Paper vs Repo Tác Giả vs Bản Tự Code (ResNet-18, CIFAR-10)

| Nguồn / Phiên bản | Dữ liệu & Số seed | Test Accuracy (%) ↑ | Test Error (%) ↓ | Val Acc (%) | Stopped Epochs |
| --- | --- | ---: | ---: | ---: | --- |
| **Paper (No Cutout)** | 50k full, 5 runs | 95.28 | 4.72 | — | 200 |
| **Paper (Cutout L=16)** | 50k full, 5 runs | 96.01 | 3.99 | — | 200 |
| **Author Repo (No Cutout)** | 10k P2 subset, 3 seeds | *(Điền từ p9_summary.md)* | | | |
| **Author Repo (Cutout L=16)** | 10k P2 subset, 3 seeds | *(Điền từ p9_summary.md)* | | | |
| **Self-Coded (No Cutout)** | 10k P2 subset, 3 seeds | *(Điền từ p9_summary.md)* | | | |
| **Self-Coded (Cutout L=16)** | 10k P2 subset, 3 seeds | *(Điền từ p9_summary.md)* | | | |

### Bảng 2: Ablation Kích Thước Ô Vuông Cutout (Bản Tự Code, 3 Seeds)

| Cạnh ô vuông (px) | Diện tích che tối đa | Val Acc (%) | Test Accuracy (%) ↑ | Test Error (%) ↓ | Stopped Epochs |
| ---: | ---: | ---: | ---: | ---: | --- |
| **0 (No Cutout)** | 0.00% | *(Điền sau chạy)* | | | |
| **8** | 6.25% | *(Điền sau chạy)* | | | |
| **12** | 14.06% | *(Điền sau chạy)* | | | |
| **16** | 25.00% | *(Điền sau chạy)* | | | |
| **20** | 39.06% | *(Điền sau chạy)* | | | |

---

## 7. Trả Lời 4 Câu Hỏi Kiểm Tra P9

### Câu 1: Cutout giống và khác Dropout ở điểm nào?
- **Giống nhau:** Cả hai đều là kỹ thuật regularization hoạt động bằng cách **ngẫu nhiên làm mất (zero-out) thông tin** trong quá trình train nhằm ngăn mạng phụ thuộc quá mức vào một số ít đặc trưng (ngăn co-adaptation), và đều **tắt hoàn toàn lúc inference**.
- **Khác nhau:**
  1. **Vị trí áp dụng:** Dropout thường đặt ở các tầng ẩn/FC (hoặc SpatialDropout ở feature map); Cutout áp dụng trực tiếp lên **ảnh đầu vào** ở tầng dữ liệu.
  2. **Cấu trúc vùng bị xóa:** Dropout bỏ các đơn vị **rời rạc, độc lập** nhau. Với dữ liệu ảnh có tương quan không gian rất cao giữa các pixel kề nhau, nếu bỏ pixel rời rạc thì mạng dễ dàng nội suy lại từ pixel lân cận; Cutout xóa cả một **khối vuông liên tục**, buộc CNN phải tìm bằng chứng ở vùng ảnh khác hoàn toàn.
  3. **Hệ số tỷ lệ kích hoạt:** Dropout phải nhân scale $\frac{1}{1-p}$ (inverted dropout) để giữ kỳ vọng giá trị không đổi; Cutout gán `0.0` trong không gian đã chuẩn hóa 0-mean nên không scale lại cường độ phần còn lại.

### Câu 2: Vì sao paper cho phép ô vuông tràn ra ngoài biên ảnh?
1. **Tránh thiên vị phân phối vị trí (center bias):** Nếu ép ô vuông nằm trọn bên trong ảnh `[L/2, W - L/2]`, các pixel ở vùng trung tâm ảnh sẽ bị che với xác suất cao hơn nhiều so với các pixel ở rìa ảnh. Cho phép tâm rơi tự do trên toàn lưới `[0, W) × [0, H)` và clip ở biên giúp xác suất che tại các vùng đồng đều hơn.
2. **Không bắt buộc mọi ảnh đều mất trọn `L×L` diện tích:** Khi ô vuông tràn biên, một phần ảnh vẫn giữ được phần lớn đối tượng (chỉ bị khuyết góc hoặc cạnh), tạo sự đa dạng về mức độ che khuất trong tập train.

### Câu 3: Mức cải thiện trên tập con nhỏ lớn hơn hay nhỏ hơn trên dữ liệu đầy đủ, vì sao?
- Trong paper trên CIFAR-10 đầy đủ (`50.000` train), test error giảm từ `4.72%` xuống `3.99%` (giảm `0.73%` tuyệt đối, tương đương giảm ~15.5% lỗi tương đối).
- Trên tập con `9.000` ảnh train:
  - **Về mặt lý thuyết regularization:** Tập con nhỏ khiến mô hình dễ overfit mạnh vào tập train hơn nên Cutout có nhiều dư địa để giảm overfit hơn (mức cải thiện tuyệt đối tính bằng % thường **lớn hơn hoặc ngang** nếu mô hình học đủ lâu qua các mốc giảm LR).
  - **Tuy nhiên xét điều kiện thực nghiệm tập con + Early Stopping (`patience=15`):** Nếu validation curve dao động sớm trước các mốc giảm LR (`epoch 60, 120`), Early Stopping có thể dừng sớm khi Cutout chưa kịp tận dụng hết giai đoạn tinh chỉnh LR thấp, hoặc phương sai giữa các seed lớn hơn trên 1.000 ảnh validation làm chênh lệch trung bình kém ổn định hơn so với trên 50.000 ảnh. Cần đối chiếu trực tiếp số đo thực nghiệm ở Bảng 1 để kết luận trên tập con này.

### Câu 4: Kích thước ô vuông tốt nhất phụ thuộc vào điều gì?
1. **Độ phân giải ảnh & tỷ lệ kích thước vật thể:** Ảnh 32×32 có vật thể chiếm phần lớn khung hình (CIFAR-10) hợp `L=16`; nếu vật thể nhỏ hơn nhiều hoặc ảnh mật độ cao nhiều chi tiết (như số nhà SVHN), ô vuông quá lớn có thể che mất hoàn toàn chữ số mục tiêu khiến nhãn thành vô nghĩa.
2. **Số lượng mẫu & độ đa dạng lớp (vd CIFAR-10 vs CIFAR-100):** CIFAR-100 chỉ có 500 ảnh/lớp (50 ảnh/lớp nếu lấy 10%), nhiều lớp giống nhau nên trong paper CIFAR-100 dùng ô vuông nhỏ hơn (`L=8` thay vì `L=16`) để không xóa mất đặc trưng phân biệt tinh tế.
3. **Số lượng ô vuông (`n_holes`) và các phép augmentation khác:** Tăng `n_holes` hoặc kết hợp với RandomCrop mạnh đòi hỏi giảm `L` để tổng diện tích bị che không phá hủy quá nhiều thông tin ảnh.
