# Giai đoạn 2 (`p3-detection`) — Object Detection: 4 Model / 4 Config

Branch `p3-detection` triển khai **4 model** (mỗi model **1 config duy nhất**) cho **P3 (Faster R-CNN)** và **P4 (YOLO)** trong [lo-trinh-project-deep-learning.md](lo-trinh-project-deep-learning.md) trên bộ dữ liệu **African Wildlife**, giữ nguyên quy tắc **FP32**, **Early Stopping theo Validation `mAP@0.5`**, **Karpathy Sanity Check**, **TensorBoard**, và **tách riêng 2 model thư viện Ultralytics (`YOLOv5n`, `YOLOv8n`)** sang script độc lập chạy ít epoch.

---

## 1. Cấu Trúc Thư Mục & Mã Nguồn

```text
DL_Training/
├── configs/
│   ├── default.yaml           # Model 1 (P3): Faster R-CNN MobileNetV3-Large-FPN (15 epochs, FP32)
│   ├── p4_mini_yolov1.yaml    # Model 2 (P4A): Mini YOLOv1 tự build trên ResNet-18 (60 epochs, FP32)
│   ├── p4_yolov5n.yaml        # Model 3 (P4B): Ultralytics YOLOv5n tách riêng (yolov5nu.pt, 20 epochs, FP32)
│   └── p4_yolov8n.yaml        # Model 4 (P4B): Ultralytics YOLOv8n tách riêng (yolov8n.pt, 20 epochs, FP32)
├── src/
│   ├── dataset.py             # Tải African Wildlife, đổi nhãn YOLO -> xyxy, EDA, FRCNN & YOLOv1 Datasets
│   ├── metrics.py             # Tự viết IoU, NMS, AP, mAP@0.5, mAP@[0.5:0.95], Small-Obj AP & đối chiếu thư viện
│   ├── models.py              # Faster R-CNN MobileNetV3-Large-FPN & MiniYOLOv1 + YOLOv1Loss + Decoder
│   ├── engine.py              # Vòng lặp train/eval FP32, Early Stopping, TensorBoard, đo FPS batch=1
│   ├── sanity_check.py        # Karpathy checklist: kiểm tra + vẽ box sau DataLoader, initial loss, overfit 1 batch
│   ├── utils.py               # Seed, YAML loader, EarlyStopping, checkpoint, optimizer & scheduler
│   └── visualize.py           # EDA plots, training curves, per-class AP, error analysis & 4-model grids
├── main.py                    # Chạy Faster R-CNN (configs/default.yaml) hoặc Mini YOLOv1 (configs/p4_mini_yolov1.yaml)
├── train_ultralytics.py       # Script TÁCH RIÊNG cho Ultralytics YOLOv5n & YOLOv8n (ít epoch)
├── run_experiments.py         # Chạy toàn bộ 4 model hoặc từng suite (hỗ trợ song song 2×T4)
├── inference.py               # Suy luận 1 model hoặc --compare_all ghép bảng 4 model trên ảnh ngoài
├── p3_detection.ipynb         # Notebook chạy trên Kaggle (2×T4) / Colab
├── requirements.txt           # Thư viện cần thiết (ultralytics, torchmetrics, faster-coco-eval...)
└── README.md                  # Hướng dẫn chạy lại, dự đoán trước, checklist & báo cáo
```

---

## 2. Hướng Dẫn Cài Đặt & Chạy Lại

```bash
pip install -r requirements.txt
```

### 2.1. EDA & Đối chiếu IoU / NMS / AP tự viết với thư viện
```bash
python run_experiments.py --suite eda
```

### 2.2. Chạy từng model (mỗi model 1 config)
```bash
# 1. P3 — Faster R-CNN MobileNetV3-Large-FPN
python main.py --config configs/default.yaml

# 2. P4A — Mini YOLOv1 (tự build trên ResNet-18)
python main.py --config configs/p4_mini_yolov1.yaml

# 3. P4B — Tách riêng Ultralytics YOLOv5n (ít epoch)
python train_ultralytics.py --config configs/p4_yolov5n.yaml --epochs 20

# 4. P4B — Tách riêng Ultralytics YOLOv8n (ít epoch)
python train_ultralytics.py --config configs/p4_yolov8n.yaml --epochs 20
```

### 2.3. Chạy trọn gói hoặc tổng hợp bảng & Inference
```bash
# Chạy tuần tự/song song 2×T4 toàn bộ 4 model + tổng hợp
python run_experiments.py --suite all

# Chỉ tổng hợp bảng & biểu đồ 4 model từ kết quả đã chạy
python run_experiments.py --suite compare

# Suy luận ghép bảng 4 model trên thư mục ảnh ngoài (~20 ảnh)
python inference.py --input path/to/external_images/ --compare_all --conf_thresh 0.5
```

---

## 3. Dữ Liệu — African Wildlife (Ultralytics)

- **Nguồn:** `https://github.com/ultralytics/assets/releases/download/v0.0.0/african-wildlife.zip` (tự động tải bằng `src/dataset.py`).
- **Quy mô:** **1.504 ảnh**, **4 lớp** (`0: buffalo`, `1: elephant`, `2: rhino`, `3: zebra`), chia cố định sẵn bởi bộ dữ liệu gốc:
  - **Train:** `1.052` ảnh (Faster R-CNN dùng Random Horizontal Flip + ColorJitter; Mini YOLOv1 dùng Random Horizontal Flip + Mild Scale/Shift + ColorJitter).
  - **Validation:** `225` ảnh (dùng cho Early Stopping theo `val mAP@0.5`, không augment).
  - **Test:** `227` ảnh (chỉ đánh giá đúng 1 lần ở cuối).
- **Chuyển đổi nhãn:** Nhãn gốc định dạng YOLO chuẩn hóa `(cls, cx, cy, w, h)` dùng trực tiếp cho YOLOv5n/YOLOv8n; với Faster R-CNN, hàm `yolo_to_xyxy` trong [src/dataset.py](src/dataset.py) đổi sang pixel `(x1, y1, x2, y2)` và cộng `+1` vào nhãn (`1..4`, dành `0` cho background).

---

## 4. Ghi Chú Kiến Trúc (Faster R-CNN MobileNetV3 & YOLOv5n vs YOLOv8n)

1. **Faster R-CNN MobileNetV3-Large-FPN:** Dùng `fasterrcnn_mobilenet_v3_large_fpn` theo gợi ý lộ trình (`min_size=512`, `batch=4`, FP32, `SGD lr=0.005`, `MultiStepLR` giảm 10× ở epoch 10/15, `patience=3`).
2. **Mini YOLOv1 (ResNet-18):** Backbone `resnet18` pretrained ImageNet trích xuất đặc trưng `14×14×512` từ ảnh `448×448`, qua conv head tạo lưới `7×7×(2*5 + 4)`, loss tự viết gồm coordinate loss ($\lambda_{\text{coord}}=5$), objectness loss ($\lambda_{\text{obj}}=1, \lambda_{\text{noobj}}=0.5$) và Cross-Entropy class loss ($\lambda_{\text{class}}=1$).
3. **YOLOv5n (`yolov5nu.pt`) vs YOLOv8n (`yolov8n.pt`):**
   - Trong gói `ultralytics` mới, `yolov5nu.pt` kết hợp backbone **C3 + SPPF** của YOLOv5 với **decoupled anchor-free head**.
   - **YOLOv8n** thay khối **C3** bằng **C2f** (nhiều nhánh gradient flow hơn), dùng **anchor-free decoupled head** kết hợp **Distribution Focal Loss (DFL)** và **Task-Aligned Assigner (TAL)**.
   - Tham số train chính của Ultralytics (được `train_ultralytics.py` trích lại từ `args.yaml`): `mosaic=1.0`, `fliplr=0.5`, `hsv_h/s/v`, `lr0=0.01`, `lrf=0.01`, `warmup_epochs=3.0`, `amp=False` (FP32).

---

## 5. Dự Đoán Trước Khi Chạy (Bắt Buộc Trước Khi Có Số Liệu Thực Tế)

| Model | Config | Kết quả kỳ vọng | Lý do dự đoán | Kết quả thực tế |
| :--- | :--- | :--- | :--- | :--- |
| **Faster R-CNN (MobileNetV3-Large-FPN)** | [configs/default.yaml](configs/default.yaml) | Đạt **mAP@0.5 ≥ 70%**, FPS trung bình (~15–30 FPS trên T4) | Pretrained COCO + FPN đa tầng + RoI Align khớp tốt 4 lớp động vật, nhưng stage RPN + RoI Align chạy tuần tự làm chậm hơn one-stage | *(Điền sau khi chạy)* |
| **Mini YOLOv1 (ResNet-18)** | [configs/p4_mini_yolov1.yaml](configs/p4_mini_yolov1.yaml) | Đạt **mAP@0.5 ≥ 40%** (~45–60%), nhanh hơn Faster R-CNN | One-stage lưới `7×7` không có FPN đa tỷ lệ và mỗi ô chỉ dự đoán 1 lớp nên định vị kém hơn trên object nhỏ hoặc nhiều object gần nhau | *(Điền sau khi chạy)* |
| **YOLOv5n (Ultralytics, 20 ep)** | [configs/p4_yolov5n.yaml](configs/p4_yolov5n.yaml) | **mAP@0.5 cao (~80–90%+)**, FPS rất cao | Backbone C3 + PAN-FPN + Mosaic augmentation giúp học nhanh ngay cả với 20 epoch trên tập dữ liệu nhỏ | *(Điền sau khi chạy)* |
| **YOLOv8n (Ultralytics, 20 ep)** | [configs/p4_yolov8n.yaml](configs/p4_yolov8n.yaml) | **mAP@0.5 & mAP@[0.5:0.95] dẫn đầu**, nhỉnh hơn YOLOv5n trên object nhỏ, FPS rất cao | Khối C2f + anchor-free decoupled head + DFL cho hộp khít hơn và tận dụng gradient tốt hơn trong 20 epoch | *(Điền sau khi chạy)* |

---

## 6. Checklist Sanity Check Trước Khi Train (Karpathy Recipe)

Tích hợp tự động trong [src/sanity_check.py](src/sanity_check.py):
- [x] **Sanity Check 0 (DataLoader + Vẽ Box):** Kiểm tra `x2 > x1`, `y2 > y1`, nhãn đúng dải (`1..4` cho Faster R-CNN, `0..3` cho YOLO) và xuất lưới ảnh `outputs/figures/{exp}_dataloader_samples.png`.
- [x] **Sanity Check 1 (Initial Loss):** Với Faster R-CNN kiểm tra `loss_classifier ≈ ln(5) = 1.6094`; với Mini YOLOv1 kiểm tra `loss_cls_mean ≈ ln(4) = 1.3863` và loss hữu hạn.
- [x] **Sanity Check 2 (Overfit 1 Batch):** Deep-copy model, chạy 40–60 bước FP32 trên 1 mini-batch nhỏ, xác nhận gradient khác 0 và loss giảm mạnh.

---

## 7. Bảng Kết Quả Thực Nghiệm *(Cập nhật sau khi chạy Kaggle)*

*(Sau khi chạy `python run_experiments.py --suite compare`, dán bảng từ `outputs/results/p3_p4_summary.md` vào đây.)*

| Model | Params (M) | mAP@0.5 | mAP@[0.5:0.95] | Small-Obj AP@0.5 | Precision | Recall | FPS (Batch=1) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Faster R-CNN (MobileNetV3-FPN) | | | | | | | |
| Mini YOLOv1 (ResNet-18) | | | | | | | |
| YOLOv5n (Ultralytics, 20 ep) | | | | | | | |
| YOLOv8n (Ultralytics, 20 ep) | | | | | | | |

---

## 8. Câu Hỏi Kiểm Tra Trọng Tâm (P3 & P4)

- **Two-stage (Faster R-CNN):** Stage 1 (RPN) đề xuất vùng nghi có vật thể (*objectness* + tinh chỉnh anchor box) bất kể lớp; Stage 2 (RoI Align + Fast R-CNN head) trích đặc trưng chuẩn kích thước từ từng proposal để phân loại cụ thể từng lớp và tinh chỉnh box lần hai.
- **RPN gán nhãn anchor:** Dương nếu `IoU >= 0.7` với một GT hoặc là anchor có IoU cao nhất với GT đó; âm nếu `IoU < 0.3` với mọi GT; khoảng `[0.3, 0.7)` bị bỏ qua khi tính loss.
- **RoI Align vs RoI Pooling:** RoI Pooling lượng tử hóa tọa độ thực về lưới số nguyên gây lệch vị trí (*misalignment*), rất hại cho box nhỏ; RoI Align dùng nội suy song tuyến (*bilinear interpolation*) tại 4 điểm lấy mẫu trong mỗi bin nên giữ chính xác tọa độ.
- **NMS:** Loại bỏ các box trùng lặp cùng chỉ vào một object; nhưng nếu hai object cùng lớp đứng che khuất nhau nhiều (`IoU > nms_thresh`), NMS có thể xóa nhầm box của object thứ hai.
- **mAP@0.5 vs mAP@[0.5:0.95]:** `mAP@0.5` chỉ đòi hỏi IoU ≥ 0.5; `mAP@[0.5:0.95]` lấy trung bình qua 10 ngưỡng từ 0.50 đến 0.95 nên khắt khe hơn nhiều về độ khít của box.
- **Vì sao YOLO nhanh hơn Faster R-CNN & hạn chế ô lưới YOLOv1:** YOLO dự đoán thẳng box + lớp trong một lượt forward (không qua bước chọn/cắt hàng trăm proposal như RPN + RoI Align); tuy nhiên YOLOv1 chỉ gán tối đa 1 lớp cho mỗi ô lưới nên khi hai object khác lớp hoặc nhiều object nhỏ rơi vào cùng một ô thì mô hình chắc chắn bỏ sót.
- **Mosaic augmentation:** Ghép 4 ảnh vào 1 khung giúp tăng số object trên mỗi batch, tạo bối cảnh đa dạng và thu nhỏ kích thước tương đối của vật thể — rất hữu ích khi dữ liệu ít (~1.052 ảnh train).
- **Vì sao object nhỏ khó với cả hai họ:** Qua nhiều tầng stride (tổng stride 16–32), đặc trưng của vật thể nhỏ chỉ còn vài pixel trên feature map, tín hiệu dễ hòa lẫn vào nền và IoU rất nhạy với sai số 1–2 pixel.
