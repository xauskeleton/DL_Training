"""
Thư mục src/ chứa toàn bộ mã nguồn cốt lõi của project Detection (P3 Faster R-CNN & P4 YOLO):
- dataset.py      : Tải African Wildlife, đổi nhãn YOLO -> xyxy, EDA & tạo DataLoader.
- metrics.py      : Tự viết IoU, NMS, AP, mAP@0.5 & mAP@[0.5:0.95], đối chiếu thư viện.
- models.py       : Faster R-CNN MobileNetV3-Large-FPN & Mini YOLOv1 (ResNet-18 + YOLOv1Loss).
- engine.py       : Vòng lặp train/eval FP32, Early Stopping, TensorBoard & đo FPS batch=1.
- sanity_check.py : Kiểm tra Karpathy Recipe (mẫu + vẽ box, initial loss, overfit 1 batch).
- utils.py        : Cố định seed, đọc YAML config, EarlyStopping, lưu/nạp checkpoint, optimizer/scheduler.
- visualize.py    : Vẽ EDA, đường cong train, per-class AP, so sánh 4 model & lưới phân tích lỗi.
"""
