"""
Thư mục src/ chứa toàn bộ mã nguồn cốt lõi của nhánh p3-visionTrans (Vision Transformer):
- dataset.py           : Tải CIFAR-10 / CIFAR-100, lấy tập con stratified cố định theo seed,
                         FastCIFARDataset (RAM) và GPUBatchTransform (32x32 & 224x224).
- models.py            : MiniViT (tự build từ đầu), ResNet18CIFAR (tái sử dụng từ P2),
                         ViT-B/16 & ResNet-50 pretrained (timm, hỗ trợ Linear Probe / Full Fine-tune).
- attention_rollout.py : Tính toán và chồng bản đồ chú ý (Attention Rollout - Abnar & Zuidema, 2020)
                         cho cả ViT-B/16 pretrained (timm) lẫn MiniViT tự build.
- engine.py            : Vòng lặp train_one_epoch, evaluate (Top-1 & Top-5), fit (Early Stopping,
                         TensorBoard, đo thời gian/epoch & Peak VRAM).
- sanity_check.py      : Karpathy checklist (mẫu DataLoader, loss ~ ln(C), overfit 1 batch + grad).
- utils.py             : Cố định seed, đọc YAML, EarlyStopping, checkpoint, optimizer/scheduler factory.
- visualize.py         : Biểu đồ Learning Curves, Confusion Matrix, Per-Class Acc, Error Analysis,
                         so sánh ViT vs CNN, Ablation và lưới Attention Rollout.
"""
