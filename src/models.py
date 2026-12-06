from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torchvision
from torchvision.models import ResNet18_Weights, resnet18
from torchvision.models.detection import (
    FasterRCNN_MobileNet_V3_Large_FPN_Weights,
    fasterrcnn_mobilenet_v3_large_fpn,
)
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.rpn import RPNHead

from src.dataset import NUM_CLASSES
from src.metrics import batched_class_nms, compute_iou_matrix


def build_faster_rcnn_mobilenet_v3(
    num_classes: int = NUM_CLASSES + 1,
    pretrained: bool = True,
    trainable_backbone_layers: int = 6,
    min_size: int = 512,
    max_size: int = 800,
    rpn_post_nms_top_n_train: int = 1000,
    rpn_post_nms_top_n_test: int = 1000,
    anchor_mode: str = "default",
    box_nms_thresh: float = 0.5,
    box_score_thresh: float = 0.05,
) -> nn.Module:
    """
    Khởi tạo Faster R-CNN với backbone MobileNetV3-Large-FPN (nhẹ, chạy nhanh trên Kaggle T4).
    Hỗ trợ đầy đủ các ablation của P3:
    - Số proposal sau RPN (`rpn_post_nms_top_n_train`, `rpn_post_nms_top_n_test`: 1000 / 300 / 50)
    - Kích thước anchor (`anchor_mode`: "default" vs "large_only")
    - Đóng băng backbone (`trainable_backbone_layers`: 0 vs 6)
    - Ngưỡng NMS ở RoI head (`box_nms_thresh`: 0.3 / 0.5 / 0.7)
    """
    weights = FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT if pretrained else None
    model = fasterrcnn_mobilenet_v3_large_fpn(
        weights=weights,
        trainable_backbone_layers=trainable_backbone_layers,
        min_size=min_size,
        max_size=max_size,
        rpn_post_nms_top_n_train=rpn_post_nms_top_n_train,
        rpn_post_nms_top_n_test=rpn_post_nms_top_n_test,
        box_nms_thresh=box_nms_thresh,
        box_score_thresh=box_score_thresh,
    )

    # Đảm bảo pre_nms_top_n >= post_nms_top_n và đồng bộ giá trị post_nms_top_n
    model.rpn._post_nms_top_n["training"] = int(rpn_post_nms_top_n_train)
    model.rpn._post_nms_top_n["testing"] = int(rpn_post_nms_top_n_test)
    model.rpn._pre_nms_top_n["training"] = max(
        int(model.rpn._pre_nms_top_n["training"]), int(rpn_post_nms_top_n_train)
    )
    model.rpn._pre_nms_top_n["testing"] = max(
        int(model.rpn._pre_nms_top_n["testing"]), int(rpn_post_nms_top_n_test)
    )

    # Thay AnchorGenerator nếu chạy ablation chỉ dùng anchor lớn
    mode = str(anchor_mode).lower()
    if mode == "large_only":
        num_levels = len(model.rpn.anchor_generator.sizes)
        large_sizes = ((128, 256, 512),) * num_levels
        aspect_ratios = ((0.5, 1.0, 2.0),) * num_levels
        anchor_gen = AnchorGenerator(sizes=large_sizes, aspect_ratios=aspect_ratios)
        model.rpn.anchor_generator = anchor_gen
        model.rpn.head = RPNHead(
            model.backbone.out_channels,
            anchor_gen.num_anchors_per_location()[0],
        )
    elif mode != "default":
        raise ValueError(f"anchor_mode '{anchor_mode}' không hợp lệ ('default' hoặc 'large_only').")

    # Thay classification + regression head cho 5 lớp (background + 4 lớp động vật)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

    return model


class MiniYOLOv1(nn.Module):
    """
    Mini YOLOv1 tự build từ đầu theo ý tưởng Redmon et al. (2016):
    - Backbone: ResNet-18 pretrained ImageNet (cắt bỏ avgpool + fc, giữ đến layer4 -> 512 kênh, stride 32).
    - Với ảnh 448x448, đầu ra layer4 có kích thước 14x14:
      + Nếu grid_size = 7: Conv stride=2 giảm về 7x7.
      + Nếu grid_size = 14: Conv stride=1 giữ nguyên 14x14.
    - Mỗi ô lưới dự đoán `num_boxes * 5 + num_classes` giá trị:
      [tx, ty, tw, th, conf] x num_boxes (qua sigmoid vào (0, 1)) + class_logits (raw logits).
    """

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        grid_size: int = 7,
        num_boxes: int = 2,
        pretrained_backbone: bool = True,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.num_classes = int(num_classes)
        self.grid_size = int(grid_size)
        self.num_boxes = int(num_boxes)

        weights = ResNet18_Weights.DEFAULT if pretrained_backbone else None
        backbone_full = resnet18(weights=weights)
        self.backbone = nn.Sequential(
            backbone_full.conv1,
            backbone_full.bn1,
            backbone_full.relu,
            backbone_full.maxpool,
            backbone_full.layer1,
            backbone_full.layer2,
            backbone_full.layer3,
            backbone_full.layer4,
        )

        if self.grid_size == 7:
            adapter = nn.Conv2d(512, 512, kernel_size=3, stride=2, padding=1, bias=False)
        elif self.grid_size == 14:
            adapter = nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1, bias=False)
        else:
            adapter = nn.Sequential(
                nn.AdaptiveAvgPool2d((self.grid_size, self.grid_size)),
                nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1, bias=False),
            )

        out_channels = self.num_boxes * 5 + self.num_classes
        self.det_head = nn.Sequential(
            adapter,
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(512, 256, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Dropout2d(p=dropout),
            nn.Conv2d(256, out_channels, kernel_size=1, stride=1, padding=0),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.backbone(x)
        raw = self.det_head(feat)  # [B, 5*B_box + C, S, S]
        raw = raw.permute(0, 2, 3, 1).contiguous()  # [B, S, S, 5*B_box + C]

        box_dim = self.num_boxes * 5
        box_part = torch.sigmoid(raw[..., :box_dim])
        cls_logits = raw[..., box_dim:]
        return torch.cat([box_part, cls_logits], dim=-1)


class YOLOv1Loss(nn.Module):
    """
    Hàm mất mát YOLOv1 tự viết:
    - Box coordinate loss (x, y, sqrt(w), sqrt(h)) với trọng số `lambda_coord`
    - Objectness loss (responsible predictor -> 1.0, các predictor khác -> 0.0) với `lambda_obj`, `lambda_noobj`
    - Classification loss (CrossEntropy trên các ô có object) với `lambda_class`
    """

    def __init__(
        self,
        grid_size: int = 7,
        num_boxes: int = 2,
        num_classes: int = NUM_CLASSES,
        lambda_coord: float = 5.0,
        lambda_obj: float = 1.0,
        lambda_noobj: float = 0.5,
        lambda_class: float = 1.0,
    ):
        super().__init__()
        self.grid_size = int(grid_size)
        self.num_boxes = int(num_boxes)
        self.num_classes = int(num_classes)
        self.lambda_coord = float(lambda_coord)
        self.lambda_obj = float(lambda_obj)
        self.lambda_noobj = float(lambda_noobj)
        self.lambda_class = float(lambda_class)
        self.ce_loss = nn.CrossEntropyLoss(reduction="sum")

    def forward(
        self, preds: torch.Tensor, targets: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        - preds  : [B, S, S, 5*num_boxes + num_classes]
        - targets: [B, S, S, 5 + num_classes] -> [x_cell, y_cell, w_norm, h_norm, obj, one_hot_cls]
        """
        bsz, S, _, _ = preds.shape
        device = preds.device

        box_preds = preds[..., : self.num_boxes * 5].view(
            bsz, S, S, self.num_boxes, 5
        )
        cls_logits = preds[..., self.num_boxes * 5 :]  # [B, S, S, C]

        obj_mask = targets[..., 4] > 0.5  # [B, S, S]
        noobj_mask = ~obj_mask

        # Lưới tọa độ ô (col, row) để chuyển (x_cell, y_cell) -> tọa độ chuẩn hóa [0, 1] tính IoU
        grid_y, grid_x = torch.meshgrid(
            torch.arange(S, device=device, dtype=torch.float32),
            torch.arange(S, device=device, dtype=torch.float32),
            indexing="ij",
        )
        grid_x = grid_x[None, :, :, None]  # [1, S, S, 1]
        grid_y = grid_y[None, :, :, None]

        # Chuyển box dự đoán sang xyxy chuẩn hóa trong [0, 1] (detach để chọn responsible predictor)
        with torch.no_grad():
            p_cx = (grid_x + box_preds[..., 0]) / float(S)
            p_cy = (grid_y + box_preds[..., 1]) / float(S)
            p_w = box_preds[..., 2]
            p_h = box_preds[..., 3]
            p_xyxy = torch.stack(
                [p_cx - 0.5 * p_w, p_cy - 0.5 * p_h, p_cx + 0.5 * p_w, p_cy + 0.5 * p_h],
                dim=-1,
            )  # [B, S, S, num_boxes, 4]

            t_cx = (grid_x + targets[..., 0:1]) / float(S)
            t_cy = (grid_y + targets[..., 1:2]) / float(S)
            t_w = targets[..., 2:3]
            t_h = targets[..., 3:4]
            t_xyxy = torch.stack(
                [t_cx - 0.5 * t_w, t_cy - 0.5 * t_h, t_cx + 0.5 * t_w, t_cy + 0.5 * t_h],
                dim=-1,
            )  # [B, S, S, 1, 4]

            inter_x1 = torch.maximum(p_xyxy[..., 0], t_xyxy[..., 0])
            inter_y1 = torch.maximum(p_xyxy[..., 1], t_xyxy[..., 1])
            inter_x2 = torch.minimum(p_xyxy[..., 2], t_xyxy[..., 2])
            inter_y2 = torch.minimum(p_xyxy[..., 3], t_xyxy[..., 3])
            inter_area = (inter_x2 - inter_x1).clamp(min=0.0) * (
                inter_y2 - inter_y1
            ).clamp(min=0.0)
            p_area = (p_xyxy[..., 2] - p_xyxy[..., 0]).clamp(min=0.0) * (
                p_xyxy[..., 3] - p_xyxy[..., 1]
            ).clamp(min=0.0)
            t_area = (t_xyxy[..., 2] - t_xyxy[..., 0]).clamp(min=0.0) * (
                t_xyxy[..., 3] - t_xyxy[..., 1]
            ).clamp(min=0.0)
            ious = inter_area / (p_area + t_area - inter_area).clamp(min=1e-7)  # [B, S, S, num_boxes]

            best_box_idx = torch.argmax(ious, dim=-1)  # [B, S, S]
            resp_mask = torch.zeros_like(ious, dtype=torch.bool)
            resp_mask.scatter_(-1, best_box_idx.unsqueeze(-1), True)
            resp_mask = resp_mask & obj_mask.unsqueeze(-1)  # [B, S, S, num_boxes]

        # 1. Coordinate loss (chỉ trên responsible box ở ô có object)
        if torch.any(resp_mask):
            resp_boxes = box_preds[resp_mask]  # [N_obj, 5]
            gt_boxes = targets[..., :4][obj_mask]  # [N_obj, 4]

            loss_xy = torch.sum(
                (resp_boxes[:, 0] - gt_boxes[:, 0]) ** 2
                + (resp_boxes[:, 1] - gt_boxes[:, 1]) ** 2
            )
            loss_wh = torch.sum(
                (torch.sqrt(resp_boxes[:, 2].clamp(min=1e-6)) - torch.sqrt(gt_boxes[:, 2].clamp(min=1e-6))) ** 2
                + (torch.sqrt(resp_boxes[:, 3].clamp(min=1e-6)) - torch.sqrt(gt_boxes[:, 3].clamp(min=1e-6))) ** 2
            )
            loss_coord = self.lambda_coord * (loss_xy + loss_wh) / float(bsz)
        else:
            loss_coord = torch.tensor(0.0, device=device)

        # 2. Objectness loss
        if self.lambda_obj > 0.0 or self.lambda_noobj > 0.0:
            if torch.any(resp_mask):
                conf_resp = box_preds[..., 4][resp_mask]
                loss_obj = self.lambda_obj * torch.sum((conf_resp - 1.0) ** 2) / float(bsz)
            else:
                loss_obj = torch.tensor(0.0, device=device)

            # Các box không chịu trách nhiệm ở ô có object + toàn bộ box ở ô nền
            non_resp_in_obj = obj_mask.unsqueeze(-1) & (~resp_mask)
            noobj_all_mask = noobj_mask.unsqueeze(-1).expand_as(resp_mask) | non_resp_in_obj
            conf_noobj = box_preds[..., 4][noobj_all_mask]
            loss_noobj = self.lambda_noobj * torch.sum(conf_noobj ** 2) / float(bsz)
        else:
            loss_obj = torch.tensor(0.0, device=device)
            loss_noobj = torch.tensor(0.0, device=device)

        # 3. Classification loss (CrossEntropy trên các ô có object)
        if torch.any(obj_mask):
            obj_cls_logits = cls_logits[obj_mask]  # [N_obj, C]
            obj_cls_targets = torch.argmax(targets[..., 5:][obj_mask], dim=-1)  # [N_obj]
            ce_sum = self.ce_loss(obj_cls_logits, obj_cls_targets)
            loss_cls = self.lambda_class * ce_sum / float(bsz)
            loss_cls_mean = float((ce_sum / float(len(obj_cls_targets))).item())
        else:
            loss_cls = torch.tensor(0.0, device=device)
            loss_cls_mean = 0.0

        total_loss = loss_coord + loss_obj + loss_noobj + loss_cls
        stats = {
            "loss_total": float(total_loss.item()),
            "loss_coord": float(loss_coord.item()),
            "loss_obj": float(loss_obj.item()),
            "loss_noobj": float(loss_noobj.item()),
            "loss_cls": float(loss_cls.item()),
            "loss_cls_mean": loss_cls_mean,
        }
        return total_loss, stats


def decode_yolov1_predictions(
    preds: torch.Tensor,
    orig_sizes: List[Tuple[int, int]],
    grid_size: int = 7,
    num_boxes: int = 2,
    num_classes: int = NUM_CLASSES,
    conf_thresh: float = 0.05,
    nms_thresh: float = 0.5,
) -> List[Dict[str, torch.Tensor]]:
    """
    Giải mã tensor dự đoán Mini YOLOv1 [B, S, S, 5*B_box + C] sang danh sách dict
    chuẩn `{boxes: [N, 4] pixel xyxy gốc, scores: [N], labels: [N] 0-indexed}`.
    Dùng `batched_class_nms` (tự viết từ P3).
    """
    bsz, S, _, _ = preds.shape
    device = preds.device

    box_preds = preds[..., : num_boxes * 5].view(bsz, S, S, num_boxes, 5)
    cls_probs = torch.softmax(preds[..., num_boxes * 5 :], dim=-1)  # [B, S, S, C]

    grid_y, grid_x = torch.meshgrid(
        torch.arange(S, device=device, dtype=torch.float32),
        torch.arange(S, device=device, dtype=torch.float32),
        indexing="ij",
    )

    outputs: List[Dict[str, torch.Tensor]] = []
    for i in range(bsz):
        orig_h, orig_w = orig_sizes[i]
        cls_score_max, cls_idx = torch.max(cls_probs[i], dim=-1)  # [S, S]

        obj_conf = box_preds[i, ..., 4]
        scores_grid = obj_conf * cls_score_max.unsqueeze(-1)  # [S, S, B_box]

        cx = (grid_x.unsqueeze(-1) + box_preds[i, ..., 0]) / float(S)
        cy = (grid_y.unsqueeze(-1) + box_preds[i, ..., 1]) / float(S)
        bw = box_preds[i, ..., 2]
        bh = box_preds[i, ..., 3]

        x1 = ((cx - 0.5 * bw) * float(orig_w)).clamp(min=0.0, max=float(orig_w))
        y1 = ((cy - 0.5 * bh) * float(orig_h)).clamp(min=0.0, max=float(orig_h))
        x2 = ((cx + 0.5 * bw) * float(orig_w)).clamp(min=0.0, max=float(orig_w))
        y2 = ((cy + 0.5 * bh) * float(orig_h)).clamp(min=0.0, max=float(orig_h))

        boxes_flat = torch.stack([x1, y1, x2, y2], dim=-1).reshape(-1, 4)
        scores_flat = scores_grid.reshape(-1)
        labels_flat = cls_idx.unsqueeze(-1).expand(-1, -1, num_boxes).reshape(-1)

        valid = (
            (scores_flat >= conf_thresh)
            & ((boxes_flat[:, 2] - boxes_flat[:, 0]) > 1.0)
            & ((boxes_flat[:, 3] - boxes_flat[:, 1]) > 1.0)
        )
        boxes_v = boxes_flat[valid]
        scores_v = scores_flat[valid]
        labels_v = labels_flat[valid]

        if boxes_v.numel() > 0:
            keep = batched_class_nms(
                boxes_v, scores_v, labels_v, iou_threshold=nms_thresh
            )
            # Giới hạn tối đa 100 box mỗi ảnh giống chuẩn detector
            keep = keep[:100]
            outputs.append(
                {
                    "boxes": boxes_v[keep].detach().cpu(),
                    "scores": scores_v[keep].detach().cpu(),
                    "labels": labels_v[keep].detach().cpu(),
                }
            )
        else:
            outputs.append(
                {
                    "boxes": torch.zeros((0, 4), dtype=torch.float32),
                    "scores": torch.zeros((0,), dtype=torch.float32),
                    "labels": torch.zeros((0,), dtype=torch.int64),
                }
            )

    return outputs


def build_model(config: Dict[str, Any]) -> nn.Module:
    """Factory khởi tạo mô hình detection từ cấu hình YAML."""
    model_cfg = config.get("model", {})
    name = str(model_cfg.get("name", "faster_rcnn_mobilenet_v3")).lower()

    if name in ("faster_rcnn_mobilenet_v3", "faster_rcnn", "frcnn"):
        data_cfg = config.get("data", {})
        num_fg = int(data_cfg.get("num_classes", NUM_CLASSES))
        return build_faster_rcnn_mobilenet_v3(
            num_classes=num_fg + 1,
            pretrained=bool(model_cfg.get("pretrained", True)),
            trainable_backbone_layers=int(model_cfg.get("trainable_backbone_layers", 6)),
            min_size=int(model_cfg.get("min_size", 512)),
            max_size=int(model_cfg.get("max_size", 800)),
            rpn_post_nms_top_n_train=int(model_cfg.get("rpn_post_nms_top_n_train", 1000)),
            rpn_post_nms_top_n_test=int(model_cfg.get("rpn_post_nms_top_n_test", 1000)),
            anchor_mode=str(model_cfg.get("anchor_mode", "default")),
            box_nms_thresh=float(model_cfg.get("box_nms_thresh", 0.5)),
            box_score_thresh=float(model_cfg.get("box_score_thresh", 0.05)),
        )

    if name in ("mini_yolov1", "yolov1"):
        data_cfg = config.get("data", {})
        return MiniYOLOv1(
            num_classes=int(data_cfg.get("num_classes", NUM_CLASSES)),
            grid_size=int(model_cfg.get("grid_size", 7)),
            num_boxes=int(model_cfg.get("num_boxes", 2)),
            pretrained_backbone=bool(model_cfg.get("pretrained", True)),
            dropout=float(model_cfg.get("dropout", 0.2)),
        )

    raise ValueError(f"Mô hình '{name}' không được hỗ trợ trong src/models.py.")
