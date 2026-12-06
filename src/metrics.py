from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from src.dataset import CLASS_NAMES, NUM_CLASSES


def compute_iou_matrix(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    """
    Tự cài đặt IoU (Intersection over Union) giữa hai tập bounding box `xyxy`:
    - boxes1: Tensor [N, 4] (x1, y1, x2, y2)
    - boxes2: Tensor [M, 4] (x1, y1, x2, y2)
    Trả về: Tensor [N, M] giá trị IoU trong [0, 1].
    """
    if boxes1.numel() == 0 or boxes2.numel() == 0:
        return torch.zeros(
            (boxes1.shape[0], boxes2.shape[0]),
            dtype=torch.float32,
            device=boxes1.device,
        )

    b1 = boxes1.float()
    b2 = boxes2.float()

    area1 = (b1[:, 2] - b1[:, 0]).clamp(min=0.0) * (b1[:, 3] - b1[:, 1]).clamp(min=0.0)
    area2 = (b2[:, 2] - b2[:, 0]).clamp(min=0.0) * (b2[:, 3] - b2[:, 1]).clamp(min=0.0)

    # Giao (intersection) qua broadcasting [N, 1] với [1, M]
    inter_x1 = torch.maximum(b1[:, None, 0], b2[None, :, 0])
    inter_y1 = torch.maximum(b1[:, None, 1], b2[None, :, 1])
    inter_x2 = torch.minimum(b1[:, None, 2], b2[None, :, 2])
    inter_y2 = torch.minimum(b1[:, None, 3], b2[None, :, 3])

    inter_w = (inter_x2 - inter_x1).clamp(min=0.0)
    inter_h = (inter_y2 - inter_y1).clamp(min=0.0)
    inter_area = inter_w * inter_h

    union_area = area1[:, None] + area2[None, :] - inter_area
    return inter_area / union_area.clamp(min=1e-7)


def custom_nms(
    boxes: torch.Tensor,
    scores: torch.Tensor,
    iou_threshold: float = 0.5,
) -> torch.Tensor:
    """
    Tự cài đặt Non-Maximum Suppression (NMS) tham lam từ đầu bằng PyTorch thuần:
    1. Sắp xếp các box theo độ tin cậy giảm dần.
    2. Chọn box điểm cao nhất còn lại, loại bỏ mọi box có IoU > iou_threshold với nó.
    3. Lặp lại cho đến khi hết box.
    Trả về: LongTensor chứa chỉ số các box được giữ lại (theo thứ tự điểm giảm dần).
    """
    if boxes.numel() == 0:
        return torch.zeros((0,), dtype=torch.long, device=boxes.device)

    order = torch.argsort(scores.float(), descending=True, stable=True)
    keep: List[int] = []

    while order.numel() > 0:
        top_idx = int(order[0].item())
        keep.append(top_idx)
        if order.numel() == 1:
            break

        rest = order[1:]
        ious = compute_iou_matrix(boxes[top_idx : top_idx + 1], boxes[rest]).squeeze(0)
        order = rest[ious <= iou_threshold]

    return torch.tensor(keep, dtype=torch.long, device=boxes.device)


def batched_class_nms(
    boxes: torch.Tensor,
    scores: torch.Tensor,
    labels: torch.Tensor,
    iou_threshold: float = 0.5,
) -> torch.Tensor:
    """
    Áp dụng `custom_nms` độc lập theo từng lớp để hai object khác lớp chồng lấn
    nhau không bị triệt tiêu nhầm.
    """
    if boxes.numel() == 0:
        return torch.zeros((0,), dtype=torch.long, device=boxes.device)

    kept_parts: List[torch.Tensor] = []
    for cls_id in torch.unique(labels):
        cls_mask = labels == cls_id
        cls_indices = torch.nonzero(cls_mask, as_tuple=False).squeeze(1)
        cls_keep = custom_nms(boxes[cls_indices], scores[cls_indices], iou_threshold)
        kept_parts.append(cls_indices[cls_keep])

    if not kept_parts:
        return torch.zeros((0,), dtype=torch.long, device=boxes.device)

    kept = torch.cat(kept_parts, dim=0)
    # Sắp xếp lại toàn cục theo score giảm dần
    order = torch.argsort(scores[kept], descending=True, stable=True)
    return kept[order]


def _all_point_interpolated_ap(recalls: np.ndarray, precisions: np.ndarray) -> float:
    """Tính Average Precision nội suy mọi điểm (chuẩn VOC2010+ / COCO)."""
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def compute_ap_single_class(
    pred_boxes: torch.Tensor,
    pred_scores: torch.Tensor,
    pred_img_ids: Sequence[Any],
    gt_boxes: torch.Tensor,
    gt_img_ids: Sequence[Any],
    iou_threshold: float = 0.5,
    conf_thresh: float = 0.25,
    gt_ignore: Optional[Sequence[bool]] = None,
    pred_ignore_unmatched: Optional[Sequence[bool]] = None,
) -> Dict[str, Any]:
    """
    Tự viết hàm tính AP cho một lớp duy nhất tại ngưỡng IoU cho trước.
    Hỗ trợ khớp 1-1 tham lam theo điểm tin cậy giảm dần trên từng ảnh,
    và hỗ trợ tùy chọn `gt_ignore` (dùng khi đánh giá riêng tập con object nhỏ).
    """
    gt_ignore_arr = (
        np.asarray(gt_ignore, dtype=bool)
        if gt_ignore is not None
        else np.zeros((len(gt_img_ids),), dtype=bool)
    )
    num_valid_gt = int(np.sum(~gt_ignore_arr))

    if num_valid_gt == 0:
        return {
            "ap": float("nan"),
            "precision": 0.0,
            "recall": 0.0,
            "num_gt": 0,
            "num_pred": int(len(pred_img_ids)),
        }

    num_pred = len(pred_img_ids)
    if num_pred == 0:
        return {
            "ap": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "num_gt": num_valid_gt,
            "num_pred": 0,
        }

    # Gom chỉ số GT theo image_id để tra cứu nhanh
    gt_by_img: Dict[Any, List[int]] = {}
    for g_idx, img_id in enumerate(gt_img_ids):
        gt_by_img.setdefault(img_id, []).append(g_idx)

    gt_matched = np.zeros((len(gt_img_ids),), dtype=bool)
    order = torch.argsort(pred_scores.float(), descending=True, stable=True).cpu().numpy()

    tp_list: List[float] = []
    fp_list: List[float] = []
    kept_scores: List[float] = []

    pred_boxes_cpu = pred_boxes.float().cpu()
    gt_boxes_cpu = gt_boxes.float().cpu()
    pred_scores_cpu = pred_scores.float().cpu()

    for p_idx in order.tolist():
        img_id = pred_img_ids[p_idx]
        score_val = float(pred_scores_cpu[p_idx].item())
        g_indices = gt_by_img.get(img_id, [])

        if not g_indices:
            if pred_ignore_unmatched is not None and pred_ignore_unmatched[p_idx]:
                continue
            tp_list.append(0.0)
            fp_list.append(1.0)
            kept_scores.append(score_val)
            continue

        g_idx_tensor = torch.tensor(g_indices, dtype=torch.long)
        ious = compute_iou_matrix(
            pred_boxes_cpu[p_idx : p_idx + 1], gt_boxes_cpu[g_idx_tensor]
        ).squeeze(0).numpy()

        # Ưu tiên khớp GT hợp lệ (không bị ignore) trước, rồi mới tới GT bị ignore
        best_valid_iou = -1.0
        best_valid_g = -1
        best_ign_iou = -1.0
        best_ign_g = -1

        for local_i, g_idx in enumerate(g_indices):
            if gt_matched[g_idx]:
                continue
            iou_val = float(ious[local_i])
            if not gt_ignore_arr[g_idx]:
                if iou_val > best_valid_iou:
                    best_valid_iou = iou_val
                    best_valid_g = g_idx
            else:
                if iou_val > best_ign_iou:
                    best_ign_iou = iou_val
                    best_ign_g = g_idx

        if best_valid_iou >= iou_threshold and best_valid_g >= 0:
            gt_matched[best_valid_g] = True
            tp_list.append(1.0)
            fp_list.append(0.0)
            kept_scores.append(score_val)
        elif best_ign_iou >= iou_threshold and best_ign_g >= 0:
            # Khớp một object nằm ngoài dải kích thước đang lọc (không tính TP hay FP)
            continue
        else:
            if pred_ignore_unmatched is not None and pred_ignore_unmatched[p_idx]:
                continue
            tp_list.append(0.0)
            fp_list.append(1.0)
            kept_scores.append(score_val)

    if not tp_list:
        return {
            "ap": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "num_gt": num_valid_gt,
            "num_pred": 0,
        }

    tp_arr = np.asarray(tp_list, dtype=np.float64)
    fp_arr = np.asarray(fp_list, dtype=np.float64)
    scores_arr = np.asarray(kept_scores, dtype=np.float64)

    cum_tp = np.cumsum(tp_arr)
    cum_fp = np.cumsum(fp_arr)
    recalls = cum_tp / float(num_valid_gt)
    precisions = cum_tp / np.maximum(cum_tp + cum_fp, 1e-12)

    ap = _all_point_interpolated_ap(recalls, precisions)

    # Tính Precision & Recall tại ngưỡng conf_thresh (chuẩn báo cáo operating point)
    conf_mask = scores_arr >= conf_thresh
    if np.any(conf_mask):
        tp_conf = float(np.sum(tp_arr[conf_mask]))
        fp_conf = float(np.sum(fp_arr[conf_mask]))
        precision_op = tp_conf / max(tp_conf + fp_conf, 1e-12)
        recall_op = tp_conf / float(num_valid_gt)
    else:
        precision_op = 0.0
        recall_op = 0.0

    return {
        "ap": ap,
        "precision": float(precision_op),
        "recall": float(recall_op),
        "recall_all": float(recalls[-1]),
        "num_gt": num_valid_gt,
        "num_pred": int(len(tp_list)),
    }


def evaluate_detections(
    predictions: List[Dict[str, Any]],
    ground_truths: List[Dict[str, Any]],
    num_classes: int = NUM_CLASSES,
    class_names: Sequence[str] = CLASS_NAMES,
    conf_thresh: float = 0.25,
    small_rel_area_thresh: float = 0.04,
) -> Dict[str, Any]:
    """
    Đánh giá thống nhất cho mọi detector (Faster R-CNN, Mini YOLOv1, YOLOv5n, YOLOv8n):
    Đầu vào chuẩn hóa:
    - predictions: list dict {image_id, boxes [N,4] xyxy, scores [N], labels [N] 0-indexed}
    - ground_truths: list dict {image_id, boxes [M,4] xyxy, labels [M] 0-indexed, orig_size (H, W)}
    """
    # Map diện tích ảnh theo image_id để tính relative area cho phân tích object nhỏ
    img_area_map: Dict[Any, float] = {}
    for gt in ground_truths:
        orig_sz = gt.get("orig_size")
        if orig_sz is not None:
            if isinstance(orig_sz, torch.Tensor):
                h_val, w_val = float(orig_sz[0].item()), float(orig_sz[1].item())
            else:
                h_val, w_val = float(orig_sz[0]), float(orig_sz[1])
            img_area_map[gt["image_id"]] = max(h_val * w_val, 1.0)
        else:
            img_area_map[gt["image_id"]] = 1.0

    iou_thresholds = [round(0.5 + 0.05 * i, 2) for i in range(10)]

    # Chuẩn bị dữ liệu theo từng lớp
    ap_matrix = np.full((num_classes, len(iou_thresholds)), np.nan, dtype=np.float64)
    ap50_per_class: Dict[str, float] = {}
    precisions_50: List[float] = []
    recalls_50: List[float] = []
    recalls_all_50: List[float] = []

    small_aps_50: List[float] = []
    small_recalls_50: List[float] = []
    small_gt_total = 0

    for cls_id in range(num_classes):
        cls_name = class_names[cls_id] if cls_id < len(class_names) else f"class_{cls_id}"

        p_boxes_list: List[torch.Tensor] = []
        p_scores_list: List[torch.Tensor] = []
        p_img_ids: List[Any] = []
        p_rel_areas: List[float] = []

        for pred in predictions:
            lbls = pred["labels"]
            if len(lbls) == 0:
                continue
            mask = lbls == cls_id
            if not torch.any(mask):
                continue
            boxes_c = pred["boxes"][mask].float().cpu()
            scores_c = pred["scores"][mask].float().cpu()
            p_boxes_list.append(boxes_c)
            p_scores_list.append(scores_c)
            img_id = pred["image_id"]
            img_area = img_area_map.get(img_id, 1.0)
            areas_c = (
                (boxes_c[:, 2] - boxes_c[:, 0]).clamp(min=0.0)
                * (boxes_c[:, 3] - boxes_c[:, 1]).clamp(min=0.0)
                / img_area
            )
            p_img_ids.extend([img_id] * len(boxes_c))
            p_rel_areas.extend(areas_c.tolist())

        g_boxes_list: List[torch.Tensor] = []
        g_img_ids: List[Any] = []
        g_rel_areas: List[float] = []

        for gt in ground_truths:
            lbls = gt["labels"]
            if len(lbls) == 0:
                continue
            mask = lbls == cls_id
            if not torch.any(mask):
                continue
            boxes_c = gt["boxes"][mask].float().cpu()
            g_boxes_list.append(boxes_c)
            img_id = gt["image_id"]
            img_area = img_area_map.get(img_id, 1.0)
            areas_c = (
                (boxes_c[:, 2] - boxes_c[:, 0]).clamp(min=0.0)
                * (boxes_c[:, 3] - boxes_c[:, 1]).clamp(min=0.0)
                / img_area
            )
            g_img_ids.extend([img_id] * len(boxes_c))
            g_rel_areas.extend(areas_c.tolist())

        all_p_boxes = (
            torch.cat(p_boxes_list, dim=0)
            if p_boxes_list
            else torch.zeros((0, 4), dtype=torch.float32)
        )
        all_p_scores = (
            torch.cat(p_scores_list, dim=0)
            if p_scores_list
            else torch.zeros((0,), dtype=torch.float32)
        )
        all_g_boxes = (
            torch.cat(g_boxes_list, dim=0)
            if g_boxes_list
            else torch.zeros((0, 4), dtype=torch.float32)
        )

        for t_idx, iou_thr in enumerate(iou_thresholds):
            res = compute_ap_single_class(
                pred_boxes=all_p_boxes,
                pred_scores=all_p_scores,
                pred_img_ids=p_img_ids,
                gt_boxes=all_g_boxes,
                gt_img_ids=g_img_ids,
                iou_threshold=iou_thr,
                conf_thresh=conf_thresh,
            )
            ap_matrix[cls_id, t_idx] = res["ap"]
            if t_idx == 0:
                ap50_per_class[cls_name] = (
                    0.0 if np.isnan(res["ap"]) else float(res["ap"])
                )
                if res["num_gt"] > 0:
                    precisions_50.append(float(res["precision"]))
                    recalls_50.append(float(res["recall"]))
                    recalls_all_50.append(float(res.get("recall_all", res["recall"])))

        # Đánh giá riêng trên object nhỏ (diện tích tương đối < small_rel_area_thresh)
        if g_rel_areas:
            gt_ignore_small = [ra >= small_rel_area_thresh for ra in g_rel_areas]
            pred_ignore_large = [ra >= small_rel_area_thresh for ra in p_rel_areas]
            small_cnt = int(sum(1 for flag in gt_ignore_small if not flag))
            small_gt_total += small_cnt
            if small_cnt > 0:
                small_res = compute_ap_single_class(
                    pred_boxes=all_p_boxes,
                    pred_scores=all_p_scores,
                    pred_img_ids=p_img_ids,
                    gt_boxes=all_g_boxes,
                    gt_img_ids=g_img_ids,
                    iou_threshold=0.5,
                    conf_thresh=conf_thresh,
                    gt_ignore=gt_ignore_small,
                    pred_ignore_unmatched=pred_ignore_large,
                )
                if not np.isnan(small_res["ap"]):
                    small_aps_50.append(float(small_res["ap"]))
                    small_recalls_50.append(float(small_res["recall"]))

    valid_50 = ap_matrix[:, 0]
    mAP_50 = float(np.nanmean(valid_50)) if not np.all(np.isnan(valid_50)) else 0.0
    mAP_50_95 = float(np.nanmean(ap_matrix)) if not np.all(np.isnan(ap_matrix)) else 0.0

    return {
        "mAP_50": mAP_50,
        "mAP_50_95": mAP_50_95,
        "ap50_per_class": ap50_per_class,
        "precision": float(np.mean(precisions_50)) if precisions_50 else 0.0,
        "recall": float(np.mean(recalls_50)) if recalls_50 else 0.0,
        "recall_all": float(np.mean(recalls_all_50)) if recalls_all_50 else 0.0,
        "small_obj_mAP_50": float(np.mean(small_aps_50)) if small_aps_50 else 0.0,
        "small_obj_recall_50": float(np.mean(small_recalls_50)) if small_recalls_50 else 0.0,
        "small_obj_gt_count": small_gt_total,
    }


def verify_metrics_against_libraries(seed: int = 42) -> Dict[str, Any]:
    """
    Đối chiếu các hàm tự viết (IoU, NMS, AP/mAP) với `torchvision.ops` và `torchmetrics`:
    - `compute_iou_matrix` vs `torchvision.ops.box_iou`
    - `custom_nms` vs `torchvision.ops.nms`
    - `evaluate_detections` vs `torchmetrics.detection.MeanAveragePrecision`
    """
    import torchvision.ops as tv_ops

    rng = torch.Generator().manual_seed(seed)

    # 1. Đối chiếu IoU
    x1y1 = torch.rand((25, 2), generator=rng) * 300.0
    wh1 = torch.rand((25, 2), generator=rng) * 150.0 + 10.0
    b1 = torch.cat([x1y1, x1y1 + wh1], dim=1)

    x1y2 = torch.rand((18, 2), generator=rng) * 300.0
    wh2 = torch.rand((18, 2), generator=rng) * 150.0 + 10.0
    b2 = torch.cat([x1y2, x1y2 + wh2], dim=1)

    iou_custom = compute_iou_matrix(b1, b2)
    iou_tv = tv_ops.box_iou(b1, b2)
    iou_max_diff = float(torch.max(torch.abs(iou_custom - iou_tv)).item())

    # 2. Đối chiếu NMS
    scores = torch.rand((25,), generator=rng)
    keep_custom = custom_nms(b1, scores, iou_threshold=0.5)
    keep_tv = tv_ops.nms(b1, scores, iou_threshold=0.5)
    nms_exact_match = bool(torch.equal(keep_custom, keep_tv))

    # 3. Đối chiếu AP / mAP với torchmetrics
    preds: List[Dict[str, Any]] = []
    gts: List[Dict[str, Any]] = []
    tm_preds: List[Dict[str, torch.Tensor]] = []
    tm_gts: List[Dict[str, torch.Tensor]] = []

    for img_id in range(15):
        n_gt = int(torch.randint(2, 6, (1,), generator=rng).item())
        gx1y1 = torch.rand((n_gt, 2), generator=rng) * 320.0
        gwh = torch.rand((n_gt, 2), generator=rng) * 100.0 + 25.0
        g_boxes = torch.cat([gx1y1, gx1y1 + gwh], dim=1)
        g_labels = torch.randint(0, NUM_CLASSES, (n_gt,), generator=rng)

        # Tạo dự đoán: trộn các box gần GT + một số false positives
        n_fp = int(torch.randint(1, 5, (1,), generator=rng).item())
        jitter = (torch.rand((n_gt, 4), generator=rng) - 0.5) * 18.0
        tp_boxes = (g_boxes + jitter).clamp(min=0.0, max=512.0)
        tp_scores = 0.55 + 0.44 * torch.rand((n_gt,), generator=rng)
        tp_labels = g_labels.clone()

        fx1y1 = torch.rand((n_fp, 2), generator=rng) * 350.0
        fwh = torch.rand((n_fp, 2), generator=rng) * 90.0 + 20.0
        fp_boxes = torch.cat([fx1y1, fx1y1 + fwh], dim=1)
        fp_scores = 0.1 + 0.5 * torch.rand((n_fp,), generator=rng)
        fp_labels = torch.randint(0, NUM_CLASSES, (n_fp,), generator=rng)

        p_boxes = torch.cat([tp_boxes, fp_boxes], dim=0)
        p_scores = torch.cat([tp_scores, fp_scores], dim=0)
        p_labels = torch.cat([tp_labels, fp_labels], dim=0)

        preds.append(
            {
                "image_id": img_id,
                "boxes": p_boxes,
                "scores": p_scores,
                "labels": p_labels,
            }
        )
        gts.append(
            {
                "image_id": img_id,
                "boxes": g_boxes,
                "labels": g_labels,
                "orig_size": (512, 512),
            }
        )
        tm_preds.append({"boxes": p_boxes, "scores": p_scores, "labels": p_labels})
        tm_gts.append({"boxes": g_boxes, "labels": g_labels})

    custom_res = evaluate_detections(preds, gts, num_classes=NUM_CLASSES, class_names=CLASS_NAMES)

    tm_map50 = None
    tm_map50_95 = None
    tm_error = None
    try:
        from torchmetrics.detection import MeanAveragePrecision

        metric = MeanAveragePrecision(iou_type="bbox", class_metrics=True)
        metric.update(tm_preds, tm_gts)
        tm_out = metric.compute()
        tm_map50 = float(tm_out["map_50"].item())
        tm_map50_95 = float(tm_out["map"].item())
    except Exception as exc:
        tm_error = str(exc)

    report = {
        "iou_max_abs_diff": iou_max_diff,
        "iou_passed": iou_max_diff < 1e-6,
        "nms_exact_match": nms_exact_match,
        "custom_mAP_50": custom_res["mAP_50"],
        "custom_mAP_50_95": custom_res["mAP_50_95"],
        "torchmetrics_mAP_50": tm_map50,
        "torchmetrics_mAP_50_95": tm_map50_95,
        "map50_abs_diff": (
            abs(custom_res["mAP_50"] - tm_map50) if tm_map50 is not None else None
        ),
        "map50_95_abs_diff": (
            abs(custom_res["mAP_50_95"] - tm_map50_95)
            if tm_map50_95 is not None
            else None
        ),
        "torchmetrics_error": tm_error,
    }

    print("\n=== ĐỐI CHIẾU HÀM TỰ VIẾT VỚI THƯ VIỆN CHUẨN ===")
    print(f"  IoU vs torchvision.ops.box_iou : max_diff = {iou_max_diff:.2e} (Pass={report['iou_passed']})")
    print(f"  NMS vs torchvision.ops.nms     : exact_match = {nms_exact_match}")
    if tm_map50 is not None:
        print(
            f"  mAP@0.5       : custom={custom_res['mAP_50']:.4f} vs torchmetrics={tm_map50:.4f} "
            f"(diff={report['map50_abs_diff']:.4f})"
        )
        print(
            f"  mAP@[0.5:0.95]: custom={custom_res['mAP_50_95']:.4f} vs torchmetrics={tm_map50_95:.4f} "
            f"(diff={report['map50_95_abs_diff']:.4f})"
        )
    else:
        print(f"  [Cảnh báo] Không chạy được torchmetrics: {tm_error}")

    return report
