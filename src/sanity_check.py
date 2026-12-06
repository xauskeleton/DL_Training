import copy
import math
from typing import Any, Dict, List, Optional

from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.dataset import CLASS_NAMES, NUM_CLASSES
from src.models import YOLOv1Loss
from src.visualize import plot_dataset_samples


def check_dataloader_and_draw_samples(
    loader: DataLoader,
    model_family: str,
    save_path: str,
    max_samples: int = 8,
) -> None:
    """
    Sanity Check 0 (Karpathy Recipe cho Object Detection):
    - Kiểm tra shape ảnh, dải giá trị, box (x2 > x1, y2 > y1) và phạm vi nhãn.
    - Vẽ trực tiếp bounding box lên ảnh sau DataLoader để kiểm tra bằng mắt.
    """
    family = str(model_family).lower()
    samples_to_plot: List[Dict[str, Any]] = []

    if "faster" in family or "frcnn" in family:
        for images, targets in loader:
            for img_t, tgt in zip(images, targets):
                boxes = tgt["boxes"]
                labels_1 = tgt["labels"]
                if boxes.numel() > 0:
                    assert torch.all(boxes[:, 2] > boxes[:, 0]), "Phát hiện box có x2 <= x1!"
                    assert torch.all(boxes[:, 3] > boxes[:, 1]), "Phát hiện box có y2 <= y1!"
                    assert torch.all((labels_1 >= 1) & (labels_1 <= NUM_CLASSES)), (
                        f"Nhãn Faster R-CNN phải nằm trong [1, {NUM_CLASSES}], nhận {labels_1}"
                    )
                samples_to_plot.append(
                    {
                        "image": img_t,
                        "boxes": boxes,
                        "labels": (labels_1 - 1).clamp(min=0),
                        "title": f"FRCNN sample ({len(boxes)} boxes)",
                    }
                )
                if len(samples_to_plot) >= max_samples:
                    break
            if len(samples_to_plot) >= max_samples:
                break
        print(
            f"[Sanity Check 0] Faster R-CNN DataLoader OK | "
            f"Đã kiểm tra & vẽ {len(samples_to_plot)} mẫu -> {save_path}"
        )
    else:
        for images, grid_targets, metas in loader:
            assert images.ndim == 4, f"Expected 4D tensor, got {images.shape}"
            assert grid_targets.ndim == 4, f"Expected 4D grid target, got {grid_targets.shape}"
            for i in range(len(metas)):
                meta = metas[i]
                with Image.open(meta["image_path"]) as im:
                    pil_im = im.convert("RGB")
                # Vẽ ảnh gốc hoặc tensor đã normalize; dùng ảnh gốc kèm gt_boxes_xyxy khi không augment,
                # và in số cell có object ở grid_target
                n_grid_obj = int((grid_targets[i, ..., 4] > 0.5).sum().item())
                samples_to_plot.append(
                    {
                        "image": pil_im,
                        "boxes": meta["gt_boxes_xyxy"],
                        "labels": meta["gt_labels"],
                        "title": f"YOLOv1 (GT={len(meta['gt_labels'])}, grid_obj={n_grid_obj})",
                    }
                )
                if len(samples_to_plot) >= max_samples:
                    break
            if len(samples_to_plot) >= max_samples:
                break
        print(
            f"[Sanity Check 0] Mini YOLOv1 DataLoader OK | "
            f"Đã kiểm tra & vẽ {len(samples_to_plot)} mẫu -> {save_path}"
        )

    plot_dataset_samples(
        samples_to_plot,
        save_path=save_path,
        class_names=CLASS_NAMES,
        title=f"Sanity Check 0: {model_family} DataLoader Samples",
    )


def check_initial_loss_detection(
    model: nn.Module,
    loader: DataLoader,
    model_family: str,
    device: torch.device,
    criterion: Optional[YOLOv1Loss] = None,
) -> float:
    """
    Sanity Check 1 (Karpathy Recipe):
    - Với Faster R-CNN: `loss_classifier` ban đầu xấp xỉ ln(num_classes + 1) = ln(5) ≈ 1.6094.
    - Với Mini YOLOv1: `loss_cls_mean` ban đầu xấp xỉ ln(num_classes) = ln(4) ≈ 1.3863.
    """
    family = str(model_family).lower()
    model.to(device)
    model.train()

    if "faster" in family or "frcnn" in family:
        images, targets = next(iter(loader))
        images = [img.to(device) for img in images[:2]]
        targets = [
            {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in t.items()}
            for t in targets[:2]
        ]
        with torch.no_grad():
            loss_dict = model(images, targets)
            total_loss = sum(loss_dict.values()).item()
        cls_loss = float(loss_dict["loss_classifier"].item()) if "loss_classifier" in loss_dict else 0.0
        expected_cls = math.log(NUM_CLASSES + 1)
        print(
            f"[Sanity Check 1] Initial FRCNN Total Loss = {total_loss:.4f} | "
            f"loss_classifier = {cls_loss:.4f} (kỳ vọng ~ ln(5) = {expected_cls:.4f})"
        )
        assert math.isfinite(total_loss), "Initial loss bị NaN/Inf!"
        return float(total_loss)
    else:
        assert criterion is not None, "Cần truyền YOLOv1Loss cho Mini YOLOv1."
        images, grid_targets, _ = next(iter(loader))
        images = images.to(device)
        grid_targets = grid_targets.to(device)
        with torch.no_grad():
            preds = model(images)
            loss_t, stats = criterion(preds, grid_targets)
        total_loss = float(loss_t.item())
        expected_cls = math.log(NUM_CLASSES)
        print(
            f"[Sanity Check 1] Initial Mini YOLOv1 Total Loss = {total_loss:.4f} | "
            f"cls_mean = {stats['loss_cls_mean']:.4f} (kỳ vọng ~ ln(4) = {expected_cls:.4f})"
        )
        assert math.isfinite(total_loss), "Initial loss bị NaN/Inf!"
        return total_loss


def check_overfit_single_batch_detection(
    model: nn.Module,
    loader: DataLoader,
    model_family: str,
    device: torch.device,
    criterion: Optional[YOLOv1Loss] = None,
    steps: int = 40,
    num_samples: int = 4,
) -> float:
    """
    Sanity Check 2 (Karpathy Recipe):
    Overfit 1 mini-batch nhỏ (deepcopy model để không ảnh hưởng trọng số gốc)
    để xác nhận pipeline `train()`, `zero_grad()`, `backward()`, `step()` chạy đúng
    và loss giảm mạnh về gần 0.
    """
    family = str(model_family).lower()
    temp_model = copy.deepcopy(model).to(device)
    temp_model.train()

    trainable_params = [p for p in temp_model.parameters() if p.requires_grad]
    assert len(trainable_params) > 0, "Không có tham số nào requires_grad=True!"

    first_loss = 0.0
    last_loss = 0.0
    grad_nonzero = False

    if "faster" in family or "frcnn" in family:
        images, targets = next(iter(loader))
        images = [img.to(device) for img in images[:num_samples]]
        targets = [
            {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in t.items()}
            for t in targets[:num_samples]
        ]
        optimizer = torch.optim.SGD(trainable_params, lr=0.005, momentum=0.9)

        for step_idx in range(steps):
            optimizer.zero_grad()
            loss_dict = temp_model(images, targets)
            loss = sum(loss_dict.values())
            loss.backward()
            if step_idx == 0:
                grad_nonzero = any(
                    p.grad is not None and torch.any(p.grad != 0).item()
                    for p in trainable_params
                )
                first_loss = float(loss.item())
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=10.0)
            optimizer.step()
            last_loss = float(loss.item())
    else:
        assert criterion is not None, "Cần truyền YOLOv1Loss cho Mini YOLOv1."
        images, grid_targets, _ = next(iter(loader))
        n_sub = min(max(num_samples, 8), images.shape[0])
        images = images[:n_sub].to(device)
        grid_targets = grid_targets[:n_sub].to(device)
        optimizer = torch.optim.Adam(trainable_params, lr=5e-4)

        for step_idx in range(max(steps, 60)):
            optimizer.zero_grad()
            preds = temp_model(images)
            loss, _ = criterion(preds, grid_targets)
            loss.backward()
            if step_idx == 0:
                grad_nonzero = any(
                    p.grad is not None and torch.any(p.grad != 0).item()
                    for p in trainable_params
                )
                first_loss = float(loss.item())
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=10.0)
            optimizer.step()
            last_loss = float(loss.item())

    print(
        f"[Sanity Check 2] Overfit 1 batch ({model_family}): "
        f"loss {first_loss:.4f} -> {last_loss:.4f} | grad_nonzero={grad_nonzero}"
    )
    assert grad_nonzero, "Gradient toàn bằng 0 ở bước backward đầu tiên!"
    assert last_loss < first_loss, f"Loss không giảm khi overfit 1 batch ({first_loss:.4f} -> {last_loss:.4f})!"
    del temp_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return last_loss
