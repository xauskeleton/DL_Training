import os
import random
import shutil
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms.functional as TF
from torchvision.transforms import ColorJitter

from src.utils import save_json

AFRICAN_WILDLIFE_URL = (
    "https://github.com/ultralytics/assets/releases/download/v0.0.0/african-wildlife.zip"
)
CLASS_NAMES: List[str] = ["buffalo", "elephant", "rhino", "zebra"]
NUM_CLASSES: int = len(CLASS_NAMES)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _has_valid_african_wildlife_layout(root: Path) -> bool:
    """Kiểm tra thư mục dữ liệu đã đủ ảnh và nhãn cho cả 3 split train/val/test."""
    for split in ("train", "val", "test"):
        img_dir = root / "images" / split
        lbl_dir = root / "labels" / split
        if not img_dir.is_dir() or not lbl_dir.is_dir():
            return False
        has_img = any(
            p.suffix.lower() in IMAGE_EXTENSIONS for p in img_dir.iterdir() if p.is_file()
        )
        if not has_img:
            return False
    return True


def write_african_wildlife_yaml(dataset_root: Path) -> Path:
    """
    Ghi file cấu hình YAML cho Ultralytics trỏ trực tiếp tới thư mục `dataset_root`
    với đường dẫn tuyệt đối để không bị phụ thuộc `datasets_dir` mặc định của Ultralytics.
    """
    yaml_path = dataset_root / "african-wildlife.yaml"
    abs_root = str(dataset_root.resolve()).replace("\\", "/")
    content = (
        f"path: {abs_root}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"test: images/test\n\n"
        f"names:\n"
        f"  0: buffalo\n"
        f"  1: elephant\n"
        f"  2: rhino\n"
        f"  3: zebra\n"
    )
    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write(content)
    return yaml_path


def download_african_wildlife(data_dir: str = "./data/african-wildlife") -> Path:
    """
    Tải và giải nén bộ dữ liệu African Wildlife của Ultralytics (1.504 ảnh, 4 lớp).
    Tự động xử lý cả cấu trúc zip lồng thư mục `african-wildlife/` lẫn cấu trúc phẳng.
    """
    root = Path(data_dir)
    if _has_valid_african_wildlife_layout(root):
        write_african_wildlife_yaml(root)
        return root

    root.mkdir(parents=True, exist_ok=True)
    zip_path = root.parent / "african-wildlife.zip"
    if not zip_path.exists():
        print(f"[Dataset] Đang tải African Wildlife từ {AFRICAN_WILDLIFE_URL} ...")
        urllib.request.urlretrieve(AFRICAN_WILDLIFE_URL, str(zip_path))

    tmp_extract = root.parent / "_tmp_african_wildlife_extract"
    if tmp_extract.exists():
        shutil.rmtree(tmp_extract)
    tmp_extract.mkdir(parents=True, exist_ok=True)

    print(f"[Dataset] Đang giải nén vào {root} ...")
    with zipfile.ZipFile(str(zip_path), "r") as zf:
        zf.extractall(str(tmp_extract))

    # Xác định thư mục chứa `images/` và `labels/` bên trong gói giải nén
    src_root = tmp_extract
    if not (src_root / "images").is_dir():
        nested = tmp_extract / "african-wildlife"
        if (nested / "images").is_dir():
            src_root = nested
        else:
            candidates = [
                p.parent for p in tmp_extract.rglob("images") if p.is_dir()
            ]
            if not candidates:
                raise RuntimeError(
                    f"Không tìm thấy thư mục 'images' sau khi giải nén {zip_path}"
                )
            src_root = candidates[0]

    for sub in ("images", "labels"):
        src_sub = src_root / sub
        dst_sub = root / sub
        if dst_sub.exists():
            shutil.rmtree(dst_sub)
        shutil.move(str(src_sub), str(dst_sub))

    shutil.rmtree(tmp_extract, ignore_errors=True)
    if not _has_valid_african_wildlife_layout(root):
        raise RuntimeError(f"Cấu trúc dữ liệu tại {root} không hợp lệ sau khi giải nén.")

    write_african_wildlife_yaml(root)
    print(f"[Dataset] Sẵn sàng tại: {root.resolve()}")
    return root


def yolo_to_xyxy(
    yolo_boxes: np.ndarray,
    img_width: int,
    img_height: int,
    min_size: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Đổi bounding box định dạng YOLO chuẩn hóa (cx, cy, w, h) trong [0, 1]
    sang tọa độ pixel (x1, y1, x2, y2) cho torchvision Faster R-CNN.

    Trả về:
        - boxes_xyxy: np.ndarray [K, 4] float32 đã cắt vào biên ảnh [0, W] x [0, H]
        - keep_mask : np.ndarray [N] bool đánh dấu các box hợp lệ (w > min_size, h > min_size)
    """
    arr = np.asarray(yolo_boxes, dtype=np.float32)
    if arr.size == 0:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=bool)
    if arr.ndim == 1:
        arr = arr[None, :]

    cx = arr[:, 0] * float(img_width)
    cy = arr[:, 1] * float(img_height)
    bw = arr[:, 2] * float(img_width)
    bh = arr[:, 3] * float(img_height)

    x1 = np.clip(cx - 0.5 * bw, 0.0, float(img_width))
    y1 = np.clip(cy - 0.5 * bh, 0.0, float(img_height))
    x2 = np.clip(cx + 0.5 * bw, 0.0, float(img_width))
    y2 = np.clip(cy + 0.5 * bh, 0.0, float(img_height))

    boxes = np.stack([x1, y1, x2, y2], axis=1).astype(np.float32)
    keep = ((boxes[:, 2] - boxes[:, 0]) > min_size) & (
        (boxes[:, 3] - boxes[:, 1]) > min_size
    )
    return boxes[keep], keep


def xyxy_to_yolo(
    xyxy_boxes: np.ndarray,
    img_width: int,
    img_height: int,
) -> np.ndarray:
    """Đổi ngược pixel (x1, y1, x2, y2) sang YOLO chuẩn hóa (cx, cy, w, h) trong [0, 1]."""
    arr = np.asarray(xyxy_boxes, dtype=np.float32)
    if arr.size == 0:
        return np.zeros((0, 4), dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]

    w = np.clip(arr[:, 2] - arr[:, 0], 0.0, float(img_width))
    h = np.clip(arr[:, 3] - arr[:, 1], 0.0, float(img_height))
    cx = (arr[:, 0] + arr[:, 2]) * 0.5 / max(float(img_width), 1.0)
    cy = (arr[:, 1] + arr[:, 3]) * 0.5 / max(float(img_height), 1.0)
    wn = w / max(float(img_width), 1.0)
    hn = h / max(float(img_height), 1.0)
    return np.stack([cx, cy, wn, hn], axis=1).astype(np.float32)


def parse_yolo_label_file(
    label_path: Path,
    img_width: int,
    img_height: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Đọc file nhãn YOLO `.txt`.
    Trả về:
        - boxes_xyxy : [K, 4] float32 (pixel)
        - boxes_yolo : [K, 4] float32 (chuẩn hóa cx, cy, w, h)
        - labels     : [K] int64 (0-indexed: 0..3)
    """
    if not label_path.exists():
        return (
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
        )

    raw_labels: List[int] = []
    raw_boxes: List[List[float]] = []
    with open(label_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            cls_id = int(float(parts[0]))
            cx, cy, bw, bh = [float(v) for v in parts[1:5]]
            raw_labels.append(cls_id)
            raw_boxes.append([cx, cy, bw, bh])

    if not raw_boxes:
        return (
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
        )

    yolo_arr = np.asarray(raw_boxes, dtype=np.float32)
    lbl_arr = np.asarray(raw_labels, dtype=np.int64)
    boxes_xyxy, keep = yolo_to_xyxy(yolo_arr, img_width, img_height)
    return boxes_xyxy, yolo_arr[keep], lbl_arr[keep]


def collect_split_items(dataset_root: Path, split: str) -> List[Tuple[Path, Path]]:
    """Thu thập danh sách cặp (image_path, label_path) được sắp xếp cố định theo tên file."""
    img_dir = dataset_root / "images" / split
    lbl_dir = dataset_root / "labels" / split
    img_paths = sorted(
        [
            p
            for p in img_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        ],
        key=lambda p: p.name,
    )
    return [(p, lbl_dir / f"{p.stem}.txt") for p in img_paths]


def analyze_dataset_eda(
    data_dir: str = "./data/african-wildlife",
    output_json_path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Thống kê dữ liệu African Wildlife phục vụ mục Dữ liệu của báo cáo P3/P4:
    - Số ảnh mỗi split (train/val/test)
    - Số object mỗi lớp theo split & tổng
    - Phân bố số object trên mỗi ảnh
    - Phân bố kích thước box (diện tích tương đối, diện tích pixel, tỷ lệ small/medium/large)
    """
    root = download_african_wildlife(data_dir)
    eda: Dict[str, Any] = {
        "dataset": "Ultralytics African Wildlife",
        "num_classes": NUM_CLASSES,
        "class_names": CLASS_NAMES,
        "splits": {},
        "total_images": 0,
        "total_objects": 0,
        "total_class_counts": {name: 0 for name in CLASS_NAMES},
        "all_objects_per_image": [],
        "all_rel_areas": [],
        "all_pixel_areas": [],
        "all_aspect_ratios": [],
    }

    for split in ("train", "val", "test"):
        items = collect_split_items(root, split)
        cls_counts = {name: 0 for name in CLASS_NAMES}
        objs_per_img: List[int] = []
        rel_areas: List[float] = []
        pixel_areas: List[float] = []
        widths: List[int] = []
        heights: List[int] = []

        for img_path, lbl_path in items:
            with Image.open(img_path) as im:
                w, h = im.size
            widths.append(w)
            heights.append(h)

            boxes_xyxy, boxes_yolo, labels = parse_yolo_label_file(lbl_path, w, h)
            objs_per_img.append(int(len(labels)))
            for lbl in labels.tolist():
                cls_counts[CLASS_NAMES[lbl]] += 1

            for b_xyxy, b_yolo in zip(boxes_xyxy, boxes_yolo):
                pw = float(b_xyxy[2] - b_xyxy[0])
                ph = float(b_xyxy[3] - b_xyxy[1])
                p_area = pw * ph
                r_area = float(b_yolo[2] * b_yolo[3])
                pixel_areas.append(p_area)
                rel_areas.append(r_area)
                if ph > 0:
                    eda["all_aspect_ratios"].append(pw / ph)

        n_objs = int(sum(cls_counts.values()))
        eda["total_images"] += len(items)
        eda["total_objects"] += n_objs
        for k, v in cls_counts.items():
            eda["total_class_counts"][k] += v

        eda["all_objects_per_image"].extend(objs_per_img)
        eda["all_rel_areas"].extend(rel_areas)
        eda["all_pixel_areas"].extend(pixel_areas)

        rel_arr = np.asarray(rel_areas, dtype=np.float64)
        px_arr = np.asarray(pixel_areas, dtype=np.float64)
        obj_arr = np.asarray(objs_per_img, dtype=np.float64)

        eda["splits"][split] = {
            "num_images": len(items),
            "num_objects": n_objs,
            "empty_label_images": int(np.sum(obj_arr == 0)) if obj_arr.size else 0,
            "class_counts": cls_counts,
            "objects_per_image_mean": float(obj_arr.mean()) if obj_arr.size else 0.0,
            "objects_per_image_max": int(obj_arr.max()) if obj_arr.size else 0,
            "img_width_range": [int(min(widths)), int(max(widths))] if widths else [0, 0],
            "img_height_range": [int(min(heights)), int(max(heights))] if heights else [0, 0],
            "rel_area_mean": float(rel_arr.mean()) if rel_arr.size else 0.0,
            "rel_area_median": float(np.median(rel_arr)) if rel_arr.size else 0.0,
            "small_rel_lt_0.04": int(np.sum(rel_arr < 0.04)) if rel_arr.size else 0,
            "medium_rel_0.04_0.20": int(
                np.sum((rel_arr >= 0.04) & (rel_arr < 0.20))
            ) if rel_arr.size else 0,
            "large_rel_ge_0.20": int(np.sum(rel_arr >= 0.20)) if rel_arr.size else 0,
            "coco_small_lt_32sq": int(np.sum(px_arr < 32 * 32)) if px_arr.size else 0,
            "coco_medium": int(
                np.sum((px_arr >= 32 * 32) & (px_arr < 96 * 96))
            ) if px_arr.size else 0,
            "coco_large_ge_96sq": int(np.sum(px_arr >= 96 * 96)) if px_arr.size else 0,
        }

    if output_json_path:
        # Bản tóm tắt gọn (không dump mảng quá dài nếu cần, hoặc giữ để visualize dùng trực tiếp)
        save_json(eda, output_json_path)

    return eda


class AfricanWildlifeFasterRCNNDataset(Dataset):
    """
    Dataset African Wildlife cho torchvision Faster R-CNN:
    - Trả về (img_tensor [3, H, W] float32 trong [0, 1], target_dict)
    - Lưu ý: nhãn của torchvision Faster R-CNN là 1-indexed (`1..4`, vì `0` là background).
    """

    def __init__(
        self,
        data_dir: str,
        split: str = "train",
        augment: bool = False,
    ):
        self.root = download_african_wildlife(data_dir)
        self.split = split
        self.augment = augment
        self.items = collect_split_items(self.root, split)
        self.color_jitter = (
            ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.03)
            if augment
            else None
        )

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Dict[str, Any]]:
        img_path, lbl_path = self.items[idx]
        with Image.open(img_path) as im:
            img = im.convert("RGB")
        w, h = img.size

        boxes_xyxy, _, labels_0based = parse_yolo_label_file(lbl_path, w, h)

        if self.augment:
            if self.color_jitter is not None:
                img = self.color_jitter(img)
            if random.random() < 0.5:
                img = TF.hflip(img)
                if len(boxes_xyxy) > 0:
                    x1 = boxes_xyxy[:, 0].copy()
                    x2 = boxes_xyxy[:, 2].copy()
                    boxes_xyxy[:, 0] = float(w) - x2
                    boxes_xyxy[:, 2] = float(w) - x1

        img_tensor = TF.to_tensor(img)  # [3, H, W] float32 in [0, 1]

        if len(boxes_xyxy) > 0:
            boxes_t = torch.as_tensor(boxes_xyxy, dtype=torch.float32)
            # Faster R-CNN dùng 1..4 (0 dành cho background)
            labels_t = torch.as_tensor(labels_0based + 1, dtype=torch.int64)
            area_t = (boxes_t[:, 2] - boxes_t[:, 0]) * (boxes_t[:, 3] - boxes_t[:, 1])
            iscrowd_t = torch.zeros((len(boxes_t),), dtype=torch.int64)
        else:
            boxes_t = torch.zeros((0, 4), dtype=torch.float32)
            labels_t = torch.zeros((0,), dtype=torch.int64)
            area_t = torch.zeros((0,), dtype=torch.float32)
            iscrowd_t = torch.zeros((0,), dtype=torch.int64)

        target: Dict[str, Any] = {
            "boxes": boxes_t,
            "labels": labels_t,
            "image_id": torch.tensor([idx], dtype=torch.int64),
            "area": area_t,
            "iscrowd": iscrowd_t,
            "orig_size": torch.tensor([h, w], dtype=torch.int64),
            "image_path": str(img_path),
        }
        return img_tensor, target


def faster_rcnn_collate_fn(
    batch: List[Tuple[torch.Tensor, Dict[str, Any]]]
) -> Tuple[List[torch.Tensor], List[Dict[str, Any]]]:
    """Collate function chuẩn cho torchvision Faster R-CNN (ảnh kích thước khác nhau)."""
    images = [item[0] for item in batch]
    targets = [item[1] for item in batch]
    return images, targets


class AfricanWildlifeYOLOv1Dataset(Dataset):
    """
    Dataset African Wildlife cho Mini YOLOv1 (tự build):
    - Resize ảnh về `img_size x img_size` (mặc định 448x448), chuẩn hóa ImageNet.
    - Trả về `(img_tensor, grid_target [S, S, 5 + C], meta_dict)`.
    - `grid_target[row, col]` = `[x_cell, y_cell, w_norm, h_norm, obj_flag, one_hot(C)]`.
    - Khi đánh giá (`augment=False`), `meta_dict` giữ `gt_boxes_xyxy` ở tọa độ pixel gốc
      để so sánh công bằng trực tiếp với Faster R-CNN & Ultralytics bằng cùng bộ evaluator P3.
    """

    def __init__(
        self,
        data_dir: str,
        split: str = "train",
        img_size: int = 448,
        grid_size: int = 7,
        num_classes: int = NUM_CLASSES,
        augment: bool = False,
    ):
        self.root = download_african_wildlife(data_dir)
        self.split = split
        self.img_size = int(img_size)
        self.grid_size = int(grid_size)
        self.num_classes = int(num_classes)
        self.augment = augment
        self.items = collect_split_items(self.root, split)
        self.color_jitter = (
            ColorJitter(brightness=0.25, contrast=0.25, saturation=0.25, hue=0.03)
            if augment
            else None
        )

    def __len__(self) -> int:
        return len(self.items)

    def _augment_yolo_boxes(
        self,
        img: Image.Image,
        boxes_yolo: np.ndarray,
        labels: np.ndarray,
    ) -> Tuple[Image.Image, np.ndarray, np.ndarray]:
        """Augmentation giữ nguyên tính nhất quán hình học cho YOLO boxes."""
        w, h = img.size
        if self.color_jitter is not None:
            img = self.color_jitter(img)

        # 1. Random horizontal flip
        if random.random() < 0.5:
            img = TF.hflip(img)
            if len(boxes_yolo) > 0:
                boxes_yolo = boxes_yolo.copy()
                boxes_yolo[:, 0] = 1.0 - boxes_yolo[:, 0]

        # 2. Mild random scale & translation (50% xác suất)
        if random.random() < 0.5 and len(boxes_yolo) > 0:
            scale = random.uniform(0.85, 1.15)
            dx = random.uniform(-0.08, 0.08)
            dy = random.uniform(-0.08, 0.08)

            new_w = max(int(round(w * scale)), 16)
            new_h = max(int(round(h * scale)), 16)
            resized = img.resize((new_w, new_h), Image.BILINEAR)

            canvas = Image.new("RGB", (w, h), (114, 114, 114))
            paste_x = int(round((w - new_w) * 0.5 + dx * w))
            paste_y = int(round((h - new_h) * 0.5 + dy * h))
            canvas.paste(resized, (paste_x, paste_y))
            img = canvas

            # Chuyển tâm & kích thước sang hệ tọa độ mới của canvas
            cx = (boxes_yolo[:, 0] * new_w + paste_x) / float(w)
            cy = (boxes_yolo[:, 1] * new_h + paste_y) / float(h)
            bw = (boxes_yolo[:, 2] * new_w) / float(w)
            bh = (boxes_yolo[:, 3] * new_h) / float(h)

            x1 = np.clip(cx - 0.5 * bw, 0.0, 1.0)
            y1 = np.clip(cy - 0.5 * bh, 0.0, 1.0)
            x2 = np.clip(cx + 0.5 * bw, 0.0, 1.0)
            y2 = np.clip(cy + 0.5 * bh, 0.0, 1.0)

            nw = x2 - x1
            nh = y2 - y1
            ncx = (x1 + x2) * 0.5
            ncy = (y1 + y2) * 0.5
            keep = (nw > 0.015) & (nh > 0.015) & (ncx > 0.0) & (ncx < 1.0) & (ncy > 0.0) & (ncy < 1.0)
            if np.any(keep):
                boxes_yolo = np.stack([ncx[keep], ncy[keep], nw[keep], nh[keep]], axis=1).astype(np.float32)
                labels = labels[keep]
            else:
                # Nếu toàn bộ box bị đẩy ra ngoài, giữ lại mẫu cũ trước affine (an toàn)
                pass

        return img, boxes_yolo, labels

    def _encode_grid_target(
        self, boxes_yolo: np.ndarray, labels: np.ndarray
    ) -> torch.Tensor:
        """
        Gán mỗi object vào đúng 1 ô lưới `(row, col)` chứa tâm `(cx, cy)`.
        Nếu nhiều object rơi vào cùng một ô, giữ object có diện tích lớn hơn
        (hạn chế cố hữu của YOLOv1, dùng để phân tích trong báo cáo).
        """
        S = self.grid_size
        C = self.num_classes
        target = torch.zeros((S, S, 5 + C), dtype=torch.float32)
        cell_area = np.zeros((S, S), dtype=np.float32)

        for box, cls_id in zip(boxes_yolo, labels):
            cx, cy, bw, bh = [float(v) for v in box]
            cx = float(np.clip(cx, 0.0, 0.999999))
            cy = float(np.clip(cy, 0.0, 0.999999))
            bw = float(np.clip(bw, 1e-4, 1.0))
            bh = float(np.clip(bh, 1e-4, 1.0))

            col = min(int(cx * S), S - 1)
            row = min(int(cy * S), S - 1)
            area = bw * bh

            # Nếu ô đã có object, chỉ ghi đè khi object mới lớn hơn
            if target[row, col, 4] > 0.5 and area <= cell_area[row, col]:
                continue

            cell_area[row, col] = area
            x_cell = cx * S - col
            y_cell = cy * S - row

            target[row, col, 0] = x_cell
            target[row, col, 1] = y_cell
            target[row, col, 2] = bw
            target[row, col, 3] = bh
            target[row, col, 4] = 1.0
            target[row, col, 5:] = 0.0
            target[row, col, 5 + int(cls_id)] = 1.0

        return target

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
        img_path, lbl_path = self.items[idx]
        with Image.open(img_path) as im:
            img = im.convert("RGB")
        orig_w, orig_h = img.size

        boxes_xyxy, boxes_yolo, labels = parse_yolo_label_file(lbl_path, orig_w, orig_h)

        if self.augment:
            img, boxes_yolo, labels = self._augment_yolo_boxes(img, boxes_yolo, labels)

        grid_target = self._encode_grid_target(boxes_yolo, labels)

        img_resized = img.resize((self.img_size, self.img_size), Image.BILINEAR)
        img_tensor = TF.to_tensor(img_resized)
        img_tensor = TF.normalize(img_tensor, mean=IMAGENET_MEAN, std=IMAGENET_STD)

        meta: Dict[str, Any] = {
            "image_id": idx,
            "orig_size": (orig_h, orig_w),
            "gt_boxes_xyxy": torch.as_tensor(boxes_xyxy, dtype=torch.float32),
            "gt_labels": torch.as_tensor(labels, dtype=torch.int64),
            "image_path": str(img_path),
        }
        return img_tensor, grid_target, meta


def yolov1_collate_fn(
    batch: List[Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]]
) -> Tuple[torch.Tensor, torch.Tensor, List[Dict[str, Any]]]:
    """Collate function cho Mini YOLOv1."""
    images = torch.stack([item[0] for item in batch], dim=0)
    targets = torch.stack([item[1] for item in batch], dim=0)
    metas = [item[2] for item in batch]
    return images, targets, metas


def get_detection_dataloaders(
    model_family: str,
    data_dir: str = "./data/african-wildlife",
    batch_size: int = 4,
    num_workers: int = 2,
    img_size: int = 448,
    grid_size: int = 7,
) -> Tuple[DataLoader, DataLoader, DataLoader, Path]:
    """
    Factory tạo `(train_loader, val_loader, test_loader, dataset_root)` dùng chung cho:
    - `model_family == "faster_rcnn"`
    - `model_family == "mini_yolov1"`
    """
    root = download_african_wildlife(data_dir)
    family = str(model_family).lower()
    pin_mem = torch.cuda.is_available()

    if family in ("faster_rcnn", "faster_rcnn_mobilenet_v3", "frcnn"):
        train_ds = AfricanWildlifeFasterRCNNDataset(str(root), split="train", augment=True)
        val_ds = AfricanWildlifeFasterRCNNDataset(str(root), split="val", augment=False)
        test_ds = AfricanWildlifeFasterRCNNDataset(str(root), split="test", augment=False)
        collate_fn = faster_rcnn_collate_fn
    elif family in ("mini_yolov1", "yolov1", "yolo"):
        train_ds = AfricanWildlifeYOLOv1Dataset(
            str(root), split="train", img_size=img_size, grid_size=grid_size, augment=True
        )
        val_ds = AfricanWildlifeYOLOv1Dataset(
            str(root), split="val", img_size=img_size, grid_size=grid_size, augment=False
        )
        test_ds = AfricanWildlifeYOLOv1Dataset(
            str(root), split="test", img_size=img_size, grid_size=grid_size, augment=False
        )
        collate_fn = yolov1_collate_fn
    else:
        raise ValueError(f"model_family '{model_family}' không được hỗ trợ.")

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_mem,
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_mem,
        collate_fn=collate_fn,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_mem,
        collate_fn=collate_fn,
    )
    return train_loader, val_loader, test_loader, root
