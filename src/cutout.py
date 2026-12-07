"""
Cài đặt Cutout tự code từ bài báo DeVries & Taylor (2017):
"Improved Regularization of Convolutional Neural Networks with Cutout"
(https://arxiv.org/abs/1708.04552)

Những chi tiết kỹ thuật quan trọng (tổng hợp cả chỗ paper nêu và chỗ phải đối chiếu
với repo chính thức `uoguelph-mlrg/Cutout` mới rõ):
1. Thứ tự áp dụng (sau Normalize):
   Cutout gán giá trị `0.0` lên tensor ảnh SAU khi đã `Normalize(mean, std)`.
   Trong không gian đã chuẩn hóa 0-mean, giá trị `0.0` tương ứng với màu trung bình
   của tập dữ liệu (xám nhẹ), không làm lệch phân phối activation như pixel đen (0,0,0)
   trước Normalize (~ -1.99 sau chuẩn hóa).
2. Cho phép ô vuông tràn biên ảnh:
   Tâm `(cx, cy)` được chọn đều trên toàn bộ lưới pixel `[0, W) x [0, H)`, sau đó tọa độ
   cạnh `[cx - L//2, cx + L//2)` được cắt biên (clip) về `[0, W]` và `[0, H]`.
   Nhờ vậy vùng che không bị thiên vị về trung tâm ảnh và một số ảnh chỉ bị che một phần
   hoặc nửa ô vuông, giúp model vẫn nhìn thấy đủ ngữ cảnh ở rìa ảnh.
3. Xác suất áp dụng p = 1.0:
   Mỗi ảnh trong batch train đều đi qua Cutout (khác với Random Erasing mặc định p = 0.5).
4. Lưu ý độ dài cạnh lẻ:
   Trong repo tác giả, `y1 = clip(y - L//2, 0, H)` và `y2 = clip(y + L//2, 0, H)` khiến
   cạnh lẻ cho kích thước `L - 1`. Với mọi kích thước chẵn trong P9 (`0, 8, 12, 16, 20`),
   `L - L//2 == L//2` nên hai cách viết hoàn toàn trùng khớp từng pixel.
"""

from typing import Optional, Sequence, Tuple

import numpy as np

try:
    import torch
    import torch.nn as nn
except ImportError:  # Cho phép kiểm thử logic hình học bằng NumPy khi máy cục bộ chưa cài torch
    torch = None
    nn = None


def compute_cutout_box(
    height: int,
    width: int,
    cy: int,
    cx: int,
    length: int,
    match_author_odd: bool = False,
) -> Tuple[int, int, int, int]:
    """
    Tính tọa độ hộp che `(y1, y2, x1, x2)` đã clip vào biên ảnh `[0, height] x [0, width]`.

    - Với `length` chẵn (8, 12, 16, 20): `half_low == half_high == length // 2`.
    - Đặt `match_author_odd=True` nếu muốn tái lập chính xác phép chia nguyên `length // 2`
      của repo gốc khi `length` lẻ.
    """
    if length <= 0 or height <= 0 or width <= 0:
        return 0, 0, 0, 0

    half_low = length // 2
    half_high = half_low if match_author_odd else (length - half_low)

    y1 = int(np.clip(cy - half_low, 0, height))
    y2 = int(np.clip(cy + half_high, 0, height))
    x1 = int(np.clip(cx - half_low, 0, width))
    x2 = int(np.clip(cx + half_high, 0, width))
    return y1, y2, x1, x2


def apply_cutout_numpy(
    img: np.ndarray,
    length: int = 16,
    n_holes: int = 1,
    fill_value: float = 0.0,
    centers: Optional[Sequence[Tuple[int, int]]] = None,
    rng: Optional[np.random.Generator] = None,
    match_author_odd: bool = False,
) -> np.ndarray:
    """
    Áp dụng Cutout trên mảng NumPy dạng `(C, H, W)` (chủ yếu dùng kiểm thử đơn vị và đối chiếu).
    """
    if length <= 0 or n_holes <= 0:
        return img.copy()
    if img.ndim != 3:
        raise ValueError(f"Kỳ vọng mảng 3D (C, H, W), nhận được shape={img.shape}")

    _, height, width = img.shape
    out = img.copy()
    gen = rng if rng is not None else np.random.default_rng()

    for hole_idx in range(n_holes):
        if centers is not None and hole_idx < len(centers):
            cy, cx = int(centers[hole_idx][0]), int(centers[hole_idx][1])
        else:
            cy = int(gen.integers(0, height))
            cx = int(gen.integers(0, width))
        y1, y2, x1, x2 = compute_cutout_box(
            height, width, cy, cx, length, match_author_odd=match_author_odd
        )
        out[:, y1:y2, x1:x2] = fill_value

    return out


_BaseModule = nn.Module if nn is not None else object


class PaperCutout(_BaseModule):
    """
    Phiên bản tự cài đặt Cutout cho 1 tensor ảnh `(C, H, W)` đã chuẩn hóa (dùng trong `transforms.Compose`
    hoặc kiểm tra trực quan 16 ảnh đối chiếu với bản repo tác giả).

    Tham số:
        length (int): Độ dài cạnh ô vuông che (pixel). Nếu `<= 0` sẽ trả ảnh gốc.
        n_holes (int): Số lượng ô vuông che trên mỗi ảnh (mặc định paper cho CIFAR-10 là `1`).
        fill_value (float): Giá trị gán vào vùng che (mặc định `0.0` sau Normalize).
        match_author_odd (bool): Tương thích cạnh lẻ theo `length // 2` của repo gốc.
    """

    def __init__(
        self,
        length: int = 16,
        n_holes: int = 1,
        fill_value: float = 0.0,
        match_author_odd: bool = False,
    ) -> None:
        if nn is not None:
            super().__init__()
        self.length = int(length)
        self.n_holes = int(n_holes)
        self.fill_value = float(fill_value)
        self.match_author_odd = bool(match_author_odd)

    def forward(
        self,
        img: "torch.Tensor",
        centers: Optional[Sequence[Tuple[int, int]]] = None,
    ) -> "torch.Tensor":
        if torch is None:
            raise RuntimeError("Cần cài đặt PyTorch để chạy PaperCutout trên torch.Tensor.")
        if self.length <= 0 or self.n_holes <= 0:
            return img
        if img.ndim != 3:
            raise ValueError(f"Kỳ vọng tensor 3D (C, H, W), nhận được shape={tuple(img.shape)}")

        _, height, width = img.shape
        out = img.clone()

        for hole_idx in range(self.n_holes):
            if centers is not None and hole_idx < len(centers):
                cy, cx = int(centers[hole_idx][0]), int(centers[hole_idx][1])
            else:
                cy = int(torch.randint(0, height, (1,)).item())
                cx = int(torch.randint(0, width, (1,)).item())

            y1, y2, x1, x2 = compute_cutout_box(
                height,
                width,
                cy,
                cx,
                self.length,
                match_author_odd=self.match_author_odd,
            )
            out[:, y1:y2, x1:x2] = self.fill_value

        return out

    if nn is None:
        def __call__(self, img, centers=None):
            return self.forward(img, centers=centers)


def cutout_cifar10_batch(
    x: "torch.Tensor",
    length: int = 16,
    n_holes: int = 1,
    fill_value: float = 0.0,
    match_author_odd: bool = False,
) -> "torch.Tensor":
    """
    Áp dụng Cutout dạng vectorized cho cả batch `(B, C, H, W)` trực tiếp trên GPU/CPU:
    - Tương đương toán học 100% với `PaperCutout` từng ảnh: mỗi ảnh trong batch được lấy mẫu
      tâm `(cy, cx)` độc lập trên lưới `[0, H) x [0, W)`, cho phép tràn biên và clip về `[0, H] x [0, W]`.
    - Chạy sau `augment_cifar10_batch()` (tức sau RandomCrop + Flip và sau Normalize),
      gán giá trị `fill_value = 0.0` lên toàn bộ các kênh của ô vuông bị che.
    """
    if torch is None:
        raise RuntimeError("Cần cài đặt PyTorch để chạy cutout_cifar10_batch.")
    if length <= 0 or n_holes <= 0:
        return x
    if x.ndim != 4:
        raise ValueError(f"Kỳ vọng tensor 4D (B, C, H, W), nhận được shape={tuple(x.shape)}")

    batch_size, _, height, width = x.shape
    half_low = int(length) // 2
    half_high = half_low if match_author_odd else (int(length) - half_low)

    erase_mask = torch.zeros((batch_size, 1, height, width), dtype=torch.bool, device=x.device)
    rows = torch.arange(height, device=x.device).view(1, height, 1)
    cols = torch.arange(width, device=x.device).view(1, 1, width)

    for _ in range(int(n_holes)):
        cy = torch.randint(0, height, (batch_size, 1, 1), device=x.device)
        cx = torch.randint(0, width, (batch_size, 1, 1), device=x.device)

        y1 = (cy - half_low).clamp(0, height)
        y2 = (cy + half_high).clamp(0, height)
        x1 = (cx - half_low).clamp(0, width)
        x2 = (cx + half_high).clamp(0, width)

        hole_mask = (rows >= y1) & (rows < y2) & (cols >= x1) & (cols < x2)
        erase_mask[:, 0] |= hole_mask

    out = x.clone()
    out.masked_fill_(erase_mask, float(fill_value))
    return out
