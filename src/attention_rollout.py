import math
from typing import List, Tuple

import matplotlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models import MiniViT


class ViTAttentionRollout:
    """
    Tính bản đồ chú ý theo thuật toán Attention Rollout (Abnar & Zuidema, 2020):
        Ã^(l) = 0.5 * FuseHeads(A^(l)) + 0.5 * I    (chuẩn hóa từng hàng về tổng = 1)
        R     = Ã^(L) @ Ã^(L-1) @ ... @ Ã^(1)
    - Hỗ trợ đầy đủ cả:
      1. ViT-B/16 pretrained từ `timm` (tự động tắt tạm `fused_attn` của PyTorch SDPA trong lúc
         suy luận để hook bắt chính xác ma trận attention sau softmax, rồi khôi phục lại trạng thái cũ).
      2. `MiniViT` tự cài đặt từ đầu (kể cả bản dùng CLS token lẫn bản dùng Average Pooling).
    """

    def __init__(
        self,
        model: nn.Module,
        head_fusion: str = "mean",
        discard_ratio: float = 0.5,
    ):
        head_fusion = head_fusion.lower()
        if head_fusion not in ("mean", "max", "min"):
            raise ValueError("head_fusion phải thuộc {'mean', 'max', 'min'}.")
        if not (0.0 <= discard_ratio < 1.0):
            raise ValueError("discard_ratio phải nằm trong [0.0, 1.0).")

        self.model = model
        self.head_fusion = head_fusion
        self.discard_ratio = float(discard_ratio)

    def _collect_attentions(
        self,
        x: torch.Tensor,
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """Chạy forward (eval + no_grad) và thu toàn bộ ma trận attention (B, H, N, N) của mọi layer."""
        was_training = self.model.training
        self.model.eval()

        # Nhánh 1: MiniViT tự cài đặt hỗ trợ trả về trực tiếp danh sách attention
        if isinstance(self.model, MiniViT):
            try:
                with torch.no_grad():
                    logits, attentions = self.model(x, return_attention=True)
                return logits, [a.detach() for a in attentions]
            finally:
                self.model.train(was_training)

        # Nhánh 2: ViT của timm (tạm tắt fused_attn để hook vào attn_drop thu ma trận sau softmax)
        attentions: List[torch.Tensor] = []
        hooks = []
        saved_fused_flags: List[Tuple[nn.Module, bool]] = []

        def _hook_fn(_module, _inputs, output):
            if isinstance(output, torch.Tensor) and output.ndim == 4:
                attentions.append(output.detach())

        blocks = getattr(self.model, "blocks", None)
        if blocks is None:
            self.model.train(was_training)
            raise ValueError(
                f"Mô hình {self.model.__class__.__name__} không có thuộc tính `blocks` để tính Attention Rollout."
            )

        try:
            for blk in blocks:
                attn_mod = getattr(blk, "attn", None)
                if attn_mod is None:
                    continue
                if hasattr(attn_mod, "fused_attn"):
                    saved_fused_flags.append((attn_mod, bool(attn_mod.fused_attn)))
                    attn_mod.fused_attn = False
                attn_drop = getattr(attn_mod, "attn_drop", None)
                if attn_drop is not None:
                    hooks.append(attn_drop.register_forward_hook(_hook_fn))

            with torch.no_grad():
                logits = self.model(x)
        finally:
            for h in hooks:
                h.remove()
            for attn_mod, orig_flag in saved_fused_flags:
                attn_mod.fused_attn = orig_flag
            self.model.train(was_training)

        if not attentions:
            raise RuntimeError(
                "Không thu được ma trận attention nào từ mô hình ViT. "
                "Kiểm tra lại phiên bản timm hoặc kiến trúc block.attn."
            )

        return logits, attentions

    def _rollout_from_attentions(
        self,
        attentions: List[torch.Tensor],
        target_size: Tuple[int, int],
    ) -> np.ndarray:
        """Tính bản đồ Attention Rollout kích thước (B, H_img, W_img) chuẩn hóa về [0, 1]."""
        first = attentions[0]
        batch_size, _, num_tokens, _ = first.shape
        device = first.device
        dtype = torch.float32

        result = (
            torch.eye(num_tokens, device=device, dtype=dtype)
            .unsqueeze(0)
            .expand(batch_size, -1, -1)
            .clone()
        )
        eye = torch.eye(num_tokens, device=device, dtype=dtype).unsqueeze(0)

        for attn in attentions:
            attn_fp32 = attn.to(dtype=dtype)
            if self.head_fusion == "mean":
                fused = attn_fp32.mean(dim=1)
            elif self.head_fusion == "max":
                fused = attn_fp32.max(dim=1).values
            else:
                fused = attn_fp32.min(dim=1).values

            # Tùy chọn lọc bỏ tỷ lệ trọng số chú ý nhỏ nhất ở mỗi lớp để giảm nhiễu nền
            if self.discard_ratio > 0.0:
                flat = fused.view(batch_size, -1).clone()
                num_discard = int(flat.size(1) * self.discard_ratio)
                if num_discard > 0:
                    _, lowest_idx = flat.topk(num_discard, dim=-1, largest=False)
                    for b in range(batch_size):
                        idx_b = lowest_idx[b]
                        # Không bao giờ xóa vị trí 0 (CLS -> CLS)
                        idx_b = idx_b[idx_b != 0]
                        flat[b, idx_b] = 0.0
                fused = flat.view(batch_size, num_tokens, num_tokens)

            # Cộng kết nối residual (I) và chuẩn hóa hàng về tổng = 1
            a = 0.5 * fused + 0.5 * eye
            a = a / a.sum(dim=-1, keepdim=True).clamp(min=1e-8)

            # Nhân dồn từ lớp thấp đến lớp cao: R = Ã^(L) @ ... @ Ã^(1)
            result = torch.bmm(a, result)

        # Trích dòng attention của CLS token lên các patch ảnh (hoặc trung bình khi dùng GAP)
        num_prefix = int(getattr(self.model, "num_prefix_tokens", 1))
        if num_prefix >= 1:
            patch_attn = result[:, 0, num_prefix:]  # (B, N_patches)
        else:
            patch_attn = result.mean(dim=1)  # (B, N_patches)

        num_patches = patch_attn.size(1)
        grid_side = int(round(math.sqrt(num_patches)))
        if grid_side * grid_side != num_patches:
            raise ValueError(
                f"Số patch tokens ({num_patches}) không phải số chính phương để reshape thành lưới 2D."
            )

        masks = patch_attn.reshape(batch_size, grid_side, grid_side)
        # Chuẩn hóa từng ảnh về [0, 1]
        m_min = masks.amin(dim=(1, 2), keepdim=True)
        m_max = masks.amax(dim=(1, 2), keepdim=True)
        masks = (masks - m_min) / (m_max - m_min).clamp(min=1e-8)

        # Nội suy mượt lên kích thước ảnh gốc (H, W)
        masks_up = F.interpolate(
            masks.unsqueeze(1),
            size=target_size,
            mode="bilinear",
            align_corners=False,
        ).squeeze(1)

        return masks_up.clamp(0.0, 1.0).cpu().numpy()

    def __call__(self, x: torch.Tensor) -> Tuple[torch.Tensor, np.ndarray]:
        """
        Trả về `(logits, masks)`:
        - `logits`: Tensor (B, num_classes)
        - `masks` : Mảng NumPy (B, H, W) trong khoảng [0, 1]
        """
        target_size = (int(x.size(-2)), int(x.size(-1)))
        logits, attentions = self._collect_attentions(x)
        masks = self._rollout_from_attentions(attentions, target_size=target_size)
        return logits, masks


def overlay_attention_map(
    image_rgb: np.ndarray,
    attention_mask: np.ndarray,
    alpha: float = 0.5,
    cmap_name: str = "jet",
) -> np.ndarray:
    """
    Chồng heatmap Attention Rollout (H, W) trong [0, 1] lên ảnh RGB (H, W, 3) trong [0, 1].
    Trả về ảnh RGB hòa trộn dạng float32 trong [0, 1].
    """
    img = np.asarray(image_rgb, dtype=np.float32)
    if img.max() > 1.0:
        img = img / 255.0
    img = np.clip(img, 0.0, 1.0)

    mask = np.asarray(attention_mask, dtype=np.float32)
    mask = np.clip(mask, 0.0, 1.0)

    cmap = matplotlib.colormaps[cmap_name]
    heatmap = cmap(mask)[..., :3].astype(np.float32)

    blended = (1.0 - alpha) * img + alpha * heatmap
    return np.clip(blended, 0.0, 1.0)
