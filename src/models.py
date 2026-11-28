from typing import Any, Dict, List, Optional, Tuple, Type, Union

import torch
import torch.nn as nn

from src.dataset import (
    CIFAR10_MEAN,
    CIFAR10_STD,
    CIFAR100_MEAN,
    CIFAR100_STD,
    IMAGENET_MEAN,
    IMAGENET_STD,
    VIT_IMAGENET_MEAN,
    VIT_IMAGENET_STD,
)


# ==============================================================================
# 1. MINI VISION TRANSFORMER (TỰ BUILD TỪ ĐẦU CHO CIFAR-10 32x32)
# ==============================================================================


class PatchEmbedding(nn.Module):
    """
    Biến đổi ảnh 2D (B, C, H, W) thành chuỗi token 1D (B, N, D):
    - Cắt ảnh thành các ô vuông không chồng lấp kích thước `patch_size x patch_size`,
      số patch N = (H / P) * (W / P).
      (Ví dụ ảnh 32x32: patch_size=4 -> 8x8 = 64 patches; patch_size=8 -> 4x4 = 16 patches).
    - Dùng `Conv2d(in_chans, embed_dim, kernel_size=P, stride=P)` tương đương toán học 100%
      với thao tác cắt từng patch phẳng thành vector (C * P * P) rồi nhân ma trận Linear -> D,
      nhưng tối ưu bộ nhớ và tốc độ hơn hẳn trên GPU.
    """

    def __init__(
        self,
        img_size: int = 32,
        patch_size: int = 4,
        in_chans: int = 3,
        embed_dim: int = 192,
    ):
        super().__init__()
        if img_size % patch_size != 0:
            raise ValueError(
                f"img_size ({img_size}) phải chia hết cho patch_size ({patch_size})."
            )
        self.img_size = img_size
        self.patch_size = patch_size
        self.grid_size = (img_size // patch_size, img_size // patch_size)
        self.num_patches = self.grid_size[0] * self.grid_size[1]

        self.proj = nn.Conv2d(
            in_chans,
            embed_dim,
            kernel_size=patch_size,
            stride=patch_size,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # (B, C, H, W) -> (B, D, H/P, W/P) -> (B, D, N) -> (B, N, D)
        x = self.proj(x)
        x = x.flatten(2).transpose(1, 2)
        return x


class MultiHeadSelfAttention(nn.Module):
    """
    Multi-Head Self-Attention (MHSA) tự cài đặt tường minh từ đầu:
    - Một phép chiếu `qkv` sinh đồng thời Query, Key, Value cho toàn bộ `num_heads`.
    - Attention(Q, K, V) = softmax((Q @ K^T) / sqrt(d_h)) @ V.
    - Độ phức tạp thời gian & bộ nhớ theo số token N là O(N^2 * d_h) + O(H * N^2):
      khi giảm patch_size một nửa (8 -> 4), N tăng 4 lần (16 -> 64) và chi phí
      ma trận attention tăng 16 lần!
    - Hỗ trợ `return_attention=True` để trích xuất ma trận chú ý cho Attention Rollout.
    """

    def __init__(
        self,
        embed_dim: int = 192,
        num_heads: int = 3,
        qkv_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ):
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError(
                f"embed_dim ({embed_dim}) phải chia hết cho num_heads ({num_heads})."
            )
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim**-0.5

        self.qkv = nn.Linear(embed_dim, embed_dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(
        self,
        x: torch.Tensor,
        return_attention: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        batch_size, num_tokens, dim = x.shape

        # (B, N, 3*D) -> (B, N, 3, H, d_h) -> (3, B, H, N, d_h)
        qkv = (
            self.qkv(x)
            .reshape(batch_size, num_tokens, 3, self.num_heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
        )
        q, k, v = qkv.unbind(0)

        # (B, H, N, d_h) @ (B, H, d_h, N) -> (B, H, N, N)
        attn_logits = (q @ k.transpose(-2, -1)) * self.scale
        attn_weights = attn_logits.softmax(dim=-1)
        attn_dropped = self.attn_drop(attn_weights)

        # (B, H, N, N) @ (B, H, N, d_h) -> (B, H, N, d_h) -> (B, N, D)
        out = (attn_dropped @ v).transpose(1, 2).reshape(batch_size, num_tokens, dim)
        out = self.proj_drop(self.proj(out))

        if return_attention:
            return out, attn_weights
        return out


class MLPBlock(nn.Module):
    """Khối Feed-Forward Network (FFN) trong Transformer Encoder: Linear -> GELU -> Drop -> Linear -> Drop."""

    def __init__(
        self,
        embed_dim: int = 192,
        mlp_ratio: float = 4.0,
        drop: float = 0.1,
    ):
        super().__init__()
        hidden_dim = int(embed_dim * mlp_ratio)
        self.fc1 = nn.Linear(embed_dim, hidden_dim)
        self.act = nn.GELU()
        self.drop1 = nn.Dropout(drop)
        self.fc2 = nn.Linear(hidden_dim, embed_dim)
        self.drop2 = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.drop1(self.act(self.fc1(x)))
        x = self.drop2(self.fc2(x))
        return x


class TransformerEncoderBlock(nn.Module):
    """
    Khối Transformer Encoder chuẩn Pre-Norm (Dosovitskiy et al., 2020):
        x = x + MHSA(LayerNorm(x))
        x = x + MLP(LayerNorm(x))
    """

    def __init__(
        self,
        embed_dim: int = 192,
        num_heads: int = 3,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
        attn_dropout: float = 0.0,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = MultiHeadSelfAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            qkv_bias=True,
            attn_drop=attn_dropout,
            proj_drop=dropout,
        )
        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = MLPBlock(
            embed_dim=embed_dim,
            mlp_ratio=mlp_ratio,
            drop=dropout,
        )

    def forward(
        self,
        x: torch.Tensor,
        return_attention: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        if return_attention:
            attn_out, attn_weights = self.attn(self.norm1(x), return_attention=True)
            x = x + attn_out
            x = x + self.mlp(self.norm2(x))
            return x, attn_weights

        x = x + self.attn(self.norm1(x), return_attention=False)
        x = x + self.mlp(self.norm2(x))
        return x


class MiniViT(nn.Module):
    """
    Mini Vision Transformer (ViT) tự cài đặt hoàn toàn từ đầu cho ảnh 32x32 (CIFAR-10).
    Cấu hình mặc định theo gợi ý lộ trình:
    - img_size=32, patch_size=4 (64 patches), embed_dim=192, depth=6, num_heads=3, mlp_ratio=4.
    - Tổng số tham số mặc định: ~2,693,578 (~2.69M).

    Hỗ trợ trực tiếp 3 thí nghiệm phá & đổi (Ablation) của lộ trình:
    1. `patch_size`: 4 so với 8.
    2. `use_pos_embed`: True (có position embedding học được) so với False (bỏ position embedding).
    3. `pool`: 'cls' (dùng CLS token) so với 'mean' (Global Average Pooling trên toàn bộ patch tokens).
    """

    def __init__(
        self,
        img_size: int = 32,
        patch_size: int = 4,
        in_chans: int = 3,
        num_classes: int = 10,
        embed_dim: int = 192,
        depth: int = 6,
        num_heads: int = 3,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
        attn_dropout: float = 0.0,
        use_pos_embed: bool = True,
        pool: str = "cls",
    ):
        super().__init__()
        pool = pool.lower()
        if pool not in ("cls", "mean", "gap"):
            raise ValueError(f"pool phải là 'cls' hoặc 'mean'/'gap', nhận được '{pool}'.")

        self.img_size = img_size
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.use_pos_embed = bool(use_pos_embed)
        self.pool = "cls" if pool == "cls" else "mean"
        self.use_cls_token = self.pool == "cls"
        self.num_prefix_tokens = 1 if self.use_cls_token else 0

        self.patch_embed = PatchEmbedding(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=in_chans,
            embed_dim=embed_dim,
        )
        num_tokens = self.patch_embed.num_patches + self.num_prefix_tokens

        if self.use_cls_token:
            self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        else:
            self.cls_token = None

        if self.use_pos_embed:
            self.pos_embed = nn.Parameter(torch.zeros(1, num_tokens, embed_dim))
        else:
            self.pos_embed = None

        self.pos_drop = nn.Dropout(p=dropout)

        self.blocks = nn.ModuleList(
            [
                TransformerEncoderBlock(
                    embed_dim=embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    dropout=dropout,
                    attn_dropout=attn_dropout,
                )
                for _ in range(depth)
            ]
        )

        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

        self._init_weights()

    def _init_weights(self) -> None:
        if self.pos_embed is not None:
            nn.init.trunc_normal_(self.pos_embed, std=0.02)
        if self.cls_token is not None:
            nn.init.trunc_normal_(self.cls_token, std=0.02)

        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Conv2d)):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(
        self,
        x: torch.Tensor,
        return_attention: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, List[torch.Tensor]]]:
        batch_size = x.size(0)
        x = self.patch_embed(x)  # (B, N_patches, D)

        if self.use_cls_token and self.cls_token is not None:
            cls_tokens = self.cls_token.expand(batch_size, -1, -1)  # (B, 1, D)
            x = torch.cat((cls_tokens, x), dim=1)  # (B, 1 + N_patches, D)

        if self.use_pos_embed and self.pos_embed is not None:
            x = x + self.pos_embed

        x = self.pos_drop(x)

        attentions: List[torch.Tensor] = []
        for blk in self.blocks:
            if return_attention:
                x, attn = blk(x, return_attention=True)
                attentions.append(attn)
            else:
                x = blk(x, return_attention=False)

        x = self.norm(x)

        if self.use_cls_token:
            feat = x[:, 0]  # Vector đại diện từ CLS token
        else:
            feat = x.mean(dim=1)  # Global Average Pooling trên toàn bộ patch tokens

        logits = self.head(feat)
        if return_attention:
            return logits, attentions
        return logits


# ==============================================================================
# 2. RESNET-18 (32x32) — TÁI SỬ DỤNG TỪ P2 ĐỂ SO SÁNH CÔNG BẰNG VỚI MINIVIT
# ==============================================================================


class BasicBlock(nn.Module):
    """Khối BasicBlock chuẩn của ResNet-18 (tái sử dụng từ P2)."""

    expansion: int = 1

    def __init__(
        self,
        in_planes: int,
        planes: int,
        stride: int = 1,
        use_bn: bool = True,
        use_residual: bool = True,
    ):
        super().__init__()
        self.use_residual = use_residual
        use_bias = not use_bn

        self.conv1 = nn.Conv2d(
            in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=use_bias
        )
        self.bn1 = nn.BatchNorm2d(planes) if use_bn else nn.Identity()
        self.relu1 = nn.ReLU(inplace=True)

        self.conv2 = nn.Conv2d(
            planes, planes, kernel_size=3, stride=1, padding=1, bias=use_bias
        )
        self.bn2 = nn.BatchNorm2d(planes) if use_bn else nn.Identity()
        self.relu2 = nn.ReLU(inplace=True)

        self.downsample = None
        if use_residual and (stride != 1 or in_planes != planes * self.expansion):
            ds_layers: List[nn.Module] = [
                nn.Conv2d(
                    in_planes,
                    planes * self.expansion,
                    kernel_size=1,
                    stride=stride,
                    bias=use_bias,
                )
            ]
            if use_bn:
                ds_layers.append(nn.BatchNorm2d(planes * self.expansion))
            self.downsample = nn.Sequential(*ds_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = self.relu1(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.use_residual:
            if self.downsample is not None:
                identity = self.downsample(x)
            out = out + identity
        return self.relu2(out)


class ResNet18CIFAR(nn.Module):
    """
    ResNet-18 tùy biến cho ảnh 32x32 (tái sử dụng nguyên kiến trúc từ P2):
    - Conv 3x3 stride 1, không MaxPool đầu vào -> giữ nguyên chi tiết 32x32 ở layer1.
    - Tổng số tham số: 11,173,962 (~11.17M).
    """

    def __init__(
        self,
        num_classes: int = 10,
        use_bn: bool = True,
        use_residual: bool = True,
        block: Type[BasicBlock] = BasicBlock,
    ):
        super().__init__()
        self.in_planes = 64
        self.use_bn = use_bn
        self.use_residual = use_residual
        use_bias = not use_bn

        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=use_bias)
        self.bn1 = nn.BatchNorm2d(64) if use_bn else nn.Identity()
        self.relu = nn.ReLU(inplace=True)

        self.layer1 = self._make_layer(block, 64, num_blocks=2, stride=1)
        self.layer2 = self._make_layer(block, 128, num_blocks=2, stride=2)
        self.layer3 = self._make_layer(block, 256, num_blocks=2, stride=2)
        self.layer4 = self._make_layer(block, 512, num_blocks=2, stride=2)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * block.expansion, num_classes)

        self._init_weights()

    def _make_layer(
        self,
        block: Type[BasicBlock],
        planes: int,
        num_blocks: int,
        stride: int,
    ) -> nn.Sequential:
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(
                block(
                    in_planes=self.in_planes,
                    planes=planes,
                    stride=s,
                    use_bn=self.use_bn,
                    use_residual=self.use_residual,
                )
            )
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.01)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = torch.flatten(self.avgpool(x), 1)
        return self.fc(x)


# ==============================================================================
# 3. PRETRAINED MODELS (timm: ViT-B/16 & ResNet-50 CHO CIFAR-100 224x224)
# ==============================================================================


def _freeze_backbone_keep_head(model: nn.Module) -> None:
    """
    Chế độ Linear Probe: đóng băng toàn bộ trọng số backbone (`requires_grad=False`)
    và chỉ mở khóa lớp phân loại đầu ra (head / fc).
    """
    for param in model.parameters():
        param.requires_grad = False

    unfrozen = 0
    if hasattr(model, "get_classifier"):
        head = model.get_classifier()
        if isinstance(head, nn.Module):
            for param in head.parameters():
                param.requires_grad = True
                unfrozen += param.numel()

    if unfrozen == 0:
        for name, param in model.named_parameters():
            if name.startswith(("head.", "fc.", "classifier.")):
                param.requires_grad = True
                unfrozen += param.numel()

    if unfrozen == 0:
        raise RuntimeError(
            "Không tìm thấy lớp classifier head để mở khóa khi bật freeze_backbone=True!"
        )

    # Đánh dấu để engine giữ backbone ở eval() (tránh lệch running stats của BN / Dropout)
    model.freeze_backbone = True


def build_timm_model(
    timm_name: str,
    num_classes: int = 100,
    pretrained: bool = True,
    freeze_backbone: bool = False,
    drop_rate: float = 0.0,
) -> nn.Module:
    """Khởi tạo mô hình pretrained từ thư viện `timm` (ViT-B/16, ResNet-50, ...)."""
    try:
        import timm
    except ImportError as exc:
        raise ImportError(
            "Cần cài đặt thư viện `timm` cho mô hình pretrained (ViT-B/16, ResNet-50). "
            "Chạy: pip install timm"
        ) from exc

    model = timm.create_model(
        timm_name,
        pretrained=pretrained,
        num_classes=num_classes,
        drop_rate=drop_rate,
    )
    model.freeze_backbone = False
    if freeze_backbone:
        _freeze_backbone_keep_head(model)
    return model


def is_vit_model(model: nn.Module, model_name: Optional[str] = None) -> bool:
    """Kiểm tra xem mô hình có phải Vision Transformer (hỗ trợ Attention Rollout) hay không."""
    if isinstance(model, MiniViT):
        return True
    if model_name and "vit" in model_name.lower():
        return True
    cls_name = model.__class__.__name__.lower()
    return "visiontransformer" in cls_name or "vit" in cls_name


def get_model_norm_stats(
    model: nn.Module,
    config: Dict[str, Any],
) -> Tuple[Tuple[float, float, float], Tuple[float, float, float]]:
    """
    Lấy thống kê chuẩn hóa (mean, std) khớp chính xác với mô hình:
    - Nếu config chỉ định tường minh `data.norm_mean` và `data.norm_std` -> dùng trực tiếp.
    - Nếu là model `timm` pretrained -> đọc trực tiếp `model.default_cfg['mean'/'std']`
      (đặc biệt quan trọng vì `vit_base_patch16_224` của timm dùng mean/std = 0.5,
      trong khi `resnet50` dùng chuẩn ImageNet 0.485/0.456/0.406).
    - Nếu là model train từ đầu (32x32) -> dùng thống kê của CIFAR-10 hoặc CIFAR-100.
    """
    data_cfg = config.get("data", {})
    model_cfg = config.get("model", {})

    if data_cfg.get("norm_mean") is not None and data_cfg.get("norm_std") is not None:
        mean = tuple(float(v) for v in data_cfg["norm_mean"])
        std = tuple(float(v) for v in data_cfg["norm_std"])
        return mean, std

    default_cfg = getattr(model, "default_cfg", None)
    if isinstance(default_cfg, dict) and "mean" in default_cfg and "std" in default_cfg:
        mean = tuple(float(v) for v in default_cfg["mean"])
        std = tuple(float(v) for v in default_cfg["std"])
        return mean, std

    image_size = int(data_cfg.get("image_size", 32))
    model_name = str(model_cfg.get("name", "")).lower()
    if image_size >= 224:
        if "vit" in model_name:
            return VIT_IMAGENET_MEAN, VIT_IMAGENET_STD
        return IMAGENET_MEAN, IMAGENET_STD

    dataset_name = str(data_cfg.get("dataset", "cifar10")).lower()
    if dataset_name == "cifar100":
        return CIFAR100_MEAN, CIFAR100_STD
    return CIFAR10_MEAN, CIFAR10_STD


def build_model(config: Dict[str, Any]) -> nn.Module:
    """
    Khởi tạo mô hình cho nhánh p3-visionTrans dựa vào cấu hình:
    - 'mini_vit' / 'vit_scratch'       : MiniViT tự build từ đầu (CIFAR-10 32x32).
    - 'resnet18' / 'resnet18_cifar'    : ResNet-18 bản 32x32 từ P2 để đối chiếu train từ đầu.
    - 'vit_b16' / 'vit_base_patch16_224': ViT-B/16 pretrained từ `timm` (hỗ trợ Linear Probe & Full FT).
    - 'resnet50'                       : ResNet-50 pretrained từ `timm` để so với ViT-B/16 trên CIFAR-100.
    - 'timm:<model_name>'              : Bất kỳ kiến trúc nào của `timm`.
    """
    model_cfg = config.get("model", {})
    data_cfg = config.get("data", {})

    name = str(model_cfg.get("name", "mini_vit")).lower()
    num_classes = int(data_cfg.get("num_classes", 10))
    image_size = int(data_cfg.get("image_size", 32))

    if name in ("mini_vit", "vit_scratch", "minivit"):
        return MiniViT(
            img_size=int(model_cfg.get("img_size", image_size)),
            patch_size=int(model_cfg.get("patch_size", 4)),
            in_chans=3,
            num_classes=num_classes,
            embed_dim=int(model_cfg.get("embed_dim", 192)),
            depth=int(model_cfg.get("depth", 6)),
            num_heads=int(model_cfg.get("num_heads", 3)),
            mlp_ratio=float(model_cfg.get("mlp_ratio", 4.0)),
            dropout=float(model_cfg.get("dropout", 0.1)),
            attn_dropout=float(model_cfg.get("attn_dropout", 0.0)),
            use_pos_embed=bool(model_cfg.get("use_pos_embed", True)),
            pool=str(model_cfg.get("pool", "cls")),
        )

    if name in ("resnet18", "resnet18_cifar"):
        return ResNet18CIFAR(
            num_classes=num_classes,
            use_bn=bool(model_cfg.get("use_bn", True)),
            use_residual=bool(model_cfg.get("use_residual", True)),
        )

    if name in ("vit_b16", "vit_base_patch16_224"):
        timm_id = str(model_cfg.get("timm_name", "vit_base_patch16_224"))
        return build_timm_model(
            timm_name=timm_id,
            num_classes=num_classes,
            pretrained=bool(model_cfg.get("pretrained", True)),
            freeze_backbone=bool(model_cfg.get("freeze_backbone", False)),
            drop_rate=float(model_cfg.get("dropout", 0.0)),
        )

    if name in ("resnet50", "resnet50_pretrained"):
        timm_id = str(model_cfg.get("timm_name", "resnet50"))
        return build_timm_model(
            timm_name=timm_id,
            num_classes=num_classes,
            pretrained=bool(model_cfg.get("pretrained", True)),
            freeze_backbone=bool(model_cfg.get("freeze_backbone", False)),
            drop_rate=float(model_cfg.get("dropout", 0.0)),
        )

    if name.startswith("timm:"):
        timm_id = name.split(":", 1)[1]
        return build_timm_model(
            timm_name=timm_id,
            num_classes=num_classes,
            pretrained=bool(model_cfg.get("pretrained", True)),
            freeze_backbone=bool(model_cfg.get("freeze_backbone", False)),
            drop_rate=float(model_cfg.get("dropout", 0.0)),
        )

    raise ValueError(
        f"Mô hình '{name}' không được hỗ trợ trong p3-visionTrans. "
        "Các tùy chọn: mini_vit, resnet18, vit_b16, resnet50, timm:<name>"
    )
