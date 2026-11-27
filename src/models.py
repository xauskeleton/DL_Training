from typing import Any, Dict, Type

import torch
import torch.nn as nn


class MLP(nn.Module):
    """
    Mô hình MLP từ P1 áp dụng cho ảnh màu CIFAR-10 (3 x 32 x 32 = 3,072 đặc trưng đầu vào).
    Kiến trúc: Flatten -> Linear(3072, 256) -> ReLU -> Linear(256, 128) -> ReLU -> Linear(128, 10).
    Tổng số tham số (mặc định): 820,874 tham số.
    """

    def __init__(
        self,
        in_features: int = 3 * 32 * 32,
        hidden_1: int = 256,
        hidden_2: int = 128,
        num_classes: int = 10,
        init_mode: str = "default",
    ):
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_1)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Linear(hidden_1, hidden_2)
        self.relu2 = nn.ReLU()
        self.fc3 = nn.Linear(hidden_2, num_classes)

        self.init_mode = init_mode
        self._init_weights(init_mode)

    def _init_weights(self, mode: str) -> None:
        mode = mode.lower()
        if mode == "default":
            return
        for m in self.modules():
            if isinstance(m, nn.Linear):
                if mode == "zeros":
                    nn.init.zeros_(m.weight)
                    nn.init.zeros_(m.bias)
                elif mode == "large":
                    nn.init.normal_(m.weight, mean=0.0, std=5.0)
                    nn.init.zeros_(m.bias)
                else:
                    raise ValueError(f"Chế độ khởi tạo '{mode}' không hợp lệ (default, zeros, large).")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.flatten(x, 1)
        x = self.relu1(self.fc1(x))
        x = self.relu2(self.fc2(x))
        return self.fc3(x)


class SmallCNN(nn.Module):
    """
    CNN nhỏ (4 lớp tích chập + 3 MaxPool + Global Average Pooling) được thiết kế có
    SỐ THAM SỐ TƯƠNG ĐƯƠNG MLP của P1 để so sánh công bằng trên CIFAR-10:
    - MLP (3072 -> 256 -> 128 -> 10): 820,874 tham số.
    - SmallCNN (3 -> 64 -> 128 -> 256 -> 192 -> GAP -> 10): 815,946 tham số (chênh lệch ~0.6%).

    Nhờ cơ chế chia sẻ trọng số (weight sharing) và kết nối cục bộ (local connectivity),
    CNN trích xuất đặc trưng không gian hiệu quả hơn hẳn MLP dù cùng ngân sách tham số.
    """

    def __init__(self, num_classes: int = 10, use_bn: bool = True):
        super().__init__()
        use_bias = not use_bn

        def _conv_block(in_c: int, out_c: int, pool: bool = True) -> nn.Sequential:
            layers = [
                nn.Conv2d(in_c, out_c, kernel_size=3, stride=1, padding=1, bias=use_bias),
                nn.BatchNorm2d(out_c) if use_bn else nn.Identity(),
                nn.ReLU(inplace=True),
            ]
            if pool:
                layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
            return nn.Sequential(*layers)

        self.features = nn.Sequential(
            _conv_block(3, 64, pool=True),     # 32x32 -> 16x16
            _conv_block(64, 128, pool=True),   # 16x16 -> 8x8
            _conv_block(128, 256, pool=True),  # 8x8 -> 4x4
            _conv_block(256, 192, pool=False), # 4x4 -> 4x4
        )
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(192, num_classes)

        self._init_weights()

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
                nn.init.kaiming_uniform_(m.weight, nonlinearity="relu")
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.fc(x)


class BasicBlock(nn.Module):
    """
    Khối BasicBlock chuẩn cho ResNet-18 (2 lớp Conv 3x3).
    Hỗ trợ bật/tắt linh hoạt:
    - `use_bn`: BatchNorm2d (khi False -> nn.Identity và bật bias cho Conv2d).
    - `use_residual`: kết nối tắt (khi False -> biến thành PlainNet-18 để ablation).

    Thiết kế dùng 2 thực thể ReLU riêng (`relu1`, `relu2`) và giữ tên thuộc tính chuẩn
    (`conv1`, `bn1`, `conv2`, `bn2`, `downsample`) để tương thích trực tiếp với:
    - P6 (Pruning chỉ cắt kênh đầu ra của `conv1` trong mỗi BasicBlock).
    - P7 (Quantization bằng `torch.ao.quantization`).
    """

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
            in_planes,
            planes,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=use_bias,
        )
        self.bn1 = nn.BatchNorm2d(planes) if use_bn else nn.Identity()
        self.relu1 = nn.ReLU(inplace=True)

        self.conv2 = nn.Conv2d(
            planes,
            planes,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=use_bias,
        )
        self.bn2 = nn.BatchNorm2d(planes) if use_bn else nn.Identity()
        self.relu2 = nn.ReLU(inplace=True)

        self.downsample = None
        if use_residual and (stride != 1 or in_planes != planes * self.expansion):
            ds_layers = [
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

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu1(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.use_residual:
            if self.downsample is not None:
                identity = self.downsample(x)
            out = out + identity

        out = self.relu2(out)
        return out


class ResNet18CIFAR(nn.Module):
    """
    ResNet-18 tùy biến cho ảnh độ phân giải nhỏ 32x32 (CIFAR-10):
    - Khác với bản ImageNet (Conv 7x7 stride 2 + MaxPool làm giảm 4 lần kích thước ngay tầng đầu),
      bản 32x32 dùng Conv 3x3 stride 1 padding 1 và KHÔNG có MaxPool đầu vào để giữ nguyên
      chi tiết không gian 32x32 qua `layer1`.
    - 4 giai đoạn `[2, 2, 2, 2]` khối BasicBlock với số kênh `[64, 128, 256, 512]`
      tương ứng kích thước feature map: 32x32 -> 16x16 -> 8x8 -> 4x4 -> GAP(1x1) -> FC(10).
    - Tổng số tham số (use_bn=True, use_residual=True): 11,173,962 tham số.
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

        # Stem tối ưu cho ảnh 32x32
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=use_bias)
        self.bn1 = nn.BatchNorm2d(64) if use_bn else nn.Identity()
        self.relu = nn.ReLU(inplace=True)

        # 4 tầng Residual (2-2-2-2 = 18 lớp có trọng số)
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
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.fc(x)


def build_model(config: Dict[str, Any]) -> nn.Module:
    """
    Khởi tạo mô hình cho P2 dựa vào file cấu hình:
    - 'mlp'                 : MLP 2 lớp ẩn (kế thừa từ P1, 820,874 tham số trên CIFAR-10).
    - 'small_cnn' / 'cnn'   : CNN nhỏ có số tham số tương đương MLP (815,946 tham số).
    - 'resnet18' / 'resnet18_cifar': ResNet-18 bản 32x32 (hỗ trợ bật/tắt BN & Residual).
    """
    model_cfg = config.get("model", {})
    data_cfg = config.get("data", {})

    name = str(model_cfg.get("name", "resnet18")).lower()
    num_classes = int(data_cfg.get("num_classes", 10))

    if name == "mlp":
        return MLP(
            in_features=int(model_cfg.get("in_features", 3 * 32 * 32)),
            hidden_1=int(model_cfg.get("hidden_1", 256)),
            hidden_2=int(model_cfg.get("hidden_2", 128)),
            num_classes=num_classes,
            init_mode=str(model_cfg.get("init_mode", "default")),
        )

    if name in ("small_cnn", "cnn"):
        return SmallCNN(
            num_classes=num_classes,
            use_bn=bool(model_cfg.get("use_bn", True)),
        )

    if name in ("resnet18", "resnet18_cifar"):
        return ResNet18CIFAR(
            num_classes=num_classes,
            use_bn=bool(model_cfg.get("use_bn", True)),
            use_residual=bool(model_cfg.get("use_residual", True)),
        )

    raise ValueError(
        f"Mô hình '{name}' không được hỗ trợ trong P2. Các tùy chọn: mlp, small_cnn, resnet18"
    )
