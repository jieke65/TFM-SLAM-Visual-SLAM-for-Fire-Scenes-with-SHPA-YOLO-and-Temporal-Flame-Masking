import torch
import torch.nn as nn


class BiFPNFuse(nn.Module):
    """Fixed-channel weighted additive fusion for BiFPN nodes.

    Each input is projected to the requested output width before fusion. The
    non-negative normalized weights are learned during training, and inputs
    are combined by weighted addition as in the original BiFPN design.
    Spatial resizing is intentionally kept in the model YAML so every fusion
    node receives tensors at the same resolution.
    """

    def __init__(self, in_channels, out_channels, eps=1e-4):
        super().__init__()
        if not isinstance(in_channels, (list, tuple)) or len(in_channels) < 2:
            raise ValueError("BiFPNFuse requires at least two input feature maps")
        self.eps = eps
        self.projections = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(channels, out_channels, kernel_size=1, stride=1, padding=0, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.SiLU(),
            )
            for channels in in_channels
        )
        self.weights = nn.Parameter(torch.ones(len(in_channels), dtype=torch.float32))

    def forward(self, inputs):
        if not isinstance(inputs, (list, tuple)):
            raise TypeError("BiFPNFuse expects a list or tuple of feature maps")
        if len(inputs) != len(self.projections):
            raise ValueError(f"Expected {len(self.projections)} inputs, got {len(inputs)}")
        projected = [projection(feature) for projection, feature in zip(self.projections, inputs)]
        weights = torch.relu(self.weights)
        weights = weights / (weights.sum() + self.eps)
        return sum(weight * feature for weight, feature in zip(weights, projected))

class BiFPNBlock(nn.Module):
    """
    BiFPN block with learnable weights
    Input: concatenated feature [B, C1 + C2, H, W]
    Output: fused feature [B, C1 + C2, H, W]
    """
    def __init__(self, eps=1e-4, use_dwconv=True):
        super().__init__()
        self.eps = eps
        self.w = nn.Parameter(torch.ones(2), requires_grad=True)
        self.use_dwconv = use_dwconv
        self.conv = None
        self.bn = None
        self.act = nn.SiLU()

    def forward(self, x):
        # x: [B, C1 + C2, H, W]
        c1 = x.shape[1] // 2
        x1, x2 = x[:, :c1], x[:, c1:]

        w = self.w / (self.w.sum() + self.eps)
        out = torch.cat([w[0]*x1, w[1]*x2], dim=1)  # concat后通道 = C1+C2

        # 动态初始化卷积和BN（第一次forward时）
        if self.conv is None:
            in_channels = out.shape[1]
            if self.use_dwconv:
                self.conv = nn.Conv2d(
                    in_channels,
                    in_channels,
                    kernel_size=3,
                    padding=1,
                    groups=in_channels,  # depthwise conv
                    bias=False
                )
            else:
                self.conv = nn.Conv2d(in_channels, in_channels, 3, 1, 1)
            self.bn = nn.BatchNorm2d(in_channels)
            self.conv = self.conv.to(out.device)
            self.bn = self.bn.to(out.device)

        return self.act(self.bn(self.conv(out)))
