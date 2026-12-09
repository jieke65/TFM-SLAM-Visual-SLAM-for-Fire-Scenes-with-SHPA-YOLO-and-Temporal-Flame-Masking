# ultralytics/nn/modules/aspp.py
import torch
import torch.nn as nn
import torch.nn.functional as F

# follow Ultralytics style: Conv + BN + SiLU (SiLU == swish) helper
class ConvBNAct(nn.Module):
    def __init__(self, in_ch, out_ch, k=1, p=0, s=1, dilation=1):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=k, stride=s,
                              padding=p, dilation=dilation, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

class ASPP(nn.Module):
    def __init__(self, in_channels: int, out_channels, atrous_rates=(6, 12, 18), reduce_channels=256):
        super().__init__()

        # 如果 YAML 传了 list 或 tuple 作为 out_channels，拆开
        if isinstance(out_channels, (list, tuple)):
            out_channels, atrous_rates = out_channels[0], out_channels[1]

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.reduce_channels = reduce_channels

        # 1x1 branch
        self.branch1 = ConvBNAct(in_channels, reduce_channels, k=1, p=0)

        # atrous branches (3x3 conv with dilation)
        self.branches = nn.ModuleList()
        for rate in atrous_rates:
            p = rate
            self.branches.append(ConvBNAct(in_channels, reduce_channels, k=3, p=p, dilation=rate))

        # image pooling branch
        self.image_pool = nn.AdaptiveAvgPool2d(1)
        self.image_conv = ConvBNAct(in_channels, reduce_channels, k=1, p=0)

        # final projection
        cat_ch = reduce_channels * (1 + len(atrous_rates) + 1)
        self.project = nn.Sequential(
            nn.Conv2d(cat_ch, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x):
        # x: [B, C_in, H, W]
        res = []

        # 1x1 branch
        res.append(self.branch1(x))

        # atrous branches
        for b in self.branches:
            res.append(b(x))

        # image pooling branch
        img = self.image_pool(x)  # [B, C_in, 1, 1]
        img = self.image_conv(img)  # [B, reduce_channels, 1, 1]
        img = F.interpolate(img, size=res[0].shape[-2:], mode='bilinear', align_corners=False)
        res.append(img)

        # concat along channel
        x = torch.cat(res, dim=1)

        # project to out_channels
        x = self.project(x)

        return x
