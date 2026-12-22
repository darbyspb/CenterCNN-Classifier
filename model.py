import torch
import torch.nn as nn
import torch.nn.functional as F

from config import DROPOUT


class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)), inplace=True)
        x = F.relu(self.bn2(self.conv2(x)), inplace=True)
        return x


class MultitaskNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc1 = ConvBlock(1, 16)
        self.enc2 = ConvBlock(16, 32)
        self.enc3 = ConvBlock(32, 64)
        self.bottleneck = ConvBlock(64, 96)

        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        self.fc_shared = nn.Linear(96, 96)
        self.dropout = nn.Dropout(DROPOUT)
        self.class_head = nn.Linear(96, 1)
        self.count_head = nn.Linear(96, 4)

        self.dec3 = ConvBlock(96 + 64, 64)
        self.dec2 = ConvBlock(64 + 32, 32)
        self.dec1 = ConvBlock(32 + 16, 16)
        self.heatmap_head = nn.Conv2d(16, 1, kernel_size=1)

    def forward(self, x):
        s1 = self.enc1(x)                  # 64x64
        p1 = self.pool(s1)                 # 32x32
        s2 = self.enc2(p1)                 # 32x32
        p2 = self.pool(s2)                 # 16x16
        s3 = self.enc3(p2)                 # 16x16
        p3 = self.pool(s3)                 # 8x8
        b = self.bottleneck(p3)            # 8x8

        # Global heads.
        g = F.adaptive_avg_pool2d(b, 1).flatten(1)
        g = self.dropout(F.relu(self.fc_shared(g), inplace=True))
        class_logits = self.class_head(g).squeeze(-1)
        count_logits = self.count_head(g)

        # Spatial decoder.
        d = F.interpolate(b, scale_factor=2, mode="nearest")
        d = self.dec3(torch.cat([d, s3], dim=1))
        d = F.interpolate(d, scale_factor=2, mode="nearest")
        d = self.dec2(torch.cat([d, s2], dim=1))
        d = F.interpolate(d, scale_factor=2, mode="nearest")
        d = self.dec1(torch.cat([d, s1], dim=1))
        heat_logits = self.heatmap_head(d)

        return {
            "class_logits": class_logits,
            "count_logits": count_logits,
            "heatmap_logits": heat_logits,
            "class_output": torch.sigmoid(class_logits),
            "count_output": torch.softmax(count_logits, dim=-1),
            "heatmap_output": torch.sigmoid(heat_logits),
        }


def build_model(device):
    return MultitaskNet().to(device)