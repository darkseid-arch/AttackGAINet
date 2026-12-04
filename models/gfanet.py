"""GFANet: Global Feature Attention Network for aerial image semantic
segmentation under adversarial attacks.

Paper:
    Z. Wang, B. Wang, Y. Liu, and J. Guo, "Global Feature Attention Network:
    Addressing the Threat of Adversarial Attack for Aerial Image Semantic
    Segmentation," Remote Sensing, vol. 15, no. 5, p. 1325, 2023.

Architecture (Section 3, Figure 2 of the paper):
    - VGG16 backbone extracts hierarchical features.
    - GCE encodes global context of the deepest feature.
    - GCAM enhances global representation of deep features.
    - FCA aligns and fuses shallow and deep features in a noise-robust way.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbone import VGG16Backbone
from .gce import GlobalContextEncoder
from .gcam import GlobalCoordinateAttention
from .fca import FeatureConsistencyAlignment


class GFANet(nn.Module):
    """Global Feature Attention Network.

    Args:
        num_classes: number of semantic categories (excluding background if
            background is not counted as a class).
        in_channels: number of input image channels (3 for RGB).
        pretrained: whether to use ImageNet-pretrained VGG16 weights if
            available (handled by the training script).
        reduction: channel reduction ratio r used in GCE/GCAM/FCA.
    """

    def __init__(self, num_classes, in_channels=3, reduction=16):
        super().__init__()
        self.num_classes = num_classes

        self.backbone = VGG16Backbone(in_channels=in_channels)
        channels = self.backbone.out_channels   # [64, 128, 256, 512, 512]

        # Global context encoding of the deepest feature.
        self.gce = GlobalContextEncoder(channels[-1], reduction=reduction)

        # One GCAM per level to enhance the global representation.
        self.gcam = nn.ModuleList(
            [GlobalCoordinateAttention(c, reduction=reduction) for c in channels]
        )

        # FCA aligns each enhanced deep feature with its shallow counterpart.
        # Level i aligns feature of channels[i] (deep) with channels[i-1] (shallow).
        self.fca = nn.ModuleList(
            [
                FeatureConsistencyAlignment(
                    deep_channels=channels[i],
                    shallow_channels=channels[i - 1],
                    reduction=reduction,
                )
                for i in range(4, 0, -1)
            ]
        )

        # Final segmentation head on the shallowest (highest-resolution) level.
        self.head = nn.Sequential(
            nn.Conv2d(channels[0], channels[0], kernel_size=3, padding=1),
            nn.BatchNorm2d(channels[0]),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.1),
            nn.Conv2d(channels[0], num_classes, kernel_size=1),
        )

        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        """Forward pass.

        Args:
            x: input images, shape (B, 3, H, W).

        Returns:
            Segmentation logits, shape (B, num_classes, H, W).
        """
        input_size = x.shape[2:]

        # Extract hierarchical features from the VGG16 backbone.
        feats = self.backbone(x)   # 5 levels, resolutions 1/2 ... 1/32

        # Global context encoding of the deepest feature.
        fused = self.gce(feats[-1])

        # Top-down path: align deep features with shallow features via FCA.
        # fca[k] aligns channels[4-k] (deep) with channels[3-k] (shallow).
        for k in range(4):
            level = 4 - k                     # 4, 3, 2, 1
            shallow = feats[level - 1]

            # Enhance the current deep feature with coordinate attention.
            fused = self.gcam[level](fused)

            # Upsample the deep feature to the resolution of the shallow one.
            fused = F.interpolate(
                fused, size=shallow.shape[2:], mode="bilinear", align_corners=False
            )
            fused = self.fca[k](fused, shallow)

        logits = self.head(fused)
        logits = F.interpolate(
            logits, size=input_size, mode="bilinear", align_corners=False
        )
        return logits
