"""Feature Consistency Alignment (FCA).

As described in Section 3.3 of the paper, FCA aligns shallow and deep
features.  Instead of naive bilinear interpolation (which amplifies
adversarial noise), FCA predicts a 2D offset from the concatenated features,
warps the deep feature accordingly, and then fuses it with the shallow feature
through a channel-attention mechanism.  This keeps the shallow and deep
features spatially consistent.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class FeatureConsistencyAlignment(nn.Module):
    """Align and fuse deep and shallow features.

    Args:
        deep_channels: number of channels of the deep feature (e.g. 2C).
        shallow_channels: number of channels of the shallow feature (e.g. C).
        reduction: channel reduction ratio used by the channel attention.
    """

    def __init__(self, deep_channels, shallow_channels, reduction=16):
        super().__init__()

        # 1x1 convolution to reduce the channel dimension of the deep feature.
        self.deep_reduce = nn.Sequential(
            nn.Conv2d(deep_channels, shallow_channels, kernel_size=1),
            nn.BatchNorm2d(shallow_channels),
            nn.ReLU(inplace=True),
        )

        # 3x3 convolution producing a 2D offset (horizontal + vertical).
        self.offset_conv = nn.Conv2d(
            shallow_channels * 2, 2, kernel_size=3, padding=1
        )

        # 3x3 convolution on the concatenated warped + shallow features.
        self.fuse_conv = nn.Sequential(
            nn.Conv2d(shallow_channels * 2, shallow_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(shallow_channels),
            nn.ReLU(inplace=True),
        )

        # Channel attention: GAP -> 1x1 -> ReLU -> 1x1 -> Sigmoid (Eq. 21).
        reduced = max(shallow_channels // reduction, 1)
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(shallow_channels, reduced, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(reduced, shallow_channels, kernel_size=1),
            nn.Sigmoid(),
        )

    @staticmethod
    def warp(x, offset):
        """Spatially transform ``x`` with a dense 2D ``offset`` using grid_sample.

        Args:
            x: feature to warp, shape (B, C, H, W).
            offset: predicted offsets, shape (B, 2, H, W). Channel 0 is the
                horizontal (x) shift, channel 1 the vertical (y) shift, in
                pixels.

        Returns:
            Warped feature of the same shape as ``x``.
        """
        b, c, h, w = x.shape

        # Base sampling grid in normalized coordinates [-1, 1].
        yy = torch.linspace(-1, 1, h, device=x.device).view(1, 1, h, 1).expand(b, 1, h, w)
        xx = torch.linspace(-1, 1, w, device=x.device).view(1, 1, 1, w).expand(b, 1, h, w)
        grid = torch.cat([xx, yy], dim=1).permute(0, 2, 3, 1)   # (B, H, W, 2)

        # Convert pixel offsets to normalized coordinates.
        offset = offset.permute(0, 2, 3, 1)                     # (B, H, W, 2)
        offset_x = offset[..., 0] / max(w - 1, 1)
        offset_y = offset[..., 1] / max(h - 1, 1)
        offset = torch.stack([offset_x, offset_y], dim=-1)

        warped_grid = grid + offset
        return F.grid_sample(
            x, warped_grid, mode="bilinear", padding_mode="border", align_corners=True
        )

    def forward(self, deep, shallow):
        """Forward pass.

        Args:
            deep: deep feature (B, 2C, H/2, W/2) from GCAM.
            shallow: shallow feature (B, C, H, W) from the backbone.

        Returns:
            Consistently aligned fusion feature (B, C, H, W).
        """
        h, w = shallow.shape[2:]

        # Reduce channels and upsample deep feature to the shallow resolution.
        deep_reduced = self.deep_reduce(deep)
        deep_up = F.interpolate(
            deep_reduced, size=(h, w), mode="bilinear", align_corners=False
        )

        # Predict the 2D offset (Eq. 18).
        concat = torch.cat([shallow, deep_up], dim=1)
        offset = self.offset_conv(concat)

        # Warp the deep feature and fuse with the shallow feature (Eq. 19, 20).
        deep_warped = self.warp(deep_up, offset)
        fu = self.fuse_conv(torch.cat([deep_warped, shallow], dim=1))

        # Global channel weights and consistent fusion (Eq. 21, 22).
        fm = self.channel_attention(fu)
        fa = fu + fm * fu
        return fa
