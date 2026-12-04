"""Global Coordinate Attention Mechanism (GCAM).

As described in Section 3.2 of the paper, GCAM performs global average pooling
along the height and width directions, encodes the two directions into a pair
of direction-aware attention maps, and applies them to the input feature to
enhance the global representation while suppressing adversarial noise.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class GlobalCoordinateAttention(nn.Module):
    """Direction-aware and position-sensitive coordinate attention.

    Args:
        in_channels: number of input channels C.
        reduction: channel reduction ratio r for the squeezed feature.
    """

    def __init__(self, in_channels, reduction=16):
        super().__init__()
        self.reduced_channels = max(in_channels // reduction, 1)

        # Shared 1x1 convolution (Eq. 14) on the concatenated direction features.
        self.conv_reduce = nn.Conv2d(in_channels, self.reduced_channels, kernel_size=1)
        self.bn = nn.BatchNorm2d(self.reduced_channels)

        # Direction-specific 1x1 convolutions (Eq. 15, 16).
        self.conv_h = nn.Conv2d(self.reduced_channels, in_channels, kernel_size=1)
        self.conv_w = nn.Conv2d(self.reduced_channels, in_channels, kernel_size=1)

    def forward(self, x):
        """Forward pass.

        Args:
            x: feature tensor of shape (B, C, H, W).

        Returns:
            Globally enhanced feature with the same shape as ``x``.
        """
        b, c, h, w = x.shape

        # Directional global average pooling (Eq. 12, 13).
        # z_h holds one value per row -> (B, C, H, 1); z_w -> (B, C, 1, W).
        z_h = x.mean(dim=3, keepdim=True)
        z_w = x.mean(dim=2, keepdim=True)

        # Concatenate along the spatial dimension: (B, C, 1, H + W).
        # To concatenate on the H axis, transpose z_w from (B, C, 1, W) to
        # (B, C, W, 1).
        z_w_t = z_w.permute(0, 1, 3, 2)              # (B, C, W, 1)
        y = torch.cat([z_h, z_w_t], dim=2)           # (B, C, H+W, 1)

        y = self.conv_reduce(y)                     # (B, C/r, H+W, 1)
        y = self.bn(y)
        y = F.relu(y, inplace=True)

        # Split back into the two directions.
        f_h, f_w = torch.split(y, [h, w], dim=2)
        f_w = f_w.permute(0, 1, 3, 2)                # (B, C/r, 1, W)

        g_h = torch.sigmoid(self.conv_h(f_h))       # (B, C, H, 1)
        g_w = torch.sigmoid(self.conv_w(f_w))       # (B, C, 1, W)

        # Broadcast attention weights back onto the input (Eq. 17).
        return x * g_h * g_w
