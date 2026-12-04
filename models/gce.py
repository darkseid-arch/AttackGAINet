"""Global Context Encoder (GCE).

As described in Section 3.1 of the paper, GCE re-adjusts the dependencies
between spatial positions via second-order (bilinear) feature fusion.  It
encodes long-range global context, which is robust to adversarial noise.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class GlobalContextEncoder(nn.Module):
    """Encode global spatial context with a bilinear pooling attention.

    Args:
        in_channels: number of channels of the input feature map.
        reduction: channel reduction ratio r used by the 1x1 convolutions.
    """

    def __init__(self, in_channels, reduction=16):
        super().__init__()
        self.reduced_channels = max(in_channels // reduction, 1)

        # Three 1x1 convolutions obtain F1, F2 and F3 (dimension reduction).
        self.conv_f1 = nn.Conv2d(in_channels, self.reduced_channels, kernel_size=1)
        self.conv_f2 = nn.Conv2d(in_channels, self.reduced_channels, kernel_size=1)
        self.conv_f3 = nn.Conv2d(in_channels, self.reduced_channels, kernel_size=1)

        self.softmax = nn.Softmax(dim=-1)

        # Restore the original channel dimension.
        self.conv_out = nn.Conv2d(self.reduced_channels, in_channels, kernel_size=1)
        self.bn = nn.BatchNorm2d(in_channels)

    def forward(self, x):
        """Forward pass.

        Args:
            x: feature tensor of shape (B, C, H, W).

        Returns:
            Globally encoded feature with the same shape as ``x``.
        """
        b, c, h, w = x.shape
        n = h * w

        # Flatten spatial dimensions: V1, V2, V3 in R^(B, C/r, N).
        v1 = self.conv_f1(x).view(b, -1, n)          # (B, C/r, N)
        v2 = self.conv_f2(x).view(b, -1, n)          # (B, C/r, N)
        v3 = self.conv_f3(x).view(b, -1, n)          # (B, C/r, N)

        # Bilinear fusion of V1 and V2 -> spatial correlation matrix S (B, N, N).
        # S[j, i] = exp(V1_i . V2_j) / sum_i exp(V1_i . V2_j)   (Eq. 10)
        theta = v1.transpose(1, 2)                   # (B, N, C/r)
        phi = v2                                     # (B, C/r, N)
        s = self.softmax(torch.bmm(theta, phi))      # (B, N, N)

        # Aggregate V3 with the spatial correlation: E = V3 @ S^T  (Eq. 11).
        e = torch.bmm(v3, s.transpose(1, 2))         # (B, C/r, N)
        e = e.view(b, -1, h, w)

        # Restore channels and add residual connection to the input feature.
        e = self.conv_out(e)
        e = self.bn(e + x)
        return F.relu(e, inplace=True)
