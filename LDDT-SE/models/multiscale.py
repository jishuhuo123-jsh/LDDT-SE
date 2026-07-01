"""
Multi-Scale Convolution Feature Extractor (创新点1)

使用不同尺度的深度可分离卷积核 (3x3, 5x5, 7x7) 捕获多尺度局部时频特征，
弥补 Transformer 局部建模不足的问题。
"""

import torch
import torch.nn as nn


class DepthwiseSeparableConv2d(nn.Module):
    """深度可分离卷积: Depthwise Conv + Pointwise Conv"""

    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, bias=False):
        super().__init__()
        self.depthwise = nn.Conv2d(
            in_channels, in_channels,
            kernel_size=kernel_size, stride=stride,
            padding=padding, groups=in_channels, bias=bias
        )
        self.pointwise = nn.Conv2d(
            in_channels, out_channels,
            kernel_size=1, stride=1, padding=0, bias=bias
        )

    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        return x


class MultiScaleConv(nn.Module):
    """
    多尺度卷积特征提取器

    三个不同尺度的深度可分离卷积分别提取局部特征，
    拼接后通过 1x1 卷积融合。

    Input:  (B, C, T, F)
    Output: (B, C, T, F)
    """

    def __init__(self, channels, bias=False):
        super().__init__()
        padding_3 = 3 // 2   # 1
        padding_5 = 5 // 2   # 2
        padding_7 = 7 // 2   # 3

        # 三个不同尺度的深度可分离卷积分支
        self.branch_3x3 = nn.Sequential(
            DepthwiseSeparableConv2d(channels, channels, kernel_size=3, padding=padding_3, bias=bias),
            nn.BatchNorm2d(channels),
            nn.GELU()
        )
        self.branch_5x5 = nn.Sequential(
            DepthwiseSeparableConv2d(channels, channels, kernel_size=5, padding=padding_5, bias=bias),
            nn.BatchNorm2d(channels),
            nn.GELU()
        )
        self.branch_7x7 = nn.Sequential(
            DepthwiseSeparableConv2d(channels, channels, kernel_size=7, padding=padding_7, bias=bias),
            nn.BatchNorm2d(channels),
            nn.GELU()
        )

        # 1x1 卷积融合三个分支的输出 (3C -> C)
        self.fusion = nn.Sequential(
            nn.Conv2d(channels * 3, channels, kernel_size=1, bias=bias),
            nn.BatchNorm2d(channels),
            nn.GELU()
        )

    def forward(self, x):
        """
        Args:
            x: (B, C, T, F) 输入特征
        Returns:
            (B, C, T, F) 多尺度融合后的特征
        """
        out_3 = self.branch_3x3(x)
        out_5 = self.branch_5x5(x)
        out_7 = self.branch_7x7(x)

        # 在 channel 维度拼接
        out = torch.cat([out_3, out_5, out_7], dim=1)  # (B, 3C, T, F)
        out = self.fusion(out)  # (B, C, T, F)

        # 残差连接
        return out + x
