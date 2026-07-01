"""
Dual Attention Module (创新点2)

在 Transformer Bottleneck 处，通过通道注意力和频率注意力重新校准特征。

- Channel Attention (SE Block): 自适应加权不同通道的特征响应，抑制噪声主导通道
- Frequency Attention: 不同频率带受噪声影响程度不同，动态调整各频带权重
"""

import torch
import torch.nn as nn


class ChannelAttention(nn.Module):
    """
    通道注意力 (Squeeze-and-Excitation)

    对每个通道，沿 T 和 F 维度做全局平均池化，
    通过两层全连接网络学习通道权重。

    Input:  (B, C, T, F)
    Output: (B, C, T, F)
    """

    def __init__(self, channels, reduction=4):
        super().__init__()
        mid_channels = max(channels // reduction, 4)
        self.fc = nn.Sequential(
            nn.Linear(channels, mid_channels),
            nn.ReLU(inplace=True),
            nn.Linear(mid_channels, channels),
            nn.Sigmoid()
        )

    def forward(self, x):
        """
        Args:
            x: (B, C, T, F)
        Returns:
            (B, C, T, F) 通道加权后的特征
        """
        b, c, t, f = x.shape
        # Squeeze: 全局平均池化 -> (B, C)
        y = x.mean(dim=[2, 3])
        # Excitation: 两层FC -> (B, C) 通道权重
        y = self.fc(y)
        # Scale: 广播乘回
        return x * y.view(b, c, 1, 1)


class FrequencyAttention(nn.Module):
    """
    频率注意力

    沿时间维度平均，通过 1x1 卷积学习频率维度的权重。
    高频成分容易被噪声覆盖且难以恢复，低频成分通常信噪比更高，
    频率注意力自适应地为不同频带分配不同权重。

    Input:  (B, C, T, F)
    Output: (B, C, T, F)
    """

    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm1d(channels),
            nn.Sigmoid()
        )

    def forward(self, x):
        """
        Args:
            x: (B, C, T, F)
        Returns:
            (B, C, T, F) 频率加权后的特征
        """
        # 沿时间维平均 -> (B, C, F)
        y = x.mean(dim=2)
        # 1x1 卷积学习频率权重 -> (B, C, F)
        y = self.conv(y)
        # 广播乘回 -> (B, C, T, F)
        return x * y.unsqueeze(2)


class DualAttention(nn.Module):
    """
    双域注意力模块

    通道注意力和频率注意力串联使用，形成对噪声特征的双重抑制机制。

    Input:  (B, C, T, F)
    Output: (B, C, T, F)
    """

    def __init__(self, channels, reduction=4):
        super().__init__()
        self.channel_attn = ChannelAttention(channels, reduction)
        self.freq_attn = FrequencyAttention(channels)

    def forward(self, x):
        """
        Args:
            x: (B, C, T, F) Transformer 输出特征
        Returns:
            (B, C, T, F) 双域注意力校准后的特征
        """
        x = self.channel_attn(x)  # 通道校准
        x = self.freq_attn(x)     # 频率校准
        return x
