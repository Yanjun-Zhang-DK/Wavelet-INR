import torch
import torch.nn as nn
import torch.nn.functional as F
import math
def dwt_init(x):
    x01 = x[:, :, 0::2, :] / 2
    x02 = x[:, :, 1::2, :] / 2
    x1 = x01[:, :, :, 0::2]
    x2 = x02[:, :, :, 0::2]
    x3 = x01[:, :, :, 1::2]
    x4 = x02[:, :, :, 1::2]
    x_LL = x1 + x2 + x3 + x4
    x_HL = -x1 - x2 + x3 + x4
    x_LH = -x1 + x2 - x3 + x4
    x_HH = x1 - x2 - x3 + x4

    return torch.cat((x_LL, x_HL, x_LH, x_HH), 1)

def iwt_init(x):
    r = 2
    in_batch, in_channel, in_height, in_width = x.size()
    # print([in_batch, in_channel, in_height, in_width])
    out_batch, out_channel, out_height, out_width = in_batch, int(
        in_channel / (r ** 2)), r * in_height, r * in_width
    x1 = x[:, 0:out_channel, :, :] / 2
    x2 = x[:, out_channel:out_channel * 2, :, :] / 2
    x3 = x[:, out_channel * 2:out_channel * 3, :, :] / 2
    x4 = x[:, out_channel * 3:out_channel * 4, :, :] / 2

    h = torch.zeros([out_batch, out_channel, out_height, out_width]).float().cuda()

    h[:, :, 0::2, 0::2] = x1 - x2 - x3 + x4
    h[:, :, 1::2, 0::2] = x1 - x2 + x3 - x4
    h[:, :, 0::2, 1::2] = x1 + x2 - x3 - x4
    h[:, :, 1::2, 1::2] = x1 + x2 + x3 + x4

    return h

class DWT(nn.Module):
    def __init__(self):
        super(DWT, self).__init__()
        self.requires_grad = False

    def forward(self, x):
        return dwt_init(x)

class IWT(nn.Module):
    def __init__(self):
        super(IWT, self).__init__()
        self.requires_grad = False

    def forward(self, x):
        return iwt_init(x)

class EfficientChannelAttention(nn.Module):
    def __init__(self, channels, gamma=2, b=1):
        super().__init__()
        self.channels = channels
        kernel_size = int(abs((math.log2(channels) + b) / gamma))
        kernel_size = kernel_size if kernel_size % 2 else kernel_size + 1
        self.conv = nn.Conv1d(1, 1, kernel_size, padding=(kernel_size-1)//2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # x: [B, C, H, W]
        gap = F.adaptive_avg_pool2d(x, 1)  # [B, C, 1, 1]
        gap = gap.squeeze(-1).transpose(1, 2)  # [B, 1, C]
        weights = self.conv(gap)  # [B, 1, C]
        weights = self.sigmoid(weights.transpose(1, 2).unsqueeze(-1))  # [B, C, 1, 1]
        return x * weights.expand_as(x)

class CrossWindowInteraction(nn.Module):
    """相邻窗口token交互层（3x3深度可分离卷积实现）"""

    def __init__(self, dim, window_size):
        super().__init__()
        self.window_size = window_size
        self.conv = nn.Conv2d(
            dim, dim,
            kernel_size=3, stride=1, padding=1,
            groups=dim,  # 深度可分离卷积减少计算量
            bias=False
        )
        self.norm = nn.LayerNorm(dim)  # 保持数值稳定性

    def forward(self, x, H, W):
        """
        输入:
            x: [B, L, C] (L = H*W)
            H, W: 特征图空间维度
        输出:
            [B, L, C] (与输入维度一致)
        """
        B, L, C = x.shape
        assert L == H * W, "输入特征长度与H*W不匹配"

        # 转换为图像格式 [B, C, H, W]
        x = x.transpose(1, 2).view(B, C, H, W)

        # 跨窗口交互（3x3卷积处理相邻窗口边界）
        x = self.conv(x)  # [B, C, H, W]

        # 恢复序列格式 [B, L, C]
        x = x.view(B, C, H * W).transpose(1, 2)
        return self.norm(x)  # 层归一化防止数值爆炸


class ExplicitParallelFusion(nn.Module):
    """"""
    def __init__(self, C, reduction=15):
        super().__init__()
        # 空间路径
        self.spatial_branch = nn.Sequential(
            nn.Conv2d(4*C, C//reduction, 3, padding=1, groups=4),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(1)
        )
        # 频率路径
        self.freq_branch = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(4*C, C//reduction, 1),
            nn.GELU()
        )
        # 融合层
        self.fusion = nn.Sequential(
            nn.Conv2d(2*(C//reduction), 4, 1),
            nn.Softmax(dim=1)
        )

    def forward(self, x):
        spatial = self.spatial_branch(x)  # [B,C//r,1,1]
        freq = self.freq_branch(x)       # [B,C//r,1,1]
        weights = self.fusion(torch.cat([spatial, freq], dim=1))  # [B,4,1,1]
        return weights

class WaveletFrequencyFilter(nn.Module):
    def __init__(self, channels, reduction_ratio=15, gamma=2, b=1):
        super().__init__()
        self.DWT = DWT()
        self.IWT = IWT()

        # Attention mechanism
        self.band_attention = nn.ModuleList([
            EfficientChannelAttention(channels, gamma, b) for _ in range(4)
        ])

        # Cross-window interaction module
        self.cross_window = CrossWindowInteraction(channels, window_size=3)

        # Fusion weight generation
        self.fusion_weights = ExplicitParallelFusion(channels, reduction_ratio)

        # Low-frequency enhancement
        self.low_freq_enhance = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels),
            nn.Conv2d(channels, channels, 1),
            nn.GELU()
        )

        # High-frequency enhancement
        self.high_freq_enhance = nn.Sequential(
            nn.Conv2d(channels * 3, channels * 3, 3, padding=1, groups=3),
            nn.Conv2d(channels * 3, channels * 3, 1),
            nn.GELU()
        )

    def forward(self, x):
        B, C, H, W = x.shape
        residual = x

        # Wavelet decomposition
        x_dwt = self.DWT(x)  # [B, C*4, H/2, W/2]
        bands = torch.split(x_dwt, C, dim=1)  #

        processed_bands = []
        # Low-frequency processing
        ll_band = self.low_freq_enhance(bands[0])
        processed_bands.append(self.band_attention[0](ll_band))

        # High-frequency merging processing
        high_bands = torch.cat(bands[1:], dim=1)  # [B, 3C, H/2, W/2]
        high_bands = self.high_freq_enhance(high_bands)
        h_bands = torch.split(high_bands, C, dim=1)  #

        for i in range(3):
            processed_bands.append(self.band_attention[i + 1](h_bands[i]))  # HL/LH/HH+ECA

        # Frequency band fusion
        fusion_input = torch.cat(processed_bands, dim=1)  # [B, C*4, H/2, W/2]
        weights = self.fusion_weights(fusion_input)  # [B, 4, 1, 1]

        spatial_weights = F.interpolate(weights, size=(H // 2, W // 2), mode='nearest')

        weighted_bands = [
            processed_bands[i] * spatial_weights[:, i:i + 1]
            for i in range(4)
        ]
        fused = torch.cat(weighted_bands, dim=1)  # [B, C*4, H/2, W/2]

        # Wavelet reconstruction
        out = self.IWT(fused)

        # Cross-window interaction
        out = out.flatten(2).transpose(1, 2)  # [B, H*W, C]
        out = self.cross_window(out, H, W)
        out = out.transpose(1, 2).view(B, C, H, W)

        return out + residual