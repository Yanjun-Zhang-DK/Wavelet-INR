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

"=========通道等于4========"
"""class WaveletFrequencyFilter(nn.Module):
    def __init__(self, channels, reduction_ratio=16):
        super(WaveletFrequencyFilter, self).__init__()
        self.DWT = DWT()
        self.IWT = IWT()

        # 为每个频带（LL, HL, LH, HH）创建独立的滤波器
        self.frequency_filters = nn.ModuleList([
            nn.Sequential(
                nn.Linear(1, 1),  # 单通道直接映射
                nn.Sigmoid()

            ) for _ in range(4)  # 4个频带
        ])

    def forward(self, x):
        # Step 1: 小波分解
        x_dwt = self.DWT(x)  # [B, C*4, H/2, W/2]
        B, C, H, W = x_dwt.shape

        # Step 2: 分频带处理
        weighted_bands = []
        for i in range(4):
            band = x_dwt[:, i:i + 1, :, :]  # 提取第i个频带 [B,1,H/2,W/2]
            # 对当前频带计算注意力权重
            gap = F.adaptive_avg_pool2d(band, 1).view(B, 1)  # [B,1]
            freq_weights = self.frequency_filters[i](gap)  # [B,1]

            # 应用频带专属的权重
            weighted_band = band * freq_weights.view(B, 1, 1, 1)
            weighted_bands.append(weighted_band)

        # 合并处理后的频带
        filtered_dwt = torch.cat(weighted_bands, dim=1)  # [B,4,H/2,W/2]

        # Step 3: 小波重构
        out = self.IWT(filtered_dwt)
        return out"""

"=========通道等于180========"

"""class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features  # out_features = out_features or in_features
        hidden_features = hidden_features  # hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x
class WaveletFrequencyFilter(nn.Module):
    def __init__(self, channels, reduction_ratio=18):
        super(WaveletFrequencyFilter, self).__init__()
        self.DWT = DWT()
        self.IWT = IWT()

        self.frequency_filters = nn.ModuleList([
            nn.Sequential(
                Mlp(channels, channels // reduction_ratio, channels),  #
                nn.Softmax(dim=1)  # 对四个频带的权重归一化 改了之后
                # nn.Sigmoid()  # 保留Sigmoid确保权重在[0,1]
            ) for _ in range(4)
        ])


    def forward(self, x):
        residual = x  # 保存原始输入
        # Step 1: 小波分解
        x_dwt = self.DWT(x)  # [B, C*4, H/2, W/2]
        B, C, H, W = x_dwt.shape
        original_channels = C // 4

        # Step 2: 分频带处理
        bands = torch.split(x_dwt, original_channels, dim=1)  # 拆分为4个频带
        weighted_bands = []

        for i, band in enumerate(bands):
            # 对当前频带计算注意力权重
            gap = F.adaptive_avg_pool2d(band, 1).view(B, -1)  # [B, C]
            freq_weights = self.frequency_filters[i](gap)  # 使用对应的滤波器
            freq_weights = freq_weights.view(B, original_channels, 1, 1)

            # 应用频带专属的权重
            weighted_band = band * freq_weights
            weighted_bands.append(weighted_band)

        # 合并处理后的频带
        filtered_dwt = torch.cat(weighted_bands, dim=1)  # [B, C*4, H/2, W/2]

        # Step 3: 小波重构
        out = self.IWT(filtered_dwt)
        return out + residual"""

"=================第二种=================="
"""class WaveletFrequencyFilter(nn.Module):
    def __init__(self, channels, reduction_ratio=16, gamma=2, b=1):
        super().__init__()
        self.DWT = DWT()
        self.IWT = IWT()

        # 频带注意力部分（改进的ECA设计）
        self.band_attention = nn.ModuleList([
            EfficientChannelAttention(channels, gamma, b) for _ in range(4)
        ])

        # 跨窗口交互模块
        self.cross_window = CrossWindowInteraction(channels, window_size=3)

        # 频带融合权重生成
        self.fusion_weights = nn.Sequential(
            nn.Conv2d(channels * 4, channels // reduction_ratio, 1),
            nn.ReLU(),
            nn.Conv2d(channels // reduction_ratio, 4, 1),
            nn.Softmax(dim=1)
        )

        # 低频增强路径
        self.low_freq_enhance = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels),
            nn.Conv2d(channels, channels, 1),
            nn.GELU()
        )

        # 高频增强路径
        self.high_freq_enhance = nn.Sequential(
            nn.Conv2d(channels * 3, channels * 3, 3, padding=1, groups=3),
            nn.Conv2d(channels * 3, channels * 3, 1),
            nn.GELU()
        )

    def forward(self, x):
        B, C, H, W = x.shape
        residual = x

        # 小波分解
        x_dwt = self.DWT(x)  # [B, C*4, H/2, W/2]
        bands = torch.split(x_dwt, C, dim=1)  # 拆分为4个频带

        # 频带特异性处理
        processed_bands = []
        # 低频处理
        ll_band = self.low_freq_enhance(bands[0])
        processed_bands.append(self.band_attention[0](ll_band))  # LL+ECA

        # 高频合并处理
        high_bands = torch.cat(bands[1:], dim=1)  # [B, 3C, H/2, W/2]
        high_bands = self.high_freq_enhance(high_bands)
        h_bands = torch.split(high_bands, C, dim=1)  # 拆分为3个[B,C,...]

        # 对每个高频带应用独立ECA
        for i in range(3):
            processed_bands.append(self.band_attention[i + 1](h_bands[i]))  # HL/LH/HH+ECA

        # 频带融合
        fusion_input = torch.cat(processed_bands, dim=1)  # [B, C*4, H/2, W/2]
        weights = self.fusion_weights(F.adaptive_avg_pool2d(fusion_input, 1))  # [B, 4, 1, 1]

        # 扩展权重到各频带空间尺寸 [B, 4, H/2, W/2]WaveletFrequencyFilter
        spatial_weights = F.interpolate(weights, size=(H // 2, W // 2), mode='nearest')

        # 按频带加权并保持通道维度
        weighted_bands = [
            processed_bands[i] * spatial_weights[:, i:i + 1]
            for i in range(4)
        ]
        fused = torch.cat(weighted_bands, dim=1)  # [B, C*4, H/2, W/2]

        # 小波重构
        out = self.IWT(fused)

        # 跨窗口交互
        out = out.flatten(2).transpose(1, 2)  # [B, H*W, C]
        out = self.cross_window(out, H, W)
        out = out.transpose(1, 2).view(B, C, H, W)

        return out + residual"""

"=================第三种，改变了权重策略=================="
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

        # 频带注意力部分（改进的ECA设计）
        self.band_attention = nn.ModuleList([
            EfficientChannelAttention(channels, gamma, b) for _ in range(4)
        ])

        # 跨窗口交互模块
        self.cross_window = CrossWindowInteraction(channels, window_size=3)

        # 频带融合权重生成
        self.fusion_weights = ExplicitParallelFusion(channels, reduction_ratio)

        # 低频增强路径
        self.low_freq_enhance = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels),
            nn.Conv2d(channels, channels, 1),
            nn.GELU()
        )

        # 高频增强路径
        self.high_freq_enhance = nn.Sequential(
            nn.Conv2d(channels * 3, channels * 3, 3, padding=1, groups=3),
            nn.Conv2d(channels * 3, channels * 3, 1),
            nn.GELU()
        )

    def forward(self, x):
        B, C, H, W = x.shape
        residual = x

        # 小波分解
        x_dwt = self.DWT(x)  # [B, C*4, H/2, W/2]
        bands = torch.split(x_dwt, C, dim=1)  # 拆分为4个频带

        # 频带特异性处理
        processed_bands = []
        # 低频处理
        ll_band = self.low_freq_enhance(bands[0])
        processed_bands.append(self.band_attention[0](ll_band))  # LL+ECA

        # 高频合并处理
        high_bands = torch.cat(bands[1:], dim=1)  # [B, 3C, H/2, W/2]
        high_bands = self.high_freq_enhance(high_bands)
        h_bands = torch.split(high_bands, C, dim=1)  # 拆分为3个[B,C,...]

        # 对每个高频带应用独立ECA
        for i in range(3):
            processed_bands.append(self.band_attention[i + 1](h_bands[i]))  # HL/LH/HH+ECA

        # 频带融合
        fusion_input = torch.cat(processed_bands, dim=1)  # [B, C*4, H/2, W/2]
        weights = self.fusion_weights(fusion_input)  # [B, 4, 1, 1]

        # 扩展权重到各频带空间尺寸 [B, 4, H/2, W/2]WaveletFrequencyFilter
        spatial_weights = F.interpolate(weights, size=(H // 2, W // 2), mode='nearest')

        # 按频带加权并保持通道维度
        weighted_bands = [
            processed_bands[i] * spatial_weights[:, i:i + 1]
            for i in range(4)
        ]
        fused = torch.cat(weighted_bands, dim=1)  # [B, C*4, H/2, W/2]

        # 小波重构
        out = self.IWT(fused)

        # 跨窗口交互
        out = out.flatten(2).transpose(1, 2)  # [B, H*W, C]
        out = self.cross_window(out, H, W)
        out = out.transpose(1, 2).view(B, C, H, W)

        return out + residual