import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint
from timm.models.layers import DropPath, to_2tuple, trunc_normal_
import matplotlib.pyplot as plt
import torchvision.utils as vutils

from .WaveletFrequencyFilter import WaveletFrequencyFilter

from .NerSP import NerSP

class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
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

class ResBlock(nn.Module):
    def __init__(
        self, n_feats, kernel_size,
        bias=True, bn=False, act=nn.ReLU(inplace=False), res_scale=1): # res_scale=0.1

        super(ResBlock, self).__init__()
        m = []
        for i in range(2):
            m.append(nn.Conv2d(n_feats, n_feats, kernel_size, padding=1, bias=bias))
            if bn:
                m.append(nn.BatchNorm2d(n_feats))
            if i == 0:
                m.append(act)

        self.body = nn.Sequential(*m)
        self.res_scale = res_scale

    def forward(self, x):
        res = self.body(x).mul(self.res_scale)
        res += x

        return res

class DoubleBranchBlock(nn.Module):

    def __init__(self, dim, img_resolution, depth, num_heads, window_size,
                 mlp_ratio=4., qkv_bias=True, qk_scale=None, drop=0., attn_drop=0.,
                 drop_path=0., norm_layer=nn.LayerNorm, use_checkpoint=False):

        super().__init__()
        self.dim = dim
        self.input_resolution = img_resolution
        self.depth = depth
        self.use_checkpoint = use_checkpoint

        SIEB = []
        SIEB.append(ResBlock(dim, 3))

        self.SIEB = nn.Sequential(*SIEB)

        self.WaveletFrequencyFilter = WaveletFrequencyFilter(channels=180)

        self.conv_first = nn.Conv2d(1, 180, 3, 1, 1)

    def forward(self, xt, x, x_size):
        H, W = x_size
        B, _, C = x.shape

        x_ = self.SIEB(x.transpose(1, 2).reshape(B, C, H, W)) # CNN

        x_wave = self.WaveletFrequencyFilter(x.transpose(1, 2).reshape(B, C, H, W)) #(16, 180, 64, 64)

        x_cat = torch.cat((x_, x_wave), dim=1)

        return x_cat

    # def extra_repr(self) -> str:
    #     return f"dim={self.dim}, input_resolution={self.input_resolution}, depth={self.depth}"

class DoublebranchFeatureExtractionBlock(nn.Module):

    def __init__(self, dim, img_resolution, depth, num_heads, window_size,
                 mlp_ratio=4., qkv_bias=True, qk_scale=None, drop=0., attn_drop=0.,
                 drop_path=0., norm_layer=nn.LayerNorm, downsample=None, use_checkpoint=False,
                 img_size=224, patch_size=4, resi_connection='1conv'):
        super(DoublebranchFeatureExtractionBlock, self).__init__()

        self.dim = 192
        self.input_resolution = img_resolution

        self.DFEB = DoubleBranchBlock(dim=dim,
                                         img_resolution=img_resolution,
                                         depth=depth,
                                         num_heads=num_heads,
                                         window_size=window_size,
                                         mlp_ratio=mlp_ratio,
                                         qkv_bias=qkv_bias, qk_scale=qk_scale,
                                         drop=drop, attn_drop=attn_drop,
                                         drop_path=drop_path,
                                         norm_layer=norm_layer,
                                         # downsample=downsample,
                                         use_checkpoint=use_checkpoint)

        if resi_connection == '1conv':
            self.conv = nn.Conv2d(dim*2, dim, 3, 1, 1) # self.conv = nn.Conv2d(dim*2, dim, 3, 1, 1)

        self.token_embed = PatchEmbed(
            img_size=img_size, patch_size=patch_size, in_chans=0, embed_dim=dim,
            norm_layer=None)

        self.token_unembed = PatchUnEmbed(
            img_size=img_size, patch_size=patch_size, in_chans=0, embed_dim=dim,
            norm_layer=None)

    def forward(self, xt, x, x_size):
        x_token = self.DFEB(xt, x, x_size)
        # x = self.token_unembed(x_token, x_size)
        x = self.conv(x_token)  # (16,180,64,64)

        x_token = self.token_embed(x)  # (16,4096,180)

        return x_token



class PatchEmbed(nn.Module):

    def __init__(self, img_size=224, patch_size=4, in_chans=3, embed_dim=96, norm_layer=None):
        super().__init__()
        img_size = to_2tuple(img_size)
        self.img_size = img_size

        self.in_chans = in_chans
        self.embed_dim = embed_dim

        if norm_layer is not None:
            self.norm = norm_layer(embed_dim)
        else:
            self.norm = None

    def forward(self, x):
        x = x.flatten(2).transpose(1, 2)  # B Ph*Pw C
        if self.norm is not None:
            x = self.norm(x)
        return x



class PatchUnEmbed(nn.Module):

    def __init__(self, img_size=224, patch_size=4, in_chans=3, embed_dim=96, norm_layer=None):
        super().__init__()
        img_size = to_2tuple(img_size)
        self.img_size = img_size

        self.in_chans = in_chans
        self.embed_dim = embed_dim

    def forward(self, x, x_size):
        B, HW, C = x.shape
        x = x.transpose(1, 2).view(B, -1, x_size[0], x_size[1])  # B Ph*Pw C
        return x


class NerSPNet(nn.Module):

    def __init__(self, img_size=64, patch_size=1, in_chans=3,
                 embed_dim=96, depths=[6, 6, 6, 6], num_heads=[6, 6, 6, 6],
                 window_size=4, mlp_ratio=4., qkv_bias=True, qk_scale=None,
                 drop_rate=0., attn_drop_rate=0., drop_path_rate=0.1,
                 norm_layer=nn.LayerNorm, ape=False, patch_norm=True,
                 use_checkpoint=False, upscale=2, img_range=1., upsampler='', resi_connection='1conv',
                 **kwargs):
        super(NerSPNet, self).__init__()
        num_in_ch = in_chans
        num_out_ch = in_chans
        self.img_range = img_range

        self.upscale = upscale
        self.upsampler = upsampler
        self.window_size = window_size

        self.conv_first = nn.Conv2d(num_in_ch, embed_dim, 3, 1, 1)

        self.num_layers = len(depths)
        self.embed_dim = embed_dim
        self.patch_norm = patch_norm
        self.num_features = embed_dim
        self.mlp_ratio = mlp_ratio

        # split image into non-overlapping patches
        self.patch_embed = PatchEmbed(
            img_size=img_size, patch_size=patch_size, in_chans=embed_dim, embed_dim=embed_dim,
            norm_layer=norm_layer if self.patch_norm else None)
        # num_patches = self.patch_embed.num_patches
        self.img_resolution = self.patch_embed.img_size
        img_resolution = self.patch_embed.img_size

        # merge non-overlapping patches into image
        self.patch_unembed = PatchUnEmbed(
            img_size=img_size, patch_size=patch_size, in_chans=embed_dim, embed_dim=embed_dim,
            norm_layer=norm_layer if self.patch_norm else None)

        self.pos_drop = nn.Dropout(p=drop_rate)

        # stochastic depth
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]  # stochastic depth decay rule

        # build Residual Swin Transformer blocks (RSTB)
        self.layers = nn.ModuleList()
        for i_layer in range(self.num_layers):
            layer = DoublebranchFeatureExtractionBlock(
                         dim=embed_dim,
                         img_resolution=(img_resolution[0],
                                           img_resolution[1]),
                         depth=depths[i_layer],
                         num_heads=num_heads[i_layer],
                         window_size=window_size,
                         mlp_ratio=self.mlp_ratio,
                         qkv_bias=qkv_bias, qk_scale=qk_scale,
                         drop=drop_rate, attn_drop=attn_drop_rate,
                         drop_path=dpr[sum(depths[:i_layer]):sum(depths[:i_layer + 1])],  # no impact on SR results
                         norm_layer=norm_layer,
                         downsample=None,
                         use_checkpoint=use_checkpoint,
                         img_size=img_size,
                         patch_size=patch_size,
                         resi_connection=resi_connection

                         )
            self.layers.append(layer)
        self.norm = norm_layer(self.num_features)

        # build the last conv layer in deep feature extraction
        if resi_connection == '1conv':
            self.conv_after_body = ResBlock(embed_dim, 3)

        self.conv_last = nn.Conv2d(embed_dim, num_out_ch, 3, 1, 1)
        # self.last = nn.Conv2d(3, 1, 3, 1, 1) ##
        self.apply(self._init_weights)

        self.NerSP = NerSP(hsi_dim=1, msi_dim=1, feat_dim=1, guide_dim=32, spa_edsr_num=8, spe_edsr_num=8,
                                 mlp_dim=[128, 64], NIR_dim=1, d_model=2,
                                 scale=1, patch_merge=False)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    @torch.jit.ignore
    def no_weight_decay(self):
        return {'absolute_pos_embed'}

    @torch.jit.ignore
    def no_weight_decay_keywords(self):
        return {'relative_position_bias_table'}

    def check_image_size(self, x):
        _, _, h, w = x.size()
        mod_pad_h = (self.window_size - h % self.window_size) % self.window_size
        mod_pad_w = (self.window_size - w % self.window_size) % self.window_size
        x = F.pad(x, (0, mod_pad_w, 0, mod_pad_h), 'reflect')
        return x

    def forward_features(self, xt, x):
        x_size = (x.shape[2], x.shape[3])
        x = self.patch_embed(x)

        x = self.pos_drop(x)
        res = 0.
        for layer in self.layers:
            x = layer(xt, x, x_size)
            res += x
        x = self.norm(x+res)  # B L C
        x = self.patch_unembed(x, x_size)

        return x

    def forward(self, x):
        H, W = x.shape[2:]

        xt = x
        x_first = self.conv_first(x)

        # Extracting deep features
        deep_features = self.forward_features(xt, x_first)  # (B, C, H, W)

        processed_features = self.conv_after_body(deep_features)  # (B, C, H, W) #

        res = processed_features + x_first  # (B, C, H, W)

        x_deep = x + self.conv_last(res)

        x_INR = self.NerSP(xt, x_deep)

        return x_INR  # return x


