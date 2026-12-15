import torch
import math
import torch.nn as nn
import torch.nn.functional as F
from src.model.fe_block import make_edsr_baseline, make_coord, ComplexGaborLayer, PositionalEmbedding, MLP_P, MLP, hightfre, ImplicitDecoder
#from model.base_model import BaseModel, register_model

import torch
import math
import torch.nn as nn
import torch.nn.functional as F

from src.model.fe_block import (
    make_edsr_baseline,
    make_coord,
    ComplexGaborLayer,
    PositionalEmbedding,
    MLP_P,
    MLP,
    hightfre,
    ImplicitDecoder
)


class LocalExtractor(nn.Module):
    def __init__(self, channels, kernel_size=3):
        super(LocalExtractor, self).__init__()

        padding = kernel_size // 2

        self.dw_conv = nn.Conv2d(
            channels,
            channels,
            kernel_size=kernel_size,
            padding=padding,
            groups=channels,
            bias=False
        )

        self.pw_conv = nn.Conv2d(
            channels,
            channels,
            kernel_size=1,
            bias=True
        )

        self.act = nn.GELU()

    def forward(self, x):
        """
        x: [B, C, H, W]
        """

        residual = x

        x = self.dw_conv(x)
        x = self.act(x)
        x = self.pw_conv(x)

        x = x + residual

        return x


class MLP(nn.Module):

    def __init__(
        self,
        raw_dim,
        guide_dim,
        local_dim,
        coord_dim=2,
        hidden_dim=128,
        out_dim=1
    ):
        super(MLP, self).__init__()

        input_dim = (
            raw_dim
            + guide_dim
            + local_dim
            + coord_dim
        )

        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),

            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),

            nn.Linear(hidden_dim, out_dim)
        )

    def forward(
        self,
        raw_features,
        guide_features,
        local_features,
        coord
    ):

        x = torch.cat(
            [
                raw_features,
                guide_features,
                local_features,
                coord
            ],
            dim=-1
        )

        B, N, C = x.shape

        x = x.reshape(B * N, C)

        x = self.net(x)

        x = x.reshape(B, N, -1)

        return x


class NerSP(nn.Module):

    def __init__(
        self,
        hsi_dim=1,
        msi_dim=1,
        feat_dim=32,
        guide_dim=32,
        spa_edsr_num=8,
        spe_edsr_num=8,
        mlp_dim=[128, 64],
        NIR_dim=1,
        d_model=2,
        scale=1,
        patch_merge=False
    ):

        super(NerSP, self).__init__()

        self.feat_dim = feat_dim
        self.guide_dim = guide_dim
        self.mlp_dim = mlp_dim
        self.NIR_dim = NIR_dim
        self.d_model = d_model
        self.scale = scale

        self.guide_encoder = make_edsr_baseline(
            n_resblocks=spa_edsr_num,
            n_feats=self.guide_dim,
            n_colors=msi_dim
        )

        self.local = LocalExtractor(
            channels=self.guide_dim,
            kernel_size=3
        )

        self.pe = None

        self.net = MLP(
            raw_dim=hsi_dim,
            guide_dim=self.guide_dim,
            local_dim=self.guide_dim,
            coord_dim=2,
            hidden_dim=mlp_dim[0],
            out_dim=NIR_dim
        )


        self.patch_merge = patch_merge
        self.res_scale = nn.Parameter(torch.tensor(0.5))

    def forward_implem(
        self,
        noisy_img,
        guide
    ):

        B, C, H, W = noisy_img.shape

        guide_features = self.guide_encoder(
            guide
        )

        local_features = self.local(
            guide_features
        )

        coord = make_coord(
            [H, W]
        ).to(noisy_img.device)

        coord = coord.expand(
            B,
            H * W,
            2
        )

        raw_features = noisy_img.flatten(
            2
        ).permute(
            0, 2, 1
        )

        guide_features = guide_features.flatten(
            2
        ).permute(
            0, 2, 1
        )

        local_features = local_features.flatten(
            2
        ).permute(
            0, 2, 1
        )

        pred = self.net(
            raw_features,
            guide_features,
            local_features,
            coord
        )


        denoised = pred.permute(
            0, 2, 1
        ).view(
            B,
            -1,
            H,
            W
        )

        if noisy_img.shape[1] == denoised.shape[1]:

            denoised = denoised + self.res_scale * noisy_img


        return denoised


    def forward(
        self,
        xt,
        x_deep
    ):

        denoised = self.forward_implem(
            xt,
            x_deep
        )

        return denoised