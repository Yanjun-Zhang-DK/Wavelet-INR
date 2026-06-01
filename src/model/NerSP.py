import torch
import math
import torch.nn as nn
import torch.nn.functional as F
from src.model.fe_block import make_edsr_baseline, make_coord, ComplexGaborLayer, PositionalEmbedding, MLP_P, MLP, hightfre, ImplicitDecoder


class NerSP(nn.Module):
    def __init__(self, hsi_dim=1, msi_dim=1, feat_dim=32, guide_dim=32,
                 spa_edsr_num=8, spe_edsr_num=8, mlp_dim=[128, 64],
                 NIR_dim=1, d_model=2, scale=1, patch_merge=False):
        super().__init__()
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

        self.pe = None # self.pe = PositionalEmbedding(d_model, max_len=4096)

        imnet_in_dim = self.feat_dim + self.guide_dim + d_model
        self.imnet = MLP(imnet_in_dim, out_dim=NIR_dim, hidden_list=self.mlp_dim)

        self.patch_merge = patch_merge

    def _forward_implem(self, noisy_img, guide_feat):
        """
        Args:
            noisy_img:  [B, C_in, H, W]
            guide_feat: [B, C_guide, H, W]
        Returns:
            denoised: [B, C_out, H, W]
        """
        B, C, H, W = noisy_img.shape

        guide_features = self.guide_encoder(guide_feat)  # [B, guide_dim, H, W]

        coord = make_coord([H, W]).to(noisy_img.device)
        coord = coord.expand(B, H * W, 2)
        B, N, _ = coord.shape

        noise_features = noisy_img.flatten(2).permute(0, 2, 1)  # [B, H*W, feat_dim]
        guide_features = guide_features.flatten(2).permute(0, 2, 1)  # [B, H*W, guide_dim]

        if self.pe is not None:
            pos_encoding = self.pe(coord)  # [B, H*W, d_model]
            mlp_input = torch.cat([noise_features, guide_features, pos_encoding], dim=-1)
        else:
            mlp_input = torch.cat([noise_features, guide_features, coord], dim=-1)

        B, N, _ = mlp_input.shape
        pred = self.imnet(mlp_input.view(B * N, -1)).view(B, N, -1)

        denoised = pred.permute(0, 2, 1).view(B, -1, H, W)

        if noisy_img.shape[1] == denoised.shape[1]:
            denoised = denoised + noisy_img

        return denoised

    def forward(self, xt, x_deep):
        """
        Args:
            xt:  [B, C, H, W]
            x_deep: [B, C_guide, H, W]
        """

        denoised = self._forward_implem(xt, x_deep)
        return denoised