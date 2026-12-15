from src.model import common
# import common
import torch
import torch.nn as nn
import torch.nn.functional as F
# import scipy.io as sio
import os
import matplotlib.pyplot as plt
from src.model.NerSPNet import NerSPNet

def make_model(args, parent=False):
    return WaveletINR(args)

class WaveletINR(nn.Module):
    # def __init__(self, args, conv=common.default_conv):
    def __init__(self, conv=common.default_conv):
        super(WaveletINR, self).__init__()
        self.scale_idx = 0

        self.NerSPNet = NerSPNet(upscale=0, img_size=(64, 64), in_chans=1,  # 12
                                   window_size=8, img_range=1., depths=[6, 6, 6, 6],  # depths=[6, 6, 6, 6]
                                   embed_dim=180, num_heads=[6, 6, 6, 6], mlp_ratio=2,
                                   upsampler='')

    def _padding(self, x, scale):
        delta_H = 0
        delta_W = 0
        if x.shape[2] % scale != 0:
            delta_H = scale - x.shape[2] % scale
            x = F.pad(x, (0, 0, 0, delta_H), 'reflect')
        if x.shape[3] % scale != 0:
            delta_W = scale - x.shape[3] % scale
            x = F.pad(x, (0, delta_W, 0, 0), 'reflect')
        return x, delta_H, delta_W

    def _padding_2(self, x):
        _, _, H, W = x.shape
        delta = abs(H-W)
        if H < W:
            x = F.pad(x, (0, 0, 0, delta), 'reflect')
        elif H > W:
            x = F.pad(x, (0, delta, 0, 0), 'reflect')
        return x


    def forward(self, x):
        _, _, H, W = x.shape
        # Main experiment
        x = self.NerSPNet(x)

        return x