import os
import math
from decimal import Decimal

import utility

import torch
import torch.nn.utils as utils
import torch.nn.functional as F
from tqdm import tqdm
import matplotlib.pyplot as plt

import cv2
import numpy as np


# os.environ["CUDA_VISIBLE_DEVICES"] = "6, 7" # 不限制GPU可以直接删除这行代码

def calculate_nrmse(input_img, target_img):
    """
    Calculate the nRMSE
    Args:
        input_img
        target_img
    Return:
        nRMSE
    """
    if not isinstance(input_img, torch.Tensor):
        input_img = torch.tensor(input_img, dtype=torch.float32)
    if not isinstance(target_img, torch.Tensor):
        target_img = torch.tensor(target_img, dtype=torch.float32)

    # MSE
    mse = F.mse_loss(input_img, target_img)

    # RMSE
    rmse = torch.sqrt(mse)

    # Normalization
    value_range = target_img.max() - target_img.min() + 1e-8

    # Avoid division by zero
    if value_range == 0:
        return float('inf')

    nrmse = rmse / value_range

    return nrmse.item()


def calculate_pcc(input_img, target_img):
    """
     PCC

    Args:
        input_img
        target_img

    Returns:
        PCC
    """
    if not isinstance(input_img, torch.Tensor):
        input_img = torch.tensor(input_img, dtype=torch.float32)
    if not isinstance(target_img, torch.Tensor):
        target_img = torch.tensor(target_img, dtype=torch.float32)

    input_flat = input_img.view(-1)
    target_flat = target_img.view(-1)

    # Calculate the mean
    input_mean = torch.mean(input_flat)
    target_mean = torch.mean(target_flat)

    # Calculate the covariance
    covariance = torch.mean((input_flat - input_mean) * (target_flat - target_mean))

    # Calculate the standard deviation
    input_std = torch.std(input_flat)
    target_std = torch.std(target_flat)

    #
    if input_std == 0 or target_std == 0:
        return 0.0

    # PCC
    pcc = covariance / (input_std * target_std)

    return pcc.item()


class Trainer():
    def __init__(self, args, loader, my_model, my_loss, ckp):
        self.args = args
        self.scale = args.scale
        self.lr = args.lr

        self.ckp = ckp
        self.loader_train = loader.loader_train
        # self.loader_test = loader.loader_test
        self.loader_val = loader.loader_val

        self.model = my_model
        self.loss = my_loss
        self.optimizer = utility.make_optimizer(args, self.model)

        if self.args.load != '':
            self.optimizer.load(ckp.dir, epoch=len(ckp.log))

        self.error_last = 1e8

        self.dwt = utility.DWT()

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

    def sample_images(self, epoch, clear, noise, noise_img2clear_img, path):
        r, c = 3, 8

        fig, axs = plt.subplots(r, c, figsize=(24, 9), squeeze=False)
        for i in range(c):
            # the first row: clear images
            axs[0, i].imshow(clear[i].squeeze().cpu().numpy(), vmin=0, vmax=0.0012, cmap=plt.cm.jet)
            axs[0, i].axis('off')

            # the second row: noise images
            axs[1, i].imshow(noise[i].squeeze().cpu().numpy(), vmin=0, vmax=0.0012, cmap=plt.cm.jet)
            axs[1, i].axis('off')

            # the third row: denoised images
            axs[2, i].imshow(noise_img2clear_img[i].squeeze().cpu().numpy(), vmin=0, vmax=0.0012, cmap=plt.cm.jet)
            axs[2, i].axis('off')

        # Save the figure
        plt.tight_layout()
        plt.savefig(f"{path}/{epoch}.png")
        plt.close()

    def train(self):
        self.loss.step()
        epoch = self.optimizer.get_last_epoch() + 1

        if epoch <= 100:
            lr = 1e-4
        elif epoch <= 300:
            lr = 5e-5
        else:
            lr = 2.5e-5

        for param_group in self.optimizer.param_groups:
            param_group["lr"] = lr

        self.ckp.write_log(
            '[Epoch {}]\tLearning rate: {:.2e}'.format(epoch, Decimal(lr))
        )
        self.loss.start_log()
        self.model.train()

        # val
        best_val_loss = float('inf')
        path = 'model/output_500/'
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        timer_data, timer_model = utility.timer(), utility.timer()

        for batch, (lr, hr) in enumerate(self.loader_train):

            lr, hr = self.prepare(lr, hr)

            timer_data.hold()
            timer_model.tic()

            self.optimizer.zero_grad()
            sr = self.model(lr) # sr = self.model(lr, 0)

            loss = self.loss(sr, hr)
            loss.backward()

            if self.args.gclip > 0:
                utils.clip_grad_value_(
                    self.model.parameters(),
                    self.args.gclip
                )
            self.optimizer.step()

            timer_model.hold()

            if (batch + 1) % self.args.print_every == 0:
                self.ckp.write_log('[{}/{}]\t{}\t{:.1f}+{:.1f}s'.format(
                    (batch + 1) * self.args.batch_size,
                    len(self.loader_train.dataset),
                    self.loss.display_loss(batch),
                    timer_model.release(),
                    timer_data.release()))

            timer_data.tic()

        self.loss.end_log(len(self.loader_train))
        self.error_last = self.loss.log[-1, -1]
        self.optimizer.schedule()

        # evaluate
        if epoch % 5 == 0:
            self.model.eval()
            val_loss = 0.0
            all_outputs, all_targets = [], []

            with torch.no_grad():
                for data, target in self.loader_val:
                    data, target = data.to(device), target.to(device)
                    output = self.model(data)

                    val_loss += self.loss(output, target).item()
                    all_outputs.append(output.cpu())
                    all_targets.append(target.cpu())

                self.sample_images(epoch, target, data, output, path)
                torch.save(self.model.state_dict(), path + 'model_%d.pth' % epoch)
                #
                all_outputs = torch.cat(all_outputs)
                all_targets = torch.cat(all_targets)

                val_loss /= len(self.loader_val)
                nrmse = calculate_nrmse(all_outputs, all_targets)
                pcc = calculate_pcc(all_outputs, all_targets)

                self.ckp.write_log('[Epoch {}/{}]\tVal Loss: {:.6f}\tnRMSE: {:.6f}\tPCC: {:.6f}'.format(
                    epoch,
                    self.args.epochs,
                    val_loss,
                    nrmse,
                    pcc
                ))

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    torch.save(self.model.state_dict(), 'best_model.pth')

        self.model.train()


    def prepare(self, *args): #
        device = torch.device('cpu' if self.args.cpu else 'cuda')
        def _prepare(tensor):
            if self.args.precision == 'half': tensor = tensor.half()
            return tensor.to(device)

        return [_prepare(a) for a in args]

    def terminate(self):

        epoch = self.optimizer.get_last_epoch() + 1
        return epoch >= self.args.epochs

