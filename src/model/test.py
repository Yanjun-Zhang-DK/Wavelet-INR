import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, random_split, Subset
import numpy as np
import scipy.io as scio
import matplotlib.pyplot as plt
import os
import torchvision.utils as vutils
import matplotlib.pyplot as plt
import torch.nn.functional as F
from skimage.metrics import structural_similarity as compare_ssim
from skimage.metrics import mean_squared_error as compare_mse
from skimage.metrics import peak_signal_noise_ratio as compare_psnr
from math import sqrt
from src.model.waveletinr import WaveletINR
from src import utility
import logging


def sample_images(path, clear, noise, noise_img2clear_img, idx):
    r, c = 3, 8

    fig, axs = plt.subplots(r, c, figsize=(24, 9), squeeze=False)
    for i in range(c):
        # the first row: clear images
        axs[0, i].imshow(np.flipud(clear[i].squeeze()), vmin=0, vmax=0.0012, cmap=plt.cm.jet) # vmax=0.0012
        axs[0, i].axis('off')

        # the second row: noise images
        axs[1, i].imshow(np.flipud(noise[i].squeeze()), vmin=0, vmax=0.0012, cmap=plt.cm.jet)# vmax=0.0012
        axs[1, i].axis('off')

        # the third row: denoised images
        axs[2, i].imshow(np.flipud(noise_img2clear_img[i].squeeze()), vmin=0, vmax=0.0012, cmap=plt.cm.jet) # vmax=0.0012
        axs[2, i].axis('off')

    # Save the figure
    plt.tight_layout()
    plt.savefig(f"{path}/{idx}.png")
    plt.close()

def calculate_nrmse2(input_img, target_img):

    if not isinstance(input_img, torch.Tensor):
        input_img = torch.tensor(input_img, dtype=torch.float32)
    if not isinstance(target_img, torch.Tensor):
        target_img = torch.tensor(target_img, dtype=torch.float32)

    input_img = input_img.float()
    target_img = target_img.float()

    # sqrt(mean((input - target)^2)) —— RMSE
    mse = torch.mean((input_img - target_img) ** 2)
    rmse = torch.sqrt(mse)

    # sqrt(mean(target^2))
    target_rms = torch.sqrt(torch.mean(target_img ** 2))

    if target_rms.item() == 0:
        return float('inf')

    nrmse = rmse / target_rms

    return nrmse.item()

def calculate_pcc(input_img, target_img):

    if not isinstance(input_img, torch.Tensor):
        input_img = torch.tensor(input_img, dtype=torch.float32)
    if not isinstance(target_img, torch.Tensor):
        target_img = torch.tensor(target_img, dtype=torch.float32)

    input_flat = input_img.view(-1)
    target_flat = target_img.view(-1)

    input_mean = torch.mean(input_flat)
    target_mean = torch.mean(target_flat)

    covariance = torch.mean((input_flat - input_mean) * (target_flat - target_mean))

    input_std = torch.std(input_flat)
    target_std = torch.std(target_flat)

    if input_std == 0 or target_std == 0:
        return 0.0

    pcc = covariance / (input_std * target_std)

    return pcc.item()


def run_test_epr(model, dataloader, device, batch_size):

    state_dict = torch.load('D:\Dr\pycharm\Wavelet-INR\src\model/best_model.pth', map_location=device)#
    ###
    new_state_dict = {}
    for k, v in state_dict.items():
        nk = k

        # NerSP 内部改名
        nk = nk.replace("NerSP.local_context.", "NerSP.local.")
        nk = nk.replace("NerSP.imnet.", "NerSP.net.")

        if ".DFEB.FIEB." in nk:
            continue

        new_state_dict[nk] = v

    new_state_dict = {k.replace('model.', ''): v for k, v in new_state_dict.items()}
    ###

    #new_state_dict = {k.replace('model.', ''): v for k, v in state_dict.items()}
    model.load_state_dict(new_state_dict) # 1.model.load_state_dict(new_state_dict) 2.model.load_state_dict(new_state_dict,strict=False)

    model.to(device)
    model.eval()

    print("Model loaded successfully:")
    print(model)

    all_outputs, all_outputs2, all_targets = [], [], []
    loss = nn.L1Loss()

    path = 'model/output_500/'
    idx = 1

    batch_metrics = []
    val_loss = 0.0

    metrics_file = open(f"{path}/metrics_results.txt", "w")
    metrics_file.write("Batch Metrics and Overall Evaluation Results\n")
    metrics_file.write("=" * 50 + "\n\n")

    with torch.no_grad():
        for noisy_img, clear_img in dataloader:

            noisy_img, clear_img = noisy_img.to(device), clear_img.to(device)
            denoised_imgs = model(noisy_img)

            current_loss = loss(denoised_imgs, clear_img).item()

            batch_outputs = denoised_imgs.detach().cpu()
            batch_targets = clear_img.detach().cpu()

            batch_nrmse = calculate_nrmse2(batch_outputs, batch_targets)
            batch_pcc = calculate_pcc(batch_outputs, batch_targets)

            batch_metrics.append({
                'batch_idx': idx,
                'loss': current_loss,
                'nrmse': batch_nrmse,
                'pcc': batch_pcc,

            })

            metrics_file.write(f"Batch {idx}:\n")
            metrics_file.write(f"Loss: {current_loss:.6f}\n")
            metrics_file.write(f"NRMSE: {batch_nrmse:.6f}\n")
            metrics_file.write(f"PCC: {batch_pcc:.6f}\n")

            metrics_file.write("-" * 40 + "\n")

            val_loss += loss(denoised_imgs, clear_img).item()
            all_outputs.append(denoised_imgs.cpu())
            all_targets.append(clear_img.cpu())

            clear_img = clear_img.squeeze().cpu().numpy()
            noisy_img = noisy_img.squeeze().cpu().numpy()
            denoised_imgs = denoised_imgs.squeeze().cpu().numpy()

            sample_images(path, clear_img, noisy_img, denoised_imgs, idx)
            idx += 1

        all_outputs = torch.cat(all_outputs)

        all_targets = torch.cat(all_targets)

        data_range = 1

        val_loss /= len(dataloader)
        overall_nrmse = calculate_nrmse2(all_outputs, all_targets)
        overall_pcc = calculate_pcc(all_outputs, all_targets)

        vmax = 0.003  # 0.0030
        vmin = -0.0007 # -0.0007

        ssim_scores = []
        for i in range(all_outputs.shape[0]):
            pred_np = all_outputs[i].squeeze().numpy()
            target_np = all_targets[i].squeeze().numpy()

            pred_np = (pred_np - vmin) / (vmax - vmin)
            target_np = (target_np - vmin) / (vmax - vmin)

            score = compare_ssim(
                target_np, pred_np,
                data_range=data_range,
                gaussian_weights=True,
                sigma=1.5,
                use_sample_covariance=False
            )
            ssim_scores.append(score)
        s = np.mean(ssim_scores)

        psnr_scores = []
        for i in range(all_outputs.shape[0]):
            pred_np = all_outputs[i].squeeze().numpy()
            target_np = all_targets[i].squeeze().numpy()

            pred_np = (pred_np - vmin) / (vmax - vmin)
            target_np = (target_np - vmin) / (vmax - vmin)

            score = compare_psnr(
                target_np,  #
                pred_np,  #
                data_range=data_range
            )
            psnr_scores.append(score)
        p = np.mean(psnr_scores)

        print("PSNR (mean):", p)
        print("SSIM (mean):", s)

        metrics_file.write("\nEvaluation Results:\n")
        metrics_file.write("=" * 50 + "\n")
        metrics_file.write(f"Loss: {val_loss:.6f}\n")
        metrics_file.write(f"NRMSE: {overall_nrmse:.6f}\n")
        metrics_file.write(f"PCC: {overall_pcc:.6f}\n")
        metrics_file.write(f"PSNR: {p:.6f}\n")
        metrics_file.write(f"SSIM: {s:.6f}\n")

        metrics_file.close()
        # print
        print("\nEvaluation complete! Results have been saved to metrics_results.txt 文件")
        print(f"Loss: {val_loss:.4f}")
        print(f"NRMSE: {overall_nrmse:.4f}")
        print(f"PCC: {overall_pcc:.4f}")

class CustomDataset:
    def __init__(self, clear_images, noisy_images):
        self.clear_images = clear_images
        self.noisy_images = noisy_images

    def __len__(self):
        return self.clear_images.shape[0]

    def __getitem__(self, idx):
        clear_img = self.clear_images.reshape(1, 64, 64).astype(np.float32)
        noisy_img = self.noisy_images.reshape(1, 64, 64).astype(np.float32)

        return torch.tensor(clear_img), torch.tensor(noisy_img)

def load_data(data, data2):

    images = data['image_clear']
    images_dirty = data2['image_dirty']

    images = torch.tensor(images, dtype=torch.float32).unsqueeze(1)
    images_dirty = torch.tensor(images_dirty, dtype=torch.float32).unsqueeze(1)

    dataset = TensorDataset(images_dirty, images)

    return dataset


model = WaveletINR()
torch.set_grad_enabled(False)

timer_test = utility.timer()

test_dataFile = 'D:\Dr\pycharm\Wavelet-INR\src\data\clean_0.08.mat'
test_data = scio.loadmat(test_dataFile)
test_dataFile2 = 'D:\Dr\pycharm\Wavelet-INR\src\data\dirty_50_0.08.mat'
test_data2 = scio.loadmat(test_dataFile2)

test_dataset = load_data(test_data, test_data2)
loader_test = DataLoader(test_dataset, batch_size=8, shuffle=False, drop_last=False)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

run_test_epr(model, loader_test, device=device, batch_size=8)

