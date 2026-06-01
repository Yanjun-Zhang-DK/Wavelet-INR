import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, random_split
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
from src.model.waveletinr import EWT
from src import utility
#import logging


def sample_images(path, clear, noise, noise_img2clear_img, idx):
    r, c = 3, 8

    """single_width, single_height = 1.5, 3.0  # 单图尺寸
    fig_size = (c * single_width, r * single_height)
    """
    fig, axs = plt.subplots(r, c, figsize=(24, 9), squeeze=False)  # 关键参数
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


def calculate_nrmse(input_img, target_img):
    """
    计算归一化均方根误差 (nRMSE)

    参数:
        input_img (torch.Tensor): 输入图像
        target_img (torch.Tensor): 目标图像

    返回:
        float: nRMSE 值
    """
    # 确保输入是torch张量
    if not isinstance(input_img, torch.Tensor):
        input_img = torch.tensor(input_img, dtype=torch.float32)
    if not isinstance(target_img, torch.Tensor):
        target_img = torch.tensor(target_img, dtype=torch.float32)

    # 计算MSE
    mse = F.mse_loss(input_img, target_img)

    # 计算RMSE
    rmse = torch.sqrt(mse)

    # 计算像素值的范围用于归一化
    value_range = target_img.max() - target_img.min() + 1e-8

    # 避免除以零
    if value_range == 0:
        return float('inf')

    # 计算nRMSE
    nrmse = rmse / value_range

    return nrmse.item()


def calculate_pcc(input_img, target_img):
    """
    计算皮尔逊相关系数 (PCC)

    参数:
        input_img (torch.Tensor): 输入图像
        target_img (torch.Tensor): 目标图像

    返回:
        float: PCC 值
    """
    # 确保输入是torch张量
    if not isinstance(input_img, torch.Tensor):
        input_img = torch.tensor(input_img, dtype=torch.float32)
    if not isinstance(target_img, torch.Tensor):
        target_img = torch.tensor(target_img, dtype=torch.float32)

    # 展平图像
    input_flat = input_img.view(-1)
    target_flat = target_img.view(-1)

    # 计算均值
    input_mean = torch.mean(input_flat)
    target_mean = torch.mean(target_flat)

    # 计算协方差
    covariance = torch.mean((input_flat - input_mean) * (target_flat - target_mean))

    # 计算标准差
    input_std = torch.std(input_flat)
    target_std = torch.std(target_flat)

    # 避免除以零
    if input_std == 0 or target_std == 0:
        return 0.0

    # 计算PCC
    pcc = covariance / (input_std * target_std)

    return pcc.item()


def run_test_epr(model, dataloader, device, batch_size):
    """# 加载检查点
    checkpoint = torch.load("D:\Dr\pycharm\EWT-PyTorch-main\src\model_495.pth")

    # 打印检查点的所有参数名和形状
    print("==== Checkpoint Parameters ====")
    for name, param in checkpoint.items():
        print(f"{name}: {param.shape}")

    # 打印当前模型的参数名和形状
    print("\n==== Current Model Parameters ====")
    for name, param in model.state_dict().items():
        print(f"{name}: {param.shape}")"""

    # 加载状态字典
    state_dict = torch.load('D:/Dr/pycharm/NerSP/src/model_500.pth', map_location=device)#
    # model.load_state_dict(state_dict)

    # 移除键名中多余的"model."前缀
    new_state_dict = {k.replace('model.', ''): v for k, v in state_dict.items()}
    model.load_state_dict(new_state_dict) # 1.model.load_state_dict(new_state_dict) 2.model.load_state_dict(new_state_dict,strict=False)

    # 将模型移动到设备并设置为评估模式
    model.to(device)
    model.eval()

    print("Model loaded successfully:")
    print(model)

    all_outputs, all_targets = [], []
    loss = nn.L1Loss()

    path = "D:/Dr/pycharm/NerSP/src/model/EWT_500"
    idx = 1

    # 初始化存储变量
    batch_metrics = []  # 存储每个batch的指标
    val_loss = 0.0

    # 创建结果文件
    metrics_file = open(f"{path}/metrics_results.txt", "w")
    metrics_file.write("Batch Metrics and Overall Evaluation Results\n")
    metrics_file.write("=" * 50 + "\n\n")

    with torch.no_grad():
        for noisy_img, clear_img in dataloader:

            noisy_img, clear_img = noisy_img.to(device), clear_img.to(device)
            denoised_imgs = model(noisy_img)

            # 计算当前batch的loss
            current_loss = loss(denoised_imgs, clear_img).item()

            # 转移数据到CPU
            batch_outputs = denoised_imgs.detach().cpu()
            batch_targets = clear_img.detach().cpu()

            # 计算当前batch的指标
            batch_nrmse = calculate_nrmse(batch_outputs, batch_targets)
            batch_pcc = calculate_pcc(batch_outputs, batch_targets)

            # 保存当前batch指标
            batch_metrics.append({
                'batch_idx': idx,
                'loss': current_loss,
                'nrmse': batch_nrmse,
                'pcc': batch_pcc
            })

            # 写入batch指标到文件
            metrics_file.write(f"Batch {idx}:\n")
            metrics_file.write(f"  Loss: {current_loss:.6f}\n")
            metrics_file.write(f"  NRMSE: {batch_nrmse:.6f}\n")
            metrics_file.write(f"  PCC: {batch_pcc:.6f}\n")
            metrics_file.write("-" * 40 + "\n")

            val_loss += loss(denoised_imgs, clear_img).item()
            all_outputs.append(denoised_imgs.cpu())
            all_targets.append(clear_img.cpu())

            # 将张量转换为 NumPy 数组
            clear_img = clear_img.squeeze().cpu().numpy()
            noisy_img = noisy_img.squeeze().cpu().numpy()
            denoised_imgs = denoised_imgs.squeeze().cpu().numpy()

            sample_images(path, clear_img, noisy_img, denoised_imgs,idx)
            idx += 1

        all_outputs = torch.cat(all_outputs)

        ##################将 all_outputs 还原成 192×64×64  第四篇论文(耦合) ###################
        """# 移除通道维度（第1维）
        combined_3d = all_outputs.squeeze(1)  # 形状: (192, 64, 64)
        # 转换为 numpy 数组
        combined_numpy = combined_3d.numpy()
        # 保存为 .mat 文件
        scio.savemat('denoised_outputs.mat', {'denoised_data': combined_numpy})
        print(f"保存的数据形状: {combined_numpy.shape}")"""
        ####################################################################

        all_targets = torch.cat(all_targets)

        val_loss /= len(dataloader)
        overall_nrmse = calculate_nrmse(all_outputs, all_targets)
        overall_pcc = calculate_pcc(all_outputs, all_targets)

        # 写入整体指标到文件
        metrics_file.write("\nOverall Evaluation Results:\n")
        metrics_file.write("=" * 50 + "\n")
        metrics_file.write(f"Average Loss: {val_loss:.6f}\n")
        metrics_file.write(f"Overall NRMSE: {overall_nrmse:.6f}\n")
        metrics_file.write(f"Overall PCC: {overall_pcc:.6f}\n")

        # 关闭文件
        metrics_file.close()

        # 打印结果
        print("\n评估完成！结果已保存到 metrics_results.txt 文件")
        print(f"平均Loss: {val_loss:.4f}")
        print(f"整体NRMSE: {overall_nrmse:.4f}")
        print(f"整体PCC: {overall_pcc:.4f}")

class CustomDataset:
    def __init__(self, clear_images, noisy_images):
        self.clear_images = clear_images
        self.noisy_images = noisy_images

    def __len__(self):
        return self.clear_images.shape[0]

    def __getitem__(self, idx):
        # clear_img = self.clear_images[idx, :, :].reshape(1, 64, 64).astype(np.float32)  #3D 图片
        # noisy_img = self.noisy_images[idx, :, :].reshape(1, 64, 64).astype(np.float32)  #3D 图片
        clear_img = self.clear_images.reshape(1, 64, 64).astype(np.float32)
        noisy_img = self.noisy_images.reshape(1, 64, 64).astype(np.float32)

        return torch.tensor(clear_img), torch.tensor(noisy_img)


class UNet(nn.Module):
    def __init__(self):
        super(UNet, self).__init__()

        # Encoder
        self.enc1 = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU()
        )
        self.pool1 = nn.MaxPool2d(2)

        self.enc2 = nn.Sequential(
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU()
        )
        self.pool2 = nn.MaxPool2d(2)

        # Bottleneck
        self.bottleneck = nn.Sequential(
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU()
        )

        # Decoder
        self.upconv2 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec2 = nn.Sequential(
            nn.Conv2d(128, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU()
        )

        self.upconv1 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.dec1 = nn.Sequential(
            nn.Conv2d(64, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU()
        )

        self.final = nn.Conv2d(32, 1, 1)

    def forward(self, x):
        # Encoder
        enc1 = self.enc1(x)
        pool1 = self.pool1(enc1)

        enc2 = self.enc2(pool1)
        pool2 = self.pool2(enc2)

        # Bottleneck
        bottleneck = self.bottleneck(pool2)

        # Decoder
        up2 = self.upconv2(bottleneck)
        up2 = torch.cat([up2, enc2], dim=1)
        dec2 = self.dec2(up2)

        up1 = self.upconv1(dec2)
        up1 = torch.cat([up1, enc1], dim=1)
        dec1 = self.dec1(up1)

        return self.final(dec1)

def load_data(data, data2):

    images = data['image_clear']
    images_dirty = data2['image_dirty']

    # 将数据转换为PyTorch张量
    images = torch.tensor(images, dtype=torch.float32).unsqueeze(1)
    images_dirty = torch.tensor(images_dirty, dtype=torch.float32).unsqueeze(1)

    # 合并数据集
    dataset = TensorDataset(images_dirty, images)

    return dataset

    # 随机分割数据集为训练集、验证集和测试集
    # train_size = int(0.8 * len(dataset))
    # val_size = int(0.1 * len(dataset))
    # test_size = len(dataset) - train_size - val_size
    # train_dataset, val_dataset, test_dataset = random_split(dataset, [train_size, val_size, test_size])"""

model = EWT()
torch.set_grad_enabled(False)

timer_test = utility.timer()

### 第三篇论文：深度学习数据
# 加载数据
# test 有限角：D:/Dr/pycharm/RED-CNN/test/test_data_dirty.mat
# test 稀疏且有限：D:/Dr/pycharm/RED-CNN/test/test_data_sparse_dirty.mat
test_dataFile = 'D:/Dr/five/data/test/test_data_clear.mat'
test_data = scio.loadmat(test_dataFile)
test_dataFile2 = 'D:/Dr/five/data/test/test_data_dirty_10views.mat'
test_data2 = scio.loadmat(test_dataFile2)

###### 第四篇论文(耦合) 一个三维物体的切片：192x64x64 double  把一个三维物体的所有切片放进去测试
"""test_dataFile = 'D:/Dr/four/208/test_single_phantom/image_clean_Chicago.mat'
test_data = scio.loadmat(test_dataFile)
test_dataFile2 = 'D:/Dr/four/208/test_single_phantom/image_dirty_50views_Chicago.mat'
test_data2 = scio.loadmat(test_dataFile2)"""
######

test_dataset = load_data(test_data, test_data2)
loader_test = DataLoader(test_dataset, batch_size=8, shuffle=False, drop_last=True)


# 加载模型
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 运行测试
run_test_epr(model, loader_test, device=device, batch_size=8)