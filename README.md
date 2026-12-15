# Wavelet-INR 🌀

> **Wavelet feature guided implicit neural representation in fast electron paramagnetic resonance imaging**

[![Python](https://img.shields.io/badge/Python-3.8-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0.1%2Bcu117-ee4c2c.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](#)

---

## 📖 Overview

This repository is a implementation of the paper **"Wavelet-INR: Wavelet feature guided implicit neural representation in fast electron paramagnetic resonance imaging"**.

Electron paramagnetic resonance imaging (EPRI) can guide tumor-targeted radiotherapy through oxygen imaging. However, it is limited by the long scanning time. Sparse sampling and limited-angle sampling reduce scanning time, but they introduce artifacts and cause severe structural distortion. This work focuses on the reconstruction method. As a continuous representation framework, implicit neural representation (INR) encodes target signals as coordinate-based continuous functions. However, INR based on multilayer perceptron (MLP) networks suffers from inherent spectral bias issues. It prioritizes learning low-frequency components while failing to capture fine high-frequency image details. To address this issue, we propose to explicitly embed a wavelet domain prior into the INR framework to directly compensate for spectral bias at the feature level. Specifically, we present a novel Wavelet‑INR architecture, whose core innovation lies in integrating three complementary priors into the MLP: spatial coordinate as geometric prior for modeling pixel-wise relationships, image feature as spatial domain prior, and wavelet feature as frequency domain prior. In addition, we adopt a residual learning strategy. Instead of directly learning the absolute coordinate-to-value mapping, the network predicts the residual of the target image relative to the initial filtered back projection (FBP) image. We systematically evaluate our method on EPRI dataset with three sparse-limited-angle settings: 50, 30, and 10 views. Both quantitative and qualitative results consistently demonstrate that our method achieves superior reconstruction accuracy over comparison methods.

### ✨ Key Highlights

- 🧠 **Novel Wavelet‑INR architecture** — integrates three complementary priors into the MLP:
  - **Spatial coordinate** as *geometric prior* for modeling pixel-wise relationships
  - **Image feature** as *spatial domain prior*
  - **Wavelet feature** as *frequency domain prior*
- 🔁 **Residual learning strategy** — instead of directly learning the absolute coordinate-to-value mapping, the network predicts the residual of the target image relative to the initial filtered back projection (FBP) image
- 📊 **Systematic evaluation** on the EPRI dataset with three sparse-limited-angle settings: **50, 30, and 10 views** — both quantitative and qualitative results consistently demonstrate superior reconstruction accuracy over comparison methods

---

## 📦 Dependencies

| Package | Version |
| :--- | :--- |
| Python | 3.8 |
| PyTorch | 2.0.1 + CUDA 11.7 |
| numpy | — |
| scikit-image | 0.19.3 |
| imageio | — |
| matplotlib | 3.6.3 |
| tqdm | — |
| timm | 0.9.12 |


---

## 🏋️ 训练

运行以下命令开始训练：

```bash
python main.py
```

---

## 🧪 测试

运行以下命令进行测试：

```bash
python test.py
```

---

## 📂 数据集

我们提供了测试模体的 **clean** 和 **dirty** 文件：

| 类型 | 文件地址 |
| :---: | :--- |
| ✅ Clean | `src/data/clean_0.08.mat` |
| ❌ Dirty | `src/data/dirty_50_0.08.mat` |

> **训练数据集**：Data will be available on request.

---

## 🎯 预训练权重

我们提供了在 **50 views*** 下训练的预训练权重，你可以直接运行测试脚本评估模型性能。

| 项目 | 地址 |
| :---: | :--- |
| 🧠 预训练权重 | `src/model/best_model.pth` |
| 🧪 测试脚本 | `src/model/test.py` |

---

## 📝 备注

- 请确保数据集路径与代码中的路径一致。
- 如有任何问题，欢迎提交 Issue 或联系作者。
