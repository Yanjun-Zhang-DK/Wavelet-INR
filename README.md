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

Install the dependencies with:

```bash
pip install torch==2.0.1+cu117 numpy scikit-image==0.19.3 imageio matplotlib==3.6.3 tqdm timm==0.9.12


这是**第 2 段（Usage → Dataset）**：

```markdown
---

## 🚀 Usage

### Train

运行 `main.py`

```bash
python main.py


这是**第 3 段（Pretrained Weights → 结尾）**：

```markdown
---

## 🏋️ Pretrained Weights

我们提供了在 **50 views*** 的预训练权重，你可以运行 test 文件，来测试模型的性能。

| Item | Path |
| :--- | :--- |
| **预训练权重地址** | `\src\model\best_model.pth` |
| **test 地址** | `\src\model\test.py` |

---

## 📁 Repository Structure

