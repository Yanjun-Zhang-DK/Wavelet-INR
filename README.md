# Wavelet-INR 

> **Wavelet feature guided implicit neural representation in fast electron paramagnetic resonance imaging**

---

## 📖 Overview

This repository is a implementation of the paper **"Wavelet-INR: Wavelet feature guided implicit neural representation in fast electron paramagnetic resonance imaging"**.

Electron paramagnetic resonance imaging (EPRI) can guide tumor-targeted radiotherapy through oxygen imaging. However, it is limited by the long scanning time. Sparse sampling and limited-angle sampling reduce scanning time, but they introduce artifacts and cause severe structural distortion. This work focuses on the reconstruction method. As a continuous representation framework, implicit neural representation (INR) encodes target signals as coordinate-based continuous functions. However, INR based on multilayer perceptron (MLP) networks suffers from inherent spectral bias issues. It prioritizes learning low-frequency components while failing to capture fine high-frequency image details. To address this issue, we propose to explicitly embed a wavelet domain prior into the INR framework to directly compensate for spectral bias at the feature level. Specifically, we present a novel Wavelet‑INR architecture, whose core innovation lies in integrating three complementary priors into the MLP: spatial coordinate as geometric prior for modeling pixel-wise relationships, image feature as spatial domain prior, and wavelet feature as frequency domain prior. In addition, we adopt a residual learning strategy. Instead of directly learning the absolute coordinate-to-value mapping, the network predicts the residual of the target image relative to the initial filtered back projection (FBP) image. We systematically evaluate our method on EPRI dataset with three sparse-limited-angle settings: 50, 30, and 10 views. Both quantitative and qualitative results consistently demonstrate that our method achieves superior reconstruction accuracy over comparison methods.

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

## 🏋️ Training

Run the following command to start training:

```bash
python main.py
```

---

## 🧪 Testing

Run the following command to test:

```bash
python test.py
```

---

## 📂 Dataset

We provide **clean** and **dirty** files for a test phantom:

| Type | File path |
| :---: | :--- |
| ✅ Clean | `src/data/clean_0.08.mat` |
| ✅ Dirty | `src/data/dirty_50_0.08.mat` |

> **Training dataset**：Data will be available on request.

---

## 🎯 Pre-trained weights

We provide pretrained weights trained on **50 views***, and you can directly run the test script to evaluate model performance.

| File | File path |
| :---: | :--- |
| 🧠 pretrained weights | `src/model/best_model.pth` |
| 🧪 test script | `src/model/test.py` |

---

## 🙏 Acknowledgments

This framework is built on the **EWT** method. We sincerely thank the authors of EWT for their outstanding work:

> J. Li, B. Cheng, Y. Chen, G. Gao, J. Shi, and T. Zeng, "EWT: Efficient Wavelet-Transformer for Single Image Denoising," *Neural Networks*, vol. 177, p. 106378, 2024. [[Paper]](https://doi.org/10.1016/j.neunet.2024.106378)

At the same time, this code uses the **EDSR** module. We sincerely thank the authors of EDSR for their contributions:

> B. Lim, S. Son, H. Kim, S. Nah, and K. Mu Lee, "Enhanced Deep Residual Networks for Single Image Super-Resolution," in *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition Workshops*, 2017, pp. 136–144. [[Paper]](https://arxiv.org/abs/1707.02921)
