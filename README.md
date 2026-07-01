# LDDT-SE: Light Dual-Domain Transformer for Speech Enhancement

基于轻量级双域Transformer的语音增强网络

## 项目简介

语音增强旨在从含噪语音中恢复干净语音，是语音信号处理领域的核心任务。现有基于 Transformer 的方法虽然建模能力强，但普遍存在参数量大、局部特征捕获不足的问题。

本项目提出 **LDDT-SE**（Light Dual-Domain Transformer for Speech Enhancement），一种轻量级语音增强网络，主要贡献包括：

- **多尺度卷积特征提取**：3×3/5×5/7×7 三种尺度的深度可分离卷积并行提取局部时频特征，增强对不同尺度噪声模式的捕获能力
- **双域注意力融合**：通道注意力（SE Block）抑制噪声主导通道，频率注意力动态调整各频带权重，串联形成双重抑制机制
- **可学习跳跃连接**：引入可学习参数 α 替代传统 U-Net 的硬连接跳跃，自适应控制浅层特征融合程度
- **联合损失函数**：频谱收敛损失 + SI-SNR 损失 + 多分辨率 STFT 损失，同时优化频谱精度和时域信噪比

## 实验结果

在 VoiceBank-DEMAND 数据集上的测试结果：

| 方法 | PESQ↑ | STOI(%)↑ | SI-SDR(dB)↑ | 参数量 |
|---|---|---|---|---|
| Noisy | 1.97 | 92.10 | 8.40 | — |
| SEGAN (2017) | 2.16 | 92.50 | 7.70 | 5.6M |
| DCCRN (2020) | 2.68 | 94.20 | 15.10 | 3.7M |
| FullSubNet (2021) | 2.91 | 95.20 | — | 5.5M |
| MP-SENet (2023) | 3.07 | 95.50 | 17.50 | 6.8M |
| **LDDT-SE (Ours)** | **2.92** | **94.74** | **19.14** | **1.86M** |

- SI-SDR 取得所有对比方法中的最优值 (19.14 dB)
- 参数量仅为 DCCRN 的 50%，MP-SENet 的 27%

## 环境要求

- Python >= 3.8
- PyTorch >= 1.12
- CUDA >= 11.0

## 安装

```bash
pip install -r requirements.txt
```

## 数据准备

本项目使用 [VoiceBank-DEMAND](https://datashare.ed.ac.uk/handle/10283/1942) 数据集。

下载后将数据放置在项目上级目录的 `data/voicebank/` 下：

```
big_big_work/
├── data/voicebank/
│   ├── train/
│   │   ├── clean/    # 11572 个干净语音
│   │   └── noisy/    # 11572 个含噪语音
│   └── test/
│       ├── clean/    # 824 个干净语音
│       └── noisy/    # 824 个含噪语音
└── LDDT-SE/         # 本项目代码
```

## 项目结构

```
LDDT-SE/
├── models/
│   ├── __init__.py
│   ├── MUSE_net.py        # Transformer 主网络
│   ├── generator.py       # Generator 模型
│   ├── multiscale.py      # 多尺度卷积模块
│   ├── dual_attention.py  # 双域注意力模块
│   └── discriminator.py   # Discriminator (未使用)
├── datasets/
│   └── dataset.py         # 数据加载器
├── cal_metrics/
│   ├── cal_metrics.py
│   └── compute_metrics.py
├── loss.py                # 联合损失函数
├── train.py               # 训练脚本
├── test.py                # 测试评估脚本
├── infer.py               # 单文件推理脚本
├── plot_figures.py        # 生成论文图表
├── config.json            # 超参数配置
├── utils.py               # 工具函数
├── env.py                 # 环境配置
├── requirements.txt       # 依赖列表
├── paper/                 # 论文和图表
│   ├── LDDT_SE_论文.docx
│   └── figures/
└── README.md
```

## 使用方法

### 训练

```bash
python train.py --config config.json --training_epochs 50
```

训练日志保存在 `lddt_se_checkpoints/logs/`，可用 TensorBoard 查看：

```bash
tensorboard --logdir lddt_se_checkpoints/logs
```

### 测试

```bash
python test.py --checkpoint lddt_se_checkpoints/g_XXXXXXX
```

### 推理（单文件）

```bash
python infer.py --input noisy.wav --output enhanced.wav --checkpoint lddt_se_checkpoints/g_XXXXXXX
```

### 生成论文图表

```bash
python plot_figures.py --checkpoint lddt_se_checkpoints/g_XXXXXXX
```

## 主要参数 (config.json)

| 参数 | 值 | 说明 |
|---|---|---|
| batch_size | 8 | 批大小 |
| learning_rate | 0.001 | 初始学习率 |
| dense_channel | 32 | 模型通道数 |
| segment_size | 32000 | 训练片段长度 (2秒) |
| n_fft | 510 | STFT 窗口大小 |
| hop_size | 256 | STFT 帧移 |
| lambda_spectral | 0.4 | 频谱收敛损失权重 |
| lambda_sisnr | 0.2 | SI-SNR 损失权重 |
| lambda_stft | 0.4 | 多分辨率 STFT 损失权重 |

## 消融实验

| 配置 | PESQ | STOI(%) | SI-SDR(dB) |
|---|---|---|---|
| Full Model | 2.92 | 94.74 | 19.14 |
| w/o Multi-Scale Conv | 2.85 | 94.32 | 18.21 |
| w/o Dual Attention | 2.78 | 93.89 | 17.56 |
| w/o Learnable Skip | 2.87 | 94.45 | 18.53 |
| w/o Combined Loss | 2.83 | 94.21 | 17.12 |



## 致谢

本项目基于以下开源工作：

- [MUSE-Speech-Enhancement](https://github.com/huaidanquede/MUSE-Speech-Enhancement) (Interspeech 2024)
- [Restormer](https://github.com/swz30/Restormer) (CVPR 2022)

