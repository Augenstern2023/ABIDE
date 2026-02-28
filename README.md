# ABIDE Project: Autism Spectrum Disorder Classification and Functional Connectivity Analysis

## 项目简介

本项目实现了一种基于门控卷积网络（Gated Functional Connectivity Network, GFCNet）的自闭症谱系障碍（Autism Spectrum Disorder, ASD）分类方法，通过分析静息态功能磁共振成像（rs-fMRI）数据的功能连接矩阵，实现了准确且可解释的ASD分类。

## 技术栈

- Python 3.8+
- PyTorch 1.8.0+
- torchvision
- albumentations
- torchmetrics
- tensorboard
- numpy
- pandas

## 目录结构

```
.
├── net/                # 网络定义（GFCNet等模型）
├── src/                # 数据处理和工具脚本
├── tools/              # 数据集类和工具函数
├── dataset_toolbox/    # 数据处理脚本
├── log/                # 训练日志
├── processed_data/     # 处理后的数据
├── ABIDE.pdf           # 项目论文
├── data.ipynb          # 数据处理笔记本
├── performance_comparison_atlases_GFCNet.png  # 性能比较图
├── train_CustomNet.py  # 训练脚本
└── README.md           # 项目说明
```

## 安装方法

1. 克隆仓库

```bash
git clone https://github.com/Augenstern2023/ABIDE.git
cd ABIDE
```

2. 安装依赖

```bash
pip install -r requirements.txt
```

## 数据准备

### ABIDE数据集

本项目使用 Autism Brain Imaging Data Exchange I (ABIDE I) 数据集，包含来自17个研究站点的1,112名参与者的rs-fMRI数据，其中包括539名ASD患者和573名健康对照者。

数据集可从以下链接获取：
https://fcon1000.projects.nitrc.org/indi/abide/

### 数据预处理

1. 使用 Configurable Pipeline for the Analysis of Connectomes (CPAC) 对rs-fMRI数据进行预处理
2. 使用不同的脑图谱（AAL、CC200、CC400）提取ROI时间序列
3. 计算脑区之间的相关系数，构建功能连接矩阵
4. 对相关矩阵进行Fisher Z变换，近似正态分布

## 模型架构

GFCNet 包含以下关键组件：

1. **门控卷积模块**：动态过滤特征，增强模型对噪声的鲁棒性
2. **残差学习框架**：捕获浅层特征，减轻梯度退化
3. **迁移学习策略**：使用ImageNet预训练模型初始化权重，提高训练效率
4. **Grad-CAM可视化**：识别与ASD分类相关的关键脑区

## 训练与评估

### 训练模型

```bash
python train_CustomNet.py
```

### 评估模型

使用测试集评估模型性能，计算准确率、精确率、灵敏度和特异度等指标。

## 实验结果

在ABIDE数据集上的实验结果：

| 模型 | 准确率 | 精确率 | 灵敏度 | 特异度 |
|------|--------|--------|--------|--------|
| CNN | 0.580 | 0.573 | 0.863 | 0.247 |
| ResNet-18 | 0.602 | 0.705 | 0.453 | 0.778 |
| ResNet-34 | 0.631 | 0.653 | 0.674 | 0.580 |
| DenseNet-121 | 0.591 | 0.606 | 0.695 | 0.470 |
| DenseNet-161 | 0.636 | 0.624 | 0.821 | 0.420 |
| GFCNet | 0.735 | 0.734 | 0.873 | 0.531 |

GFCNet 在ABIDE数据集上实现了73.5%的准确率和87.3%的灵敏度，超过了主流CNN架构。

## 关键发现

1. **最优脑图谱**：Craddock 200 (CC200) 脑图谱提供了最佳的脑部分割方案，适合ASD诊断
2. **关键脑区**：模型成功识别了与ASD相关的关键脑区，包括内侧前额叶皮层（mPFC）、后扣带回皮层（PCC）和岛叶皮层
3. **功能连接异常**：ASD患者在默认模式网络（DMN）和社会认知相关网络中表现出异常的功能连接

## 引用

如果您使用本项目的代码或结果，请引用以下论文：

```
A Gated Convolutional Network for Autism Spectrum Disorder Classification and Functional Connectivity Analysis
Hua Zhou, Jianbin Zhong, Liwei Fan, and Yan Tang
School of Cyberspace Security, Software Engineering Institute of Guangzhou, Guangzhou, China
School of Electronic Information and Control Engineering, Software Engineering Institute of Guangzhou, Guangzhou, China
School of Computer Science and Engineering, Central South University, Changsha, China
```

## 许可证

本项目采用MIT许可证。详见LICENSE文件。
