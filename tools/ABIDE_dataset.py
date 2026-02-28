# -*- coding: utf-8 -*-
import os
import numpy as np
from torch.utils.data import Dataset
import pandas as pd
import re
import torch
from .data_augmentation import FCDataAugmentation


class ABIDEDataset(Dataset):  # ABIDE数据集
    def __init__(self, data_dir, label_dir, mode='train', use_augmentation=False):
        assert (os.path.exists(data_dir)), f"data_dir:{data_dir} 不存在！"
        assert (os.path.exists(label_dir)), f"label_file:{label_dir} 不存在！"

        self.data_dir = data_dir
        self.label_dir = label_dir
        self.mode = mode
        self.img_info = self._get_img_info()

        # 数据增强设置
        self.use_augmentation = use_augmentation and mode == 'train'
        if self.use_augmentation:
            self.augmentor = FCDataAugmentation(
                noise_level=0.1, drop_edge_prob=0.1)

    def __getitem__(self, index):
        npy_path, label = self.img_info[index]

        # 读取.npy文件
        matrix = np.load(npy_path)

        # 应用数据增强（仅在训练模式下）
        if self.use_augmentation:
            matrix = self.augmentor(matrix)

        # 将numpy数组转换为tensor
        matrix = torch.from_numpy(matrix).float()

        # 添加通道维度 (H, W) -> (1, H, W)
        matrix = matrix.unsqueeze(0)

        return matrix, label - 1  # 假设DX_GROUP值为1和2，将其转换为0和1

    def __len__(self):
        if len(self.img_info) == 0:
            raise Exception("未获取任何.npy文件路径，请检查dataset及文件路径！")
        return len(self.img_info)

    def _get_img_info(self):
        """
        获取.npy文件路径和对应的标签
        :return: 包含文件路径和标签的列表
        """
        # 加载标签数据
        labels = pd.read_csv(self.label_dir)
        img_info = []

        # 确定数据集的目录
        dataset_dir = os.path.join(self.data_dir, self.mode)

        # 遍历目录中的所有.npy文件
        for file in os.listdir(dataset_dir):
            if file.endswith(".npy"):
                # 修改正则表达式，提取文件名前缀（站点）和数字ID
                pattern = r"^(\w+)_(\d+)_rois_cc400_fc.npy$"
                match = re.search(pattern, file)
                if match:
                    site = match.group(1)
                    num_id = match.group(2)
                    # 构造与标签CSV中FILE_ID一致的格式
                    file_id = f"{site}_{num_id}"
                    # 在labels中查找对应的FILE_ID
                    label_row = labels[labels['FILE_ID'] == file_id]
                    if not label_row.empty:
                        npy_path = os.path.join(dataset_dir, file)
                        dx_group = label_row['DX_GROUP'].iloc[0]
                        img_info.append((npy_path, dx_group))
                    else:
                        print(f"警告：未找到文件ID {file_id} (文件: {file}) 对应的标签。")
                else:
                    print(f"警告：文件名 {file} 不符合预期格式。")

        return img_info
