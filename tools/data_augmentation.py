import torch
import numpy as np
import random
from scipy import stats


class FCDataAugmentation:
    """
    功能性连接矩阵的数据增强类
    包含随机扰动和随机删除连接两种方法
    """
    def __init__(self, noise_level=0.1, drop_edge_prob=0.1):
        """
        初始化数据增强类
        Args:
            noise_level: 噪声水平，控制扰动的强度
            drop_edge_prob: 删除边的概率
        """
        self.noise_level = noise_level
        self.drop_edge_prob = drop_edge_prob

    def add_noise(self, matrix):
        """
        向连接矩阵添加随机扰动
        Args:
            matrix: 输入的功能性连接矩阵
        Returns:
            添加噪声后的矩阵
        """
        # 确保矩阵是对称的
        noise = np.random.normal(0, self.noise_level, matrix.shape)
        noise = (noise + noise.T) / 2  # 保持对称性
        
        # 添加噪声并保持对角线为1
        noisy_matrix = matrix + noise
        np.fill_diagonal(noisy_matrix, 1)
        
        # 确保矩阵值在[-1, 1]范围内
        noisy_matrix = np.clip(noisy_matrix, -1, 1)
        
        return noisy_matrix

    def drop_edges(self, matrix):
        """
        随机删除非关键连接
        Args:
            matrix: 输入的功能性连接矩阵
        Returns:
            删除边后的矩阵
        """
        # 创建掩码矩阵
        mask = np.random.random(matrix.shape) > self.drop_edge_prob
        
        # 保持对称性
        mask = mask & mask.T
        
        # 保持对角线为1
        np.fill_diagonal(mask, True)
        
        # 应用掩码
        dropped_matrix = matrix * mask
        
        # 重新归一化
        dropped_matrix = self._normalize_matrix(dropped_matrix)
        
        return dropped_matrix

    def _normalize_matrix(self, matrix):
        """
        重新归一化矩阵，确保值在[-1, 1]范围内
        """
        # 将矩阵值缩放到[-1, 1]范围
        matrix = 2 * (matrix - matrix.min()) / (matrix.max() - matrix.min()) - 1
        np.fill_diagonal(matrix, 1)
        return matrix

    def __call__(self, matrix):
        """
        应用数据增强
        Args:
            matrix: 输入的功能性连接矩阵
        Returns:
            增强后的矩阵
        """
        # 随机决定是否应用每种增强方法
        if random.random() < 0.5:
            matrix = self.add_noise(matrix)
        if random.random() < 0.5:
            matrix = self.drop_edges(matrix)
        
        return matrix


def test_augmentation():
    """
    测试数据增强效果
    """
    # 创建一个示例连接矩阵
    matrix = np.random.rand(200, 200)
    matrix = (matrix + matrix.T) / 2
    np.fill_diagonal(matrix, 1)
    
    # 创建增强器
    augmentor = FCDataAugmentation(noise_level=0.1, drop_edge_prob=0.1)
    
    # 测试噪声添加
    noisy_matrix = augmentor.add_noise(matrix)
    print("Noise addition test:")
    print(f"Original matrix range: [{matrix.min():.3f}, {matrix.max():.3f}]")
    print(f"Noisy matrix range: [{noisy_matrix.min():.3f}, {noisy_matrix.max():.3f}]")
    
    # 测试边删除
    dropped_matrix = augmentor.drop_edges(matrix)
    print("\nEdge dropping test:")
    print(f"Original matrix sparsity: {np.mean(matrix != 0):.3f}")
    print(f"Dropped matrix sparsity: {np.mean(dropped_matrix != 0):.3f}")


if __name__ == "__main__":
    test_augmentation() 