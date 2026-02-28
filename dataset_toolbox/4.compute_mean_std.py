# coding: utf-8
import os
import cv2
import numpy as np

"""
    随机挑选CNum张图片，进行按通道计算均值mean和标准差std
    先将像素从0～255归一化至 0-1 再计算
"""

BASE_DIR = os.path.dirname(os.path.abspath(__file__))  # 基础路径

folder_path = os.path.join('..', 'dataset', 'ABIDEII-4S', 'train')
# 定义均值和方差
total_mean = 0.0
total_var = 0.0
num_images = 0

# 遍历文件夹中的所有图片
for image_file in os.listdir(folder_path):
    image_path = os.path.join(folder_path, image_file)
    # 读取图片
    image = cv2.imread(image_path, cv2.IMREAD_COLOR)
    # 转换为浮点型数据
    image = image.astype(np.float32) / 255.0
    # 计算均值和方差
    mean = np.mean(image, axis=(0, 1))
    var = np.var(image, axis=(0, 1))
    # 累加均值和方差
    total_mean += mean
    total_var += var
    num_images += 1

# 计算平均值
avg_mean = total_mean / num_images
avg_std = np.sqrt(total_var / num_images)

print('均值:', avg_mean)
print('标准差:', avg_std)

# V1数据集结果
# 均值: [0.71254545 0.5873999  0.25357783]
# 标准差: [0.05730477 0.17414872 0.17775692]

# V2数据集结果
# 均值: [0.717044   0.60302377 0.26211783]
# 标准差: [0.05540495 0.17206946 0.18077734]

# ABIDEII-FisherZ数据集结果
# 均值: [0.7133571  0.73754334 0.5390207 ]
# 标准差: [0.10032479 0.2270109  0.3069458 ]