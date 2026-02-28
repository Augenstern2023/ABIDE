# -*- coding: utf-8 -*-
"""
# @file name  : common_tools.py
# @brief      : 通用函数
"""
import numpy as np
import torchvision
from PIL import Image

from net.CNN import cnn_ff
from net.ResNet import resnet18, resnet34
from net.VGGNet import vgg11_bn, vgg13_bn, vgg16_bn
from net.DenseNet import get_densenet
# from net.GCNet import get_gcn_model
# from net.mobilenets import mobilenet
# from net.Baseline import Baseline
from net.FCNet import fcnet18, fcnet34
from net.FCNet_attention import fcnet18_attention
# from net.FCNet_ln import fcnet18_ln
# from net.FCNet_gated import fcnet18_gated, fcnet34_gated
from net.FCNet_transfer import fcnet_transfer

import torch
import os
import logging
import sys
import torchmetrics
import pandas as pd
import torchvision.models as models
import torch.nn as nn
from torchinfo import summary


def get_net(device, vis_model=False, path_state_dict=None):
    """
    创建模型，加载参数
    :param device: 运算设备
    :param vis_model: 是否打印模型结构
    :param path_state_dict:
    :return: 预训练模型
    """
    # 普通CNN网络
    # model = cnn_ff(in_channels=1, num_classes=2)  # 创建模型结构

    # ResNet模型选项
    # model = resnet18(num_classes=2)  # ResNet-18
    model = resnet34(num_classes=2)  # ResNet-34

    # model = fcnet18_ln(num_classes=2)
    # model = fcnet18_gated(num_classes=2)

    # model = fcnet_transfer(num_classes=2)

    # VGG模型
    # model = vgg13_bn(num_classes=2, dropout_rate=0.5)  # VGG13，轻量级版本
    # model = vgg16_bn(num_classes=2, dropout_rate=0.4)  # VGG16

    # DenseNet模型
    # model = get_densenet(model_type='121', num_classes=2,drop_rate=0.2)  # DenseNet-121
    # model = get_densenet(model_type='161', num_classes=2, drop_rate=0.2)  # DenseNet-161
    # model = get_densenet(model_type='small', num_classes=2, drop_rate=0.2)  # 轻量级DenseNet

    # model = fcnet18(num_classes=2)
    # model = fcnet34(num_classes=2)
    # model = fcnet18_attention(num_classes=2)

    # model = mobilenet(num_classes=2)
    # model = Baseline(num_classes=2)  # 创建模型结构
    # model = ROINet(num_classes=2, input_channels=1)

    # # 从GCNet.py导入GCN模型
    # from net.GCNet import get_gcn_model
    # model = get_gcn_model(num_nodes=200, hidden_dim=64, num_classes=2, dropout=0.5)

    if path_state_dict:
        pretrained_state_dict = torch.load(
            path_state_dict, map_location=device)  # 读取预训练模型
        model.load_state_dict(pretrained_state_dict['CustomNet'])  # 将预训练模型载入模型

    model.eval()  # 开启验证模式

    if vis_model:  # 是否打印模型结构
        from torchinfo import summary
        summary(model, input_size=(1, 1, 200, 200), device="cpu")

    model.to(device)  # 将模型推至运算设备
    return model


class CustomNetTrainer(object):

    @staticmethod
    def train(data_loader, model, loss_f, optimizer, epoch_id, device, max_epoch, logger):
        """
        每次传入一个epoch的数据进行模型训练
        :param data_loader: 训练集加载器
        :param model: 模型
        :param loss_f: 损失函数
        :param optimizer: 优化器
        :param epoch_id: 第几个epoch
        :param device: 运算设备
        :param max_epoch: 最大训练轮数
        :param logger: 日志
        :return: 平均loss
        """
        model.train()  # 开启模型训练模式

        loss_avg = []  # 平均loss
        for i, data in enumerate(data_loader):  # 迭代训练集加载器,得到iteration和相关图像data

            x, target = data  # 通过data得到图像数据
            x = x.to(device)  # 传入运算设备
            target = target.to(device)  # 传入运算设备

            y = model(x)  # 载入模型,得到预测值

            # 如果输出是单值，将其转换为适合二分类的格式
            if y.shape[1] == 1:
                y_binary = torch.cat(
                    [1-torch.sigmoid(y), torch.sigmoid(y)], dim=1)
                loss = loss_f(y_binary, target)  # 计算每个预测值与target的损失
            else:
                loss = loss_f(y, target)  # 计算每个预测值与target的损失

            optimizer.zero_grad()  # 优化器梯度归零
            loss.backward()  # 反向传播,计算梯度
            optimizer.step()  # 更新梯度

            loss_avg.append(loss.item())  # 记录每次的loss值

            logger.info(f'Train | Epoch[{epoch_id + 1:0>3}/{max_epoch:0>3}] '
                        f'Iteration[{i + 1:0>3}/{len(data_loader):0>3}] '
                        f'Train loss: {np.mean(loss_avg):.8f}')

        return np.mean(loss_avg)

    @staticmethod
    def valid(data_loader, model, loss_f, epoch_id, device, max_epoch, logger):
        """
        模型验证
        :param data_loader: 验证集加载器
        :param model: 模型
        :param loss_f: 损失函数
        :param epoch_id: 第几个epoch
        :param device: 运算设备
        :param max_epoch: 最大训练轮数
        :param logger: 日志
        :return: 平均loss
        """
        model.eval()  # 模型验证模式
        accuracy = torchmetrics.Accuracy(task="binary").to(device)
        precision = torchmetrics.Precision(task="binary").to(device)
        sensitivity = torchmetrics.Recall(task="binary").to(
            device)  # Sensitivity is same as Recall
        specificity = torchmetrics.Specificity(task="binary").to(
            device)  # Adding specificity metric
        F1Score = torchmetrics.F1Score(task="binary").to(device)
        confusion_matrix = torchmetrics.ConfusionMatrix(
            task="binary", num_classes=2).to(device)

        class_accuracy = torchmetrics.Accuracy(
            task="multiclass", num_classes=2, average=None).to(device)
        class_precision = torchmetrics.Precision(
            task="multiclass", num_classes=2, average=None).to(device)
        class_recall = torchmetrics.Recall(
            task="multiclass", num_classes=2, average=None).to(device)
        class_F1Score = torchmetrics.F1Score(
            task="multiclass", num_classes=2, average=None).to(device)
        class_specificity = torchmetrics.Specificity(
            task="multiclass", num_classes=2, average=None).to(device)

        loss_avg = []  # 平均loss

        for i, data in enumerate(data_loader):  # 迭代验证集加载器,得到iteration和相关data

            x, target = data    # 通过data得到图像数据和对应的label
            x = x.to(device)    # 传入运算设备
            target = target.to(device)  # 传入运算设备

            with torch.no_grad():
                y = model(x)  # 载入模型,得到预测值

                # 如果输出是单值，将其转换为适合二分类的格式
                if y.shape[1] == 1:
                    y_binary = torch.cat(
                        [1-torch.sigmoid(y), torch.sigmoid(y)], dim=1)
                else:
                    y_binary = y

            loss = loss_f(y, target)  # 计算loss
            loss_avg.append(loss.item())  # 记录每次的loss值

            # 统计预测信息
            _, predicted = torch.max(y_binary.data, 1)

            accuracy.update(predicted, target)
            precision.update(predicted, target)
            sensitivity.update(predicted, target)
            specificity.update(predicted, target)
            F1Score.update(predicted, target)
            confusion_matrix.update(predicted, target)

            class_accuracy.update(predicted, target)
            class_precision.update(predicted, target)
            class_recall.update(predicted, target)
            class_F1Score.update(predicted, target)
            class_specificity.update(predicted, target)

            logger.info(f'Valid | Epoch[{epoch_id + 1:0>3}/{max_epoch:0>3}] '
                        f'Iteration[{i + 1:0>3}/{len(data_loader):0>3}] '
                        f'Valid loss: {np.mean(loss_avg):.4f}')

        valid_acc = accuracy.compute().item()
        valid_precision = precision.compute().item()
        valid_sensitivity = sensitivity.compute().item()
        valid_specificity = specificity.compute().item()
        valid_f1 = F1Score.compute().item()
        valid_conf_matrix = confusion_matrix.compute().cpu().numpy()

        valid_class_acc = class_accuracy.compute().cpu().numpy()
        valid_class_precision = class_precision.compute().cpu().numpy()
        valid_class_recall = class_recall.compute().cpu().numpy()
        valid_class_F1Score = class_F1Score.compute().cpu().numpy()
        valid_class_specificity = class_specificity.compute().cpu().numpy()

        valid_macc = valid_class_acc.mean()  # 计算每个类别的准确率，然后求平均值

        class_names = ['ASD', 'TD']  # 定义类名
        # 使用类别名称创建带标注的混淆矩阵
        df_conf_matrix = pd.DataFrame(
            valid_conf_matrix, index=class_names, columns=class_names)

        logger.info(
            "============================================================================")
        logger.info(
            f'Valid | Epoch[{epoch_id + 1:0>3}/{max_epoch:0>3}] Accuracy: {valid_acc}')
        logger.info(
            f'Valid | Epoch[{epoch_id + 1:0>3}/{max_epoch:0>3}] Mean Accuracy (mACC): {valid_macc}')
        logger.info(
            f'Valid | Epoch[{epoch_id + 1:0>3}/{max_epoch:0>3}] Precision: {valid_precision}')
        logger.info(
            f'Valid | Epoch[{epoch_id + 1:0>3}/{max_epoch:0>3}] Sensitivity: {valid_sensitivity}')
        logger.info(
            f'Valid | Epoch[{epoch_id + 1:0>3}/{max_epoch:0>3}] Specificity: {valid_specificity}')
        logger.info(
            f'Valid | Epoch[{epoch_id + 1:0>3}/{max_epoch:0>3}] F1Score: {valid_f1}')
        logger.info(
            f'Valid | Epoch[{epoch_id + 1:0>3}/{max_epoch:0>3}] Confusion Matrix: \n{df_conf_matrix}')
        logger.info(
            "============================================================================")
        for idx, class_name in enumerate(class_names):
            logger.info(
                f'Valid | Epoch[{epoch_id + 1:0>3}/{max_epoch:0>3}] {class_name} Accuracy: {valid_class_acc[idx]}')
            logger.info(
                f'Valid | Epoch[{epoch_id + 1:0>3}/{max_epoch:0>3}] {class_name} Precision: {valid_class_precision[idx]}')
            logger.info(
                f'Valid | Epoch[{epoch_id + 1:0>3}/{max_epoch:0>3}] {class_name} Sensitivity: {valid_class_recall[idx]}')
            logger.info(
                f'Valid | Epoch[{epoch_id + 1:0>3}/{max_epoch:0>3}] {class_name} Specificity: {valid_class_specificity[idx]}')
            logger.info(
                f'Valid | Epoch[{epoch_id + 1:0>3}/{max_epoch:0>3}] {class_name} F1Score: {valid_class_F1Score[idx]}')
        # logger.info(f'Valid | Epoch[{epoch_id + 1:0>3}/{max_epoch:0>3}] Class Accuracy: {valid_class_acc}')
        # logger.info(f'Valid | Epoch[{epoch_id + 1:0>3}/{max_epoch:0>3}] Class Precision: {valid_class_precision}')
        # logger.info(f'Valid | Epoch[{epoch_id + 1:0>3}/{max_epoch:0>3}] Class Recall: {valid_class_recall}')
        logger.info(
            "============================================================================")

        # return np.mean(loss_avg), valid_acc, valid_precision, valid_sensitivity, valid_specificity, valid_f1, valid_conf_matrix, valid_class_acc, valid_class_precision, valid_class_recall, valid_class_F1Score
        return np.mean(loss_avg), valid_acc


def get_logger(log_dir, log_name):

    log_file = os.path.join(log_dir, log_name)

    # 创建log
    logger = logging.getLogger('train')  # log初始化
    logger.setLevel(logging.INFO)  # 设置log级别, INFO是程序正常运行时输出的信息

    # Formatter 设置日志输出格式
    formatter = logging.Formatter(
        '%(asctime)s | %(message)s', datefmt='%Y-%m-%d %H:%M:%S')

    # StreamHandler 日志输出1 -> 输出到控制台
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    # FileHandler 日志输出2 -> 保存到文件
    file_handler = logging.FileHandler(log_file)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    return logger
