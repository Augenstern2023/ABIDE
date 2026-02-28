import torch
import torch.nn as nn


# VGG网络配置变体
# 数字表示卷积层输出通道数，'M'表示最大池化层
cfgs = {
    'A': [16, 'M', 32, 'M', 64, 64, 'M', 128, 128, 'M', 128, 128, 'M'],  # VGG11
    'B': [16, 16, 'M', 32, 32, 'M', 64, 64, 'M', 128, 128, 'M', 128, 128, 'M'],  # VGG13
    'C': [16, 16, 'M', 32, 32, 'M', 64, 64, 64, 'M', 128, 128, 128, 'M', 128, 128, 128, 'M'],  # VGG16
}


class SimpleVGG(nn.Module):
    """
    简化版VGG网络，适用于单通道功能性连接矩阵数据
    """

    def __init__(self, features, num_classes=2, dropout_rate=0.5):
        super(SimpleVGG, self).__init__()
        self.features = features  # 特征提取部分
        # 平均池化层
        self.avgpool = nn.AdaptiveAvgPool2d((7, 7))
        # 分类器部分
        self.classifier = nn.Sequential(
            nn.Linear(128 * 7 * 7, 512),
            nn.ReLU(True),
            nn.Dropout(dropout_rate),
            nn.Linear(512, 256),
            nn.ReLU(True),
            nn.Dropout(dropout_rate),
            nn.Linear(256, num_classes),
        )
        # 初始化权重
        self._initialize_weights()

    def forward(self, x):
        x = self.features(x)  # 特征提取
        x = self.avgpool(x)   # 自适应平均池化
        x = torch.flatten(x, 1)  # 展平
        x = self.classifier(x)  # 分类
        return x

    def _initialize_weights(self):
        """初始化网络权重"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(
                    m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)


def make_layers(cfg, batch_norm=True):
    """
    根据配置创建VGG的特征提取部分
    :param cfg: 网络结构配置列表
    :param batch_norm: 是否使用Batch Normalization
    :return: 网络特征提取部分
    """
    layers = []
    in_channels = 1  # 初始输入为单通道
    for v in cfg:
        if v == 'M':
            layers += [nn.MaxPool2d(kernel_size=2, stride=2)]
        else:
            conv2d = nn.Conv2d(in_channels, v, kernel_size=3, padding=1)
            if batch_norm:
                layers += [conv2d, nn.BatchNorm2d(v), nn.ReLU(inplace=True)]
            else:
                layers += [conv2d, nn.ReLU(inplace=True)]
            in_channels = v
    return nn.Sequential(*layers)


"""
获取VGG模型实例
:param model_depth: 模型深度，支持11、13、16
:param num_classes: 类别数量 (默认2，二分类任务)
:param dropout_rate: Dropout比率
:return: VGG模型实例
"""


def vgg11_bn(num_classes=2, dropout_rate=0.5, **kwargs):
    """VGG 11-layer model with batch normalization"""
    return SimpleVGG(make_layers(cfgs['A'], batch_norm=True), num_classes=num_classes, dropout_rate=dropout_rate)


def vgg13_bn(num_classes=2, dropout_rate=0.5, **kwargs):
    """VGG 13-layer model with batch normalization"""
    return SimpleVGG(make_layers(cfgs['B'], batch_norm=True), num_classes=num_classes, dropout_rate=dropout_rate)


def vgg16_bn(num_classes=2, dropout_rate=0.5, **kwargs):
    """VGG 16-layer model with batch normalization"""
    return SimpleVGG(make_layers(cfgs['C'], batch_norm=True), num_classes=num_classes, dropout_rate=dropout_rate)
