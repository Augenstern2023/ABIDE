import torch
import torch.nn as nn
import torch.nn.functional as F


class _DenseLayer(nn.Module):
    """
    DenseNet的基本层，包含BN-ReLU-Conv操作
    """

    def __init__(self, num_input_features, growth_rate, bn_size, drop_rate):
        super(_DenseLayer, self).__init__()
        # BN-ReLU-Conv(1x1)-BN-ReLU-Conv(3x3)
        self.norm1 = nn.BatchNorm2d(num_input_features)
        self.relu1 = nn.ReLU(inplace=True)
        self.conv1 = nn.Conv2d(num_input_features, bn_size * growth_rate,
                               kernel_size=1, stride=1, bias=False)

        self.norm2 = nn.BatchNorm2d(bn_size * growth_rate)
        self.relu2 = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(bn_size * growth_rate, growth_rate,
                               kernel_size=3, stride=1, padding=1, bias=False)

        self.drop_rate = drop_rate

    def forward(self, inputs):
        # 连接所有输入特征
        concat_features = torch.cat(inputs, 1)

        # 瓶颈层 (BN-ReLU-Conv(1x1))
        bottleneck_output = self.conv1(self.relu1(self.norm1(concat_features)))

        # 主要卷积 (BN-ReLU-Conv(3x3))
        new_features = self.conv2(self.relu2(self.norm2(bottleneck_output)))

        # Dropout 正则化
        if self.drop_rate > 0:
            new_features = F.dropout(
                new_features, p=self.drop_rate, training=self.training)

        return new_features


class _DenseBlock(nn.ModuleDict):
    """
    DenseBlock: 包含多个_DenseLayer
    """

    def __init__(self, num_layers, num_input_features, bn_size, growth_rate, drop_rate):
        super(_DenseBlock, self).__init__()
        for i in range(num_layers):
            layer = _DenseLayer(
                num_input_features + i * growth_rate,
                growth_rate=growth_rate,
                bn_size=bn_size,
                drop_rate=drop_rate
            )
            self.add_module('denselayer%d' % (i + 1), layer)

    def forward(self, init_features):
        features = [init_features]
        for name, layer in self.items():
            new_features = layer(features)
            features.append(new_features)
        return torch.cat(features, 1)


class _Transition(nn.Sequential):
    """
    Transition层: 用于降低特征图尺寸
    """

    def __init__(self, num_input_features, num_output_features):
        super(_Transition, self).__init__()
        self.add_module('norm', nn.BatchNorm2d(num_input_features))
        self.add_module('relu', nn.ReLU(inplace=True))
        self.add_module('conv', nn.Conv2d(num_input_features, num_output_features,
                                          kernel_size=1, stride=1, bias=False))
        self.add_module('pool', nn.AvgPool2d(kernel_size=2, stride=2))


class SimpleDenseNet(nn.Module):
    """
    DenseNet网络，适用于单通道功能性连接矩阵数据
    """

    def __init__(self, growth_rate=32, block_config=(6, 12, 24, 16),
                 num_init_features=64, bn_size=4, drop_rate=0.2, num_classes=2):
        super(SimpleDenseNet, self).__init__()

        # 首层卷积
        self.features = nn.Sequential()
        self.features.add_module('conv0', nn.Conv2d(1, num_init_features, kernel_size=7,
                                                    stride=2, padding=3, bias=False))
        self.features.add_module('norm0', nn.BatchNorm2d(num_init_features))
        self.features.add_module('relu0', nn.ReLU(inplace=True))
        self.features.add_module('pool0', nn.MaxPool2d(
            kernel_size=3, stride=2, padding=1))

        # 添加多个DenseBlock
        num_features = num_init_features
        for i, num_layers in enumerate(block_config):
            # 添加DenseBlock
            block = _DenseBlock(
                num_layers=num_layers,
                num_input_features=num_features,
                bn_size=bn_size,
                growth_rate=growth_rate,
                drop_rate=drop_rate
            )
            self.features.add_module('denseblock%d' % (i + 1), block)
            num_features = num_features + num_layers * growth_rate

            # 添加transition层，除了最后一个block
            if i != len(block_config) - 1:
                trans = _Transition(num_input_features=num_features,
                                    num_output_features=num_features // 2)
                self.features.add_module('transition%d' % (i + 1), trans)
                num_features = num_features // 2

        # 最后的BN和分类器
        self.features.add_module('norm5', nn.BatchNorm2d(num_features))
        self.features.add_module('relu5', nn.ReLU(inplace=True))

        # 全局平均池化
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

        # 分类器
        self.classifier = nn.Linear(num_features, num_classes)

        # 权重初始化
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        features = self.features(x)
        out = self.avgpool(features)
        out = torch.flatten(out, 1)
        out = self.classifier(out)
        return out


def densenet121(pretrained=False, **kwargs):
    """
    DenseNet-121: 主流版本
    配置: (6, 12, 24, 16)
    参数:
        pretrained (bool): 如果为True, 返回在ImageNet上预训练的模型
        progress (bool): 如果为True, 显示下载进度
    """
    model = SimpleDenseNet(growth_rate=32, block_config=(6, 12, 24, 16),
                           num_init_features=64, **kwargs)
    return model


def densenet161(pretrained=False, **kwargs):
    """
    DenseNet-161: 主流版本，性能最好
    配置: (6, 12, 36, 24)
    参数:
        pretrained (bool): 如果为True, 返回在ImageNet上预训练的模型
        progress (bool): 如果为True, 显示下载进度
    """
    model = SimpleDenseNet(growth_rate=48, block_config=(6, 12, 36, 24),
                           num_init_features=96, **kwargs)
    return model


def densenet_small(pretrained=False, **kwargs):
    """
    更轻量级的DenseNet模型, 适合较小的数据集
    """
    model = SimpleDenseNet(growth_rate=12, block_config=(4, 8, 16, 12),
                           num_init_features=32, **kwargs)
    return model


def get_densenet(model_type='121', num_classes=2, drop_rate=0.2):
    """
    获取DenseNet模型实例
    :param model_type: 模型类型，支持'121', '161', 'small'
    :param num_classes: 类别数量
    :param drop_rate: Dropout比率
    :return: DenseNet模型实例
    """
    if model_type == '121':
        return densenet121(num_classes=num_classes, drop_rate=drop_rate)
    elif model_type == '161':
        return densenet161(num_classes=num_classes, drop_rate=drop_rate)
    elif model_type == 'small':
        return densenet_small(num_classes=num_classes, drop_rate=drop_rate)
    else:
        raise ValueError(
            f"Unsupported model type: {model_type}, choose from '121', '161', 'small'")
