import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


class GatedConv2d(nn.Module):
    """
    门控卷积模块
    包含一个用于特征提取的卷积和一个用于生成门控值的卷积
    门控机制有助于模型关注功能性连接矩阵中的重要区域，抑制噪声
    """

    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super(GatedConv2d, self).__init__()
        # 主卷积分支
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size,
                              stride=stride, padding=padding, bias=False)

        # 门控分支
        self.gate_conv = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size,
                                   stride=stride, padding=padding, bias=False)

        # 使用BatchNorm
        self.bn = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        # 主要特征
        features = self.conv(x)

        # 门控值
        gates = torch.sigmoid(self.gate_conv(x))

        # 应用门控机制
        gated_features = features * gates

        # 应用Batch Normalization
        out = self.bn(gated_features)

        return out


class FCNetTransfer(nn.Module):
    """
    基于ResNet18的迁移学习网络
    修改预训练ResNet18使其接受单通道FC矩阵输入
    冻结前几层仅微调后几层
    """

    def __init__(self, num_classes=2, freeze_layers=True):
        super(FCNetTransfer, self).__init__()

        # 加载预训练的ResNet18模型
        self.resnet = models.resnet18(pretrained=True)

        # 修改第一层卷积层以接受单通道输入
        original_conv1 = self.resnet.conv1
        self.resnet.conv1 = nn.Conv2d(
            1, 64, kernel_size=7, stride=2, padding=3, bias=False)

        # 从RGB权重初始化单通道权重 (取RGB权重的平均值)
        with torch.no_grad():
            self.resnet.conv1.weight.data = original_conv1.weight.data.mean(
                dim=1, keepdim=True)

        # 修改全连接层以匹配类别数
        num_ftrs = self.resnet.fc.in_features
        self.resnet.fc = nn.Linear(num_ftrs, num_classes)

        # 添加一个门控卷积层在ResNet特征提取器后面
        self.gated_conv = GatedConv2d(
            512, 512, kernel_size=3, stride=1, padding=1)

        # 冻结前几层参数
        if freeze_layers:
            self._freeze_layers()

    def _freeze_layers(self):
        """冻结ResNet前几层参数"""
        # 冻结第一层卷积和BatchNorm
        for param in self.resnet.conv1.parameters():
            param.requires_grad = False
        for param in self.resnet.bn1.parameters():
            param.requires_grad = False

        # 冻结layer1和layer2 (前两个残差块组)
        for param in self.resnet.layer1.parameters():
            param.requires_grad = False
        for param in self.resnet.layer2.parameters():
            param.requires_grad = False

    def forward(self, x):
        # ResNet的前向传播直到avgpool之前
        x = self.resnet.conv1(x)
        x = self.resnet.bn1(x)
        x = self.resnet.relu(x)
        x = self.resnet.maxpool(x)

        x = self.resnet.layer1(x)
        x = self.resnet.layer2(x)
        x = self.resnet.layer3(x)
        x = self.resnet.layer4(x)

        # 在最后的特征图上应用门控卷积
        x = self.gated_conv(x)

        # 继续ResNet的剩余部分
        x = self.resnet.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.resnet.fc(x)

        return x

    def unfreeze_all_layers(self):
        """解冻所有层，用于后期微调"""
        for param in self.parameters():
            param.requires_grad = True

    def freeze_only_backbone(self):
        """只冻结主干网络，保持分类器可训练"""
        # 冻结所有参数
        for param in self.parameters():
            param.requires_grad = False
        # 解冻分类器和门控卷积
        for param in self.resnet.fc.parameters():
            param.requires_grad = True
        for param in self.gated_conv.parameters():
            param.requires_grad = True

    def get_trainable_params(self):
        """获取当前可训练的参数数量"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_total_params(self):
        """获取总参数数量"""
        return sum(p.numel() for p in self.parameters())


def fcnet_transfer(num_classes=2, freeze_layers=True):
    """基于ResNet18的迁移学习模型"""
    return FCNetTransfer(num_classes=num_classes, freeze_layers=freeze_layers)


if __name__ == "__main__":
    # 测试网络
    from torchinfo import summary

    # 创建模型实例
    model = fcnet_transfer(num_classes=2, freeze_layers=True)

    # 查看可训练参数
    total_params = model.get_total_params()
    trainable_params = model.get_trainable_params()
    print(f"总参数数量: {total_params:,}")
    print(f"可训练参数数量: {trainable_params:,}")
    print(f"冻结参数比例: {(total_params - trainable_params) / total_params:.2%}")

    # 打印网络结构图
    summary(model, input_size=(1, 1, 200, 200), device="cpu",
            col_names=["input_size", "output_size", "num_params", "trainable"])

    # 测试前向传播
    img = torch.randn(1, 1, 200, 200)
    out = model(img)
    print(f"输入尺寸: {img.shape}, 输出尺寸: {out.shape}")

    # 测试解冻所有层
    print("\n解冻所有层后:")
    model.unfreeze_all_layers()
    trainable_params = model.get_trainable_params()
    print(f"可训练参数数量: {trainable_params:,}")
    print(f"冻结参数比例: {(total_params - trainable_params) / total_params:.2%}")

    # 测试只冻结主干网络
    print("\n只冻结主干网络后:")
    model.freeze_only_backbone()
    trainable_params = model.get_trainable_params()
    print(f"可训练参数数量: {trainable_params:,}")
    print(f"冻结参数比例: {(total_params - trainable_params) / total_params:.2%}")
