import torch
import torch.nn as nn
import torch.nn.functional as F


class SpatialAttention(nn.Module):
    """
    轻量级空间注意力模块
    使用1x1卷积生成注意力图，关注重要的空间区域
    """

    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size,
                              padding=kernel_size//2, bias=False)  # 修改输入通道为2
        self.sigmoid = nn.Sigmoid()

        # 初始化权重
        nn.init.kaiming_normal_(
            self.conv.weight, mode='fan_out', nonlinearity='relu')

    def forward(self, x):
        # 生成注意力图
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x_cat = torch.cat([avg_out, max_out], dim=1)  # 在通道维度上拼接
        attention = self.conv(x_cat)  # 现在输入是2通道
        attention = self.sigmoid(attention)

        # 应用注意力
        return x * attention


class DepthwiseSeparableConv(nn.Module):
    """
    深度可分离卷积
    将标准卷积分解为深度卷积和逐点卷积，减少参数量和计算量
    """

    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
        super(DepthwiseSeparableConv, self).__init__()
        self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size=kernel_size,
                                   stride=stride, padding=padding, groups=in_channels, bias=False)
        self.pointwise = nn.Conv2d(
            in_channels, out_channels, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.attention = SpatialAttention()  # 添加空间注意力

    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.bn(x)
        x = self.attention(x)  # 应用注意力
        return x


class BasicBlock(nn.Module):
    """
    ResNet的基本块，使用深度可分离卷积和注意力机制
    """
    expansion = 1

    def __init__(self, in_channels, out_channels, stride=1):
        super(BasicBlock, self).__init__()

        # 第一个卷积层
        self.conv1 = DepthwiseSeparableConv(in_channels, out_channels, kernel_size=3,
                                            stride=stride, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)

        # 第二个卷积层
        self.conv2 = DepthwiseSeparableConv(out_channels, out_channels, kernel_size=3,
                                            padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)

        # 跳跃连接，当输入和输出维度不同时需要进行调整
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1,
                          stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        # 前向传播
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)  # 添加跳跃连接
        out = F.relu(out)
        return out


class FCNet(nn.Module):
    """
    基于ResNet18的FCNet网络
    使用深度可分离卷积和注意力机制
    """

    def __init__(self, block=BasicBlock, num_blocks=[1, 1, 1, 1], num_classes=2):
        super(FCNet, self).__init__()

        self.in_channels = 16

        # 输入层，接受单通道输入
        self.conv1 = nn.Conv2d(1, 16, kernel_size=7,
                               stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(16)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.attention1 = SpatialAttention()  # 添加空间注意力

        # 四个阶段的残差块
        self.layer1 = self._make_layer(block, 16, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, 32, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, 64, num_blocks[2], stride=2)
        self.layer4 = self._make_layer(block, 128, num_blocks[3], stride=2)

        # 平均池化和分类层
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(128, num_classes)

        # 初始化权重
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(
                    m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _make_layer(self, block, out_channels, num_blocks, stride):
        """构建包含多个残差块的层"""
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_channels, out_channels, stride))
            self.in_channels = out_channels
        return nn.Sequential(*layers)

    def forward(self, x):
        # 前向传播过程
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.maxpool(x)
        x = self.attention1(x)  # 应用空间注意力

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x


def fcnet18_attention(num_classes=2):
    """FCNet-18模型（带注意力机制版本）"""
    return FCNet(BasicBlock, [2, 1, 1, 1], num_classes)


def fcnet34_attention(num_classes=2):
    """FCNet-34模型（带注意力机制版本）"""
    return FCNet(BasicBlock, [3, 4, 6, 3], num_classes)


if __name__ == "__main__":
    # 测试网络
    from torchinfo import summary

    # 创建模型实例
    model = fcnet18_attention(num_classes=2)

    # 打印网络结构图
    summary(model, input_size=(1, 1, 200, 200), device="cpu",
            col_names=["input_size", "output_size", "num_params", 'mult_adds'])

    # 计算参数
    try:
        from thop import profile
        input_tensor = torch.randn(1, 1, 200, 200)
        flops, params = profile(model, inputs=(input_tensor, ))
        print(f"FLOPs: {flops/1e9:.4f}G, Params: {params/1e6:.4f}M")
    except ImportError:
        print("thop库未安装，无法计算FLOPs和参数量")

    # 测试前向传播
    img = torch.randn(1, 1, 200, 200)
    out = model(img)
    print(f"输入尺寸: {img.shape}, 输出尺寸: {out.shape}")
