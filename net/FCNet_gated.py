import torch
import torch.nn as nn
import torch.nn.functional as F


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
        
        # 使用Batch Normalization替代Layer Normalization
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


class GatedBlock(nn.Module):
    """
    ResNet风格的门控卷积块
    使用门控卷积代替标准卷积，更好地处理稀疏的功能性连接
    """
    expansion = 1
    
    def __init__(self, in_channels, out_channels, stride=1):
        super(GatedBlock, self).__init__()
        
        # 第一个门控卷积层
        self.gated_conv1 = GatedConv2d(in_channels, out_channels, 
                                      kernel_size=3, stride=stride, padding=1)
        
        # 第二个门控卷积层
        self.gated_conv2 = GatedConv2d(out_channels, out_channels, 
                                      kernel_size=3, stride=1, padding=1)
        
        # 跳跃连接，当输入和输出维度不同时需要进行调整
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)  # 使用BatchNorm
            )
    
    def forward(self, x):
        # 前向传播
        out = self.gated_conv1(x)
        out = F.relu(out)
        
        out = self.gated_conv2(out)
        
        # 处理shortcut
        out += self.shortcut(x)
        out = F.relu(out)
        return out


class FCNet_Gated(nn.Module):
    """
    基于ResNet架构的门控卷积网络
    使用门控卷积替代标准卷积，更好地适应功能性连接矩阵的稀疏特性
    """
    def __init__(self, block=GatedBlock, num_blocks=[2, 2, 2, 2], num_classes=2):
        super(FCNet_Gated, self).__init__()
        
        self.in_channels = 16
        
        # 输入层，接受单通道输入
        self.conv1 = nn.Conv2d(1, 16, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(16)  # 使用BatchNorm
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        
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
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):  # 修改为BatchNorm2d
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def _make_layer(self, block, out_channels, num_blocks, stride):
        """构建包含多个block的层"""
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_channels, out_channels, stride))
            self.in_channels = out_channels
        return nn.Sequential(*layers)
    
    def forward(self, x):
        # 前向传播过程
        x = self.conv1(x)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.maxpool(x)
        
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x


def fcnet18_gated(num_classes=2):
    """FCNet-18模型（门控卷积版本，使用BatchNorm）"""
    return FCNet_Gated(GatedBlock, [2, 2, 2, 2], num_classes)


def fcnet34_gated(num_classes=2):
    """FCNet-34模型（门控卷积版本，使用BatchNorm）"""
    return FCNet_Gated(GatedBlock, [3, 4, 6, 3], num_classes)


if __name__ == "__main__":
    # 测试网络
    from torchinfo import summary
    
    # 创建模型实例
    model = fcnet18_gated(num_classes=2)
    
    # 打印网络结构图
    summary(model, input_size=(1, 1, 386, 386), device="cpu",
            col_names=["input_size", "output_size", "num_params", 'mult_adds'])
    
    # 计算参数
    try:
        from thop import profile
        input_tensor = torch.randn(1, 1, 386, 386)
        flops, params = profile(model, inputs=(input_tensor, ))
        print(f"FLOPs: {flops/1e9:.4f}G, Params: {params/1e6:.4f}M")
    except ImportError:
        print("thop库未安装，无法计算FLOPs和参数量")
    
    # 测试前向传播
    img = torch.randn(1, 1, 116, 116)
    out = model(img)
    print(f"输入尺寸: {img.shape}, 输出尺寸: {out.shape}") 