import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class ROIGroupConv(nn.Module):
    """
    脑区感知组卷积模块
    同组内卷积核共享参数，学习网络特异性特征
    """
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, num_groups=8):
        super(ROIGroupConv, self).__init__()
        # 确保输出通道能被组数整除
        assert out_channels % num_groups == 0, "输出通道数必须能被组数整除"
        
        self.num_groups = num_groups
        self.group_out_channels = out_channels // num_groups
        self.groups = nn.ModuleList([
            nn.Conv2d(in_channels, self.group_out_channels, kernel_size, 
                     stride=stride, padding=padding, bias=False)
            for _ in range(num_groups)
        ])
        self.bn = nn.BatchNorm2d(out_channels)
        self.activation = nn.LeakyReLU(inplace=True)
        
    def forward(self, x):
        # 分别处理每个组
        group_outputs = [group(x) for group in self.groups]
        # 在通道维度上拼接
        x = torch.cat(group_outputs, dim=1)
        x = self.bn(x)
        x = self.activation(x)
        return x


class ChannelAttention(nn.Module):
    """
    CBAM的通道注意力模块
    """
    def __init__(self, channels, reduction_ratio=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        
        # 共享MLP
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, channels // reduction_ratio, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction_ratio, channels, kernel_size=1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        avg_out = self.mlp(self.avg_pool(x))
        max_out = self.mlp(self.max_pool(x))
        out = self.sigmoid(avg_out + max_out)
        return out


class SpatialAttention(nn.Module):
    """
    CBAM的空间注意力模块
    """
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        
        padding = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        # 在通道维度上计算平均值和最大值
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        
        # 拼接
        out = torch.cat([avg_out, max_out], dim=1)
        out = self.conv(out)
        out = self.sigmoid(out)
        return out


class CBAM(nn.Module):
    """
    卷积块注意力模块(CBAM)
    结合通道和空间注意力
    """
    def __init__(self, channels, reduction_ratio=16, spatial_kernel_size=7):
        super(CBAM, self).__init__()
        self.channel_att = ChannelAttention(channels, reduction_ratio)
        self.spatial_att = SpatialAttention(spatial_kernel_size)
    
    def forward(self, x):
        # 应用通道注意力
        channel_att_map = self.channel_att(x)
        x = x * channel_att_map
        
        # 应用空间注意力
        spatial_att_map = self.spatial_att(x)
        x = x * spatial_att_map
        return x


class ROINetBlock(nn.Module):
    """
    ROINet的基本构建块
    结合ROIGroupConv和CBAM注意力机制
    """
    def __init__(self, in_channels, out_channels, downsample=None, use_cbam=None):
        super(ROINetBlock, self).__init__()
        
        # ROI组卷积
        self.roi_group_conv = ROIGroupConv(in_channels, out_channels)
        
        # 标准卷积用于特征增强
        self.conv = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(inplace=True)
        )
        
        # CBAM注意力(可选)
        self.use_cbam = use_cbam
        if use_cbam:
            self.cbam = CBAM(out_channels)
        
        # 降采样残差连接(如果需要)
        self.downsample = downsample
        
        # 最终激活
        self.activation = nn.LeakyReLU(inplace=True)
    
    def forward(self, x):
        residual = x
        
        # 主路径
        out = self.roi_group_conv(x)
        # out = self.conv(out)
        
        # 应用CBAM(如果需要)
        if self.use_cbam:
            out = self.cbam(out)
        
        # 处理残差连接
        if self.downsample is not None:
            residual = self.downsample(x)
        
        # 如果尺寸匹配，添加残差
        if residual.size() == out.size():
            out += residual
            
        out = self.activation(out)
        return out


class ROINet(nn.Module):
    """
    面向功能连接矩阵分析的端到端网络
    使用组卷积和注意力机制
    """
    def __init__(self, num_classes=2, input_channels=1, base_channels=32, dropout_rate=0.5):
        super(ROINet, self).__init__()
        
        # 初始化通道维度
        self.base_channels = base_channels
        
        # 特征提取管道
        self.features = nn.Sequential(
            # 初始卷积处理输入
            nn.Conv2d(input_channels, base_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(base_channels),
            nn.LeakyReLU(inplace=True),
            
            # 第一个块(通道扩展)
            ROINetBlock(
                base_channels, base_channels*2,
                downsample=nn.Sequential(
                    nn.Conv2d(base_channels, base_channels*2, kernel_size=1, bias=False),
                    nn.BatchNorm2d(base_channels*2)
                )
            ),
            nn.MaxPool2d(kernel_size=2),
            nn.Dropout2d(p=dropout_rate/2),
            
            # 第二个块(更多通道扩展)
            ROINetBlock(
                base_channels*2, base_channels*4,
                downsample=nn.Sequential(
                    nn.Conv2d(base_channels*2, base_channels*4, kernel_size=1, bias=False),
                    nn.BatchNorm2d(base_channels*4)
                )
            ),
            nn.MaxPool2d(kernel_size=2),
            nn.Dropout2d(p=dropout_rate),
            
            # 第三个块(最终特征提取)
            ROINetBlock(base_channels*4, base_channels*4),
            nn.MaxPool2d(kernel_size=2),
        )
        
        # 全局平均池化
        self.global_avg_pool = nn.AdaptiveAvgPool2d(1)
        
        # 分类头部(带dropout)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(base_channels*4, base_channels*2),
            nn.LeakyReLU(inplace=True),
            nn.Dropout(p=dropout_rate),
            nn.Linear(base_channels*2, num_classes)
        )
    
    def forward(self, x):
        # 特征提取
        features = self.features(x)
        
        # 全局平均池化
        pooled = self.global_avg_pool(features)
        
        # 分类
        logits = self.classifier(pooled)
        
        return logits


if __name__ == "__main__":
    # 测试模型
    from torchinfo import summary
    
    # 创建模型实例
    model = ROINet(num_classes=2, input_channels=1)
    
    # 创建示例输入 (batch_size, channels, height, width)
    # 假设功能连接矩阵是 NxN (例如，AAL图谱的116x116)
    input_size = (1, 1, 200, 200)
    x = torch.randn(input_size)
    
    # 打印模型概要
    summary(model, input_size=input_size, device="cpu",
            col_names=["input_size", "output_size", "num_params", "mult_adds"])
    
    # 前向传播
    output = model(x)
    print(f"输出形状: {output.shape}")
    
    # 计算模型参数和计算量
    try:
        from thop import profile
        flops, params = profile(model, inputs=(x,))
        print(f"计算量: {flops/1e9:.2f}G, 参数量: {params/1e6:.2f}M")
    except ImportError:
        print("未安装thop包，跳过计算量计算")
