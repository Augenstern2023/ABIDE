import torch
import torch.nn as nn
import torch.nn.functional as F


class cnn_ff(nn.Module):
    def __init__(self, in_channels=1, base_channels=16, num_classes=2):
        """
        初始化CNN模型

        Args:
            in_channels (int): 输入通道数，默认为3（RGB图像）
            base_channels (int): 基础通道数，后续层会基于此值扩展
            num_classes (int): 分类数量，二分类任务默认为1
        """
        super().__init__()

        # 保存参数便于后续使用
        self.in_channels = in_channels
        self.base_channels = base_channels
        self.num_classes = num_classes

        # 第一层卷积
        self.convl1 = nn.Conv2d(in_channels=in_channels,
                                out_channels=base_channels,
                                kernel_size=5,
                                padding=2)
        self.bn1 = nn.BatchNorm2d(base_channels)

        # 第二层卷积
        self.convl2 = nn.Conv2d(in_channels=base_channels,
                                out_channels=base_channels*2,
                                kernel_size=5,
                                padding=2)
        self.bn2 = nn.BatchNorm2d(base_channels*2)

        # 第三层卷积
        self.convl3 = nn.Conv2d(in_channels=base_channels*2,
                                out_channels=base_channels*4,
                                kernel_size=5,
                                padding=2)
        self.bn3 = nn.BatchNorm2d(base_channels*4)

        # 第四层卷积
        self.convl4 = nn.Conv2d(in_channels=base_channels*4,
                                out_channels=base_channels*4,
                                kernel_size=3,
                                padding=1)

        # 池化和Dropout层
        self.maxpool = nn.MaxPool2d(2, 2)
        self.drop1 = nn.Dropout(0.5)

        # Linear层会在forward中第一次运行时动态初始化
        self.lin1 = None
        self.initialized = False

    def _initialize_linear_layer(self, x):
        """
        根据输入张量动态计算并初始化Linear层

        Args:
            x (torch.Tensor): 经过卷积层和池化层处理后的张量
        """
        with torch.no_grad():
            # 获取展平后的特征数量
            flattened_size = x.shape[1] * x.shape[2] * x.shape[3]
            # 创建Linear层
            self.lin1 = nn.Linear(flattened_size, self.num_classes)
            # 将Linear层移动到与输入相同的设备上
            self.lin1 = self.lin1.to(x.device)
            self.initialized = True

    def forward(self, x):

        # 第一层卷积+激活
        x = F.leaky_relu(self.bn1(self.convl1(x)))

        # 第二层卷积+激活+池化
        x = self.maxpool(F.leaky_relu(self.bn2(self.convl2(x))))

        # 第三层卷积+激活+池化
        x = self.maxpool(F.leaky_relu(self.bn3(self.convl3(x))))

        # 第四层卷积+激活+池化
        x = self.maxpool(F.leaky_relu(self.bn3(self.convl4(x))))

        # 如果Linear层尚未初始化，则使用当前的特征图尺寸初始化它
        if not self.initialized:
            self._initialize_linear_layer(x)

        # 展平特征图
        x = torch.flatten(x, 1)

        # 应用Dropout
        x = self.drop1(x)

        # 全连接层
        x = self.lin1(x)

        return x


if __name__ == '__main__':
    det_flag = False

    # 创建模型实例 - 可以通过参数自定义模型配置
    model = cnn_ff(in_channels=1, base_channels=16, num_classes=2)
    # print(model)
    """
    在二分类任务中，num_classes=1是一种常见和高效的设计，原因如下：
    1. 二分类的实现方式：
        当num_classes=1时，模型输出单个值，通过sigmoid函数转换为0-1之间的概率
        如果概率>0.5，判断为类别1；如果<0.5，判断为类别0
        这种方式通常与BCEWithLogitsLoss损失函数一起使用
    2. 与num_classes=2的区别：
        如果num_classes=2，则输出两个值，分别代表两个类别的"分数"
        这种情况通常与CrossEntropyLoss损失函数一起使用
        这需要额外的计算资源，且对于二分类问题是冗余的
    3. 效率考虑：
        使用num_classes=1的方式需要更少的参数
        对于大模型和大数据集，这可以显著减少训练和推理时间
    """

    input_tensor = torch.randn(1, 1, 200, 200)  # 随机生成一个示例输入
    print(f"input shape: {input_tensor.shape}")

    output = model(input_tensor)
    print(f"output shape: {output.shape}")  # 输出应该是 (1, num_classes, H, W)

    from torchinfo import summary
    summary(model, input_size=(1, 1, 200, 200), device="cpu", col_names=[
            "input_size", "output_size", "num_params", 'params_percent', 'kernel_size', 'mult_adds', 'trainable'])

    # 计算参数
    from thop import profile

    flops, parms = profile(model, inputs=(input_tensor,))
    print(f"FLOPs:{flops / 1e9}G,params:{parms / 1e6}M")

    # # 计算FPS
    # fps = compute_fps(model, input_tensor)
    # print(f"cuda:{use_cuda}==>FPS: {fps:.4f}")
