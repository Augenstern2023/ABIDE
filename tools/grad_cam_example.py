import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image
import matplotlib.pyplot as plt
import sys
import os

# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 导入我们的模型和Grad-CAM工具
from net.CNN import cnn_ff
from net.Baseline import Baseline
from tools.grad_cam import GradCAM, apply_grad_cam

def main():
    """
    Grad-CAM示例程序
    展示如何应用Grad-CAM可视化模型决策
    """
    # 设置设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")
    
    # 加载模型 - 这里使用我们的两种模型作为示例
    print("加载模型...")
    model_mlp = cnn_ff(in_channels=3, base_channels=16, num_classes=1)
    model_mlp.to(device)
    model_mlp.eval()
    
    model_baseline = Baseline(num_classes=2)
    model_baseline.to(device)
    model_baseline.eval()
    
    # 选择一个模型进行测试 (可以根据需要切换)
    model = model_baseline  # 或者 model_baseline
    
    # 数据预处理
    transform = transforms.Compose([
        # transforms.Resize((200, 200)),
        transforms.ToTensor(),
        # 如果模型使用标准化，添加相应的归一化参数
        # transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # 示例1: 使用上下文管理器直接使用GradCAM类
    print("\n示例1: 直接使用GradCAM类")
    
    # 假设您有一张测试图像
    img_path = "path/to/your/test/image.jpg"  # 请替换为实际图像路径
    
    # 如果没有测试图像，创建一个随机张量作为输入
    if not os.path.exists(img_path):
        print("使用随机生成的测试图像...")
        # 创建随机输入
        input_tensor = torch.randn(1, 3, 200, 200).to(device)
        
        # 为MLP模型，目标层可能是最后一个卷积层
        target_layer_name = "conv2"  # 请根据您的模型结构调整
        
        # 使用GradCAM
        with GradCAM(model, target_layer_name, device) as cam:
            # 前向传播
            output = model(input_tensor)
            print(f"模型输出形状: {output.shape}")
            
            # 为了测试，我们使用类别0
            target_class = 0
            
            # 生成CAM
            cam_map = cam.generate(input_tensor, target_class)
            print(f"生成的CAM热力图形状: {cam_map.shape}")
            
            # 显示热力图
            plt.figure(figsize=(6, 6))
            plt.imshow(cam_map, cmap='jet')
            plt.colorbar(label='Activation')
            plt.title(f'Grad-CAM for Class {target_class}')
            plt.tight_layout()
            plt.show()
    else:
        # 如果有实际图像，则使用该图像
        img = Image.open(img_path).convert('RGB')
        input_tensor = transform(img).unsqueeze(0).to(device)
        
        # 为MLP模型，目标层可能是最后一个卷积层
        target_layer_name = "convl4"  # 请根据您的模型结构调整
        
        # 使用辅助函数简化过程
        save_path = "grad_cam_result.png"
        cam_map = apply_grad_cam(
            model=model,
            img_path=img_path,
            target_layer_name=target_layer_name,
            transform=transform,
            device=device,
            save_path=save_path
        )
        print(f"结果已保存到: {save_path}")
    
    print("\n示例2: 使用真实数据集中的图像")
    
    # 如果您有实际的数据集和训练好的模型，可以加载并使用
    # model_path = "path/to/your/trained/model.pth"
    # if os.path.exists(model_path):
    #     checkpoint = torch.load(model_path, map_location=device)
    #     model.load_state_dict(checkpoint['CustomNet'])
    #     model.eval()
    #     
    #     # 从您的数据集中加载一些测试图像
    #     # ...
    
    print("\nGrad-CAM可视化完成!")


if __name__ == "__main__":
    main() 