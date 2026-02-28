import torch
import torch.nn.functional as F
import numpy as np
import cv2
from PIL import Image
import matplotlib.pyplot as plt


class GradCAM:
    """
    使用Grad-CAM算法可视化模型的注意力区域
    实现为上下文管理器，方便资源管理
    """
    def __init__(self, model, target_layer_name, device=None):
        """
        初始化Grad-CAM
        
        Args:
            model (nn.Module): PyTorch模型
            target_layer_name (str): 目标卷积层的名称
            device (torch.device): 计算设备，默认为None（使用模型所在设备）
        """
        self.model = model
        self.target_layer_name = target_layer_name
        self.device = device if device is not None else next(model.parameters()).device
        
        # 存储激活和梯度的变量
        self.activations = None
        self.gradients = None
        
        # 存储钩子句柄以便后续移除
        self.forward_hook_handle = None
        self.backward_hook_handle = None
        
        # 查找目标层
        self.target_layer = self._find_target_layer()
        
    def _find_target_layer(self):
        """
        在模型中查找目标层
        
        Returns:
            nn.Module: 找到的目标层
        """
        # 处理模型是nn.Sequential的情况
        if hasattr(self.model, self.target_layer_name):
            return getattr(self.model, self.target_layer_name)
        
        # 递归查找子模块
        for name, module in self.model.named_modules():
            if name == self.target_layer_name:
                return module
        
        raise ValueError(f"无法找到名为 {self.target_layer_name} 的层")
    
    def _register_hooks(self):
        """
        注册前向和反向传播的钩子函数
        """
        # 前向传播钩子 - 捕获激活
        def forward_hook(module, input, output):
            self.activations = output.detach()
        
        # 反向传播钩子 - 捕获梯度
        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()
        
        # 注册钩子并保存句柄
        self.forward_hook_handle = self.target_layer.register_forward_hook(forward_hook)
        self.backward_hook_handle = self.target_layer.register_full_backward_hook(backward_hook)
    
    def _remove_hooks(self):
        """
        移除注册的钩子函数
        """
        if self.forward_hook_handle is not None:
            self.forward_hook_handle.remove()
            self.forward_hook_handle = None
        
        if self.backward_hook_handle is not None:
            self.backward_hook_handle.remove()
            self.backward_hook_handle = None
    
    def __enter__(self):
        """
        进入上下文管理器时注册钩子
        """
        self._register_hooks()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """
        退出上下文管理器时移除钩子
        """
        self._remove_hooks()
    
    def generate(self, input_tensor, target_class=None):
        """
        生成Grad-CAM热力图
        
        Args:
            input_tensor (torch.Tensor): 输入图像张量，形状为[1, C, H, W]
            target_class (int, optional): 目标类别索引，默认为None（使用模型预测的最高概率类别）
            
        Returns:
            np.ndarray: Grad-CAM热力图，形状为[H, W]，值范围为[0, 1]
        """
        # 确保模型处于评估模式
        self.model.eval()
        
        # 将输入张量移至正确的设备
        input_tensor = input_tensor.to(self.device)
        
        # 前向传播
        output = self.model(input_tensor)
        
        # 如果没有指定目标类别，则使用预测的最高概率类别
        if target_class is None:
            if output.dim() == 1 or output.size(1) == 1:  # BCEWithLogitsLoss情况
                target_class = 1 if torch.sigmoid(output).item() > 0.5 else 0
                # 转换为[batch_size, 2]格式以便处理
                pred = torch.zeros(output.size(0), 2, device=self.device)
                pred[:, target_class] = 1
            else:  # CrossEntropyLoss情况
                target_class = torch.argmax(output, dim=1).item()
                pred = F.softmax(output, dim=1)
        else:
            # 如果指定了目标类别
            if output.dim() == 1 or output.size(1) == 1:  # BCEWithLogitsLoss情况
                pred = torch.zeros(output.size(0), 2, device=self.device)
                pred[:, target_class] = 1
            else:  # CrossEntropyLoss情况
                pred = F.softmax(output, dim=1)
        
        # 清除之前的梯度
        self.model.zero_grad()
        
        # 反向传播
        if output.dim() == 1 or output.size(1) == 1:  # BCEWithLogitsLoss情况
            target = torch.FloatTensor([target_class]).to(self.device)
            output.backward(gradient=target)
        else:  # CrossEntropyLoss情况
            target = torch.zeros_like(output)
            target[0, target_class] = 1
            output.backward(gradient=target)
        
        # 检查是否获取到了激活和梯度
        if self.activations is None or self.gradients is None:
            raise ValueError("未能获取激活或梯度，请检查目标层是否正确")
        
        # 对梯度进行全局平均池化，获取通道权重
        weights = torch.mean(self.gradients, dim=(2, 3), keepdim=True)
        
        # 将权重与激活相乘，沿通道维度求和
        cam = torch.sum(weights * self.activations, dim=1, keepdim=True)
        
        # 应用ReLU进行非线性化
        cam = F.relu(cam)
        
        # 归一化到[0, 1]
        if torch.max(cam) > 0:
            cam = cam / torch.max(cam)
        
        # 转换为numpy数组并调整大小到输入图像尺寸
        cam = cam.squeeze().cpu().numpy()
        
        return cam
    
    def overlay_heatmap(self, img, cam, alpha=0.5, colormap=cv2.COLORMAP_JET):
        """
        将热力图叠加到原始图像上
        
        Args:
            img (np.ndarray): 原始图像，BGR格式或RGB格式
            cam (np.ndarray): Grad-CAM热力图
            alpha (float): 热力图的透明度，范围[0, 1]
            colormap: OpenCV颜色映射
            
        Returns:
            np.ndarray: 叠加了热力图的图像
        """
        # 确保图像是RGB/BGR格式的uint8类型
        if isinstance(img, torch.Tensor):
            img = img.squeeze().cpu().numpy()
            if img.shape[0] == 3:  # CHW格式，转为HWC
                img = np.transpose(img, (1, 2, 0))
            
            # 归一化到[0, 255]
            img = (img - img.min()) / (img.max() - img.min()) * 255
            img = img.astype(np.uint8)
        
        # 调整热力图大小匹配原始图像
        heatmap = cv2.resize(cam, (img.shape[1], img.shape[0]))
        heatmap = np.uint8(255 * heatmap)
        
        # 应用颜色映射
        colored_heatmap = cv2.applyColorMap(heatmap, colormap)
        
        # 叠加热力图到原始图像
        overlaid_img = colored_heatmap * alpha + img * (1 - alpha)
        overlaid_img = np.clip(overlaid_img, 0, 255).astype(np.uint8)
        
        return overlaid_img
    
    @staticmethod
    def visualize(original_img, cam, target_size=None, alpha=0.5, use_rgb=True, colormap=cv2.COLORMAP_JET, save_path=None):
        """
        可视化Grad-CAM结果并显示/保存
        
        Args:
            original_img: 原始图像(PIL.Image或numpy数组或torch.Tensor)
            cam (np.ndarray): 生成的CAM热力图
            target_size (tuple): 目标图像大小(width, height)
            alpha (float): 热力图叠加的透明度
            use_rgb (bool): 是否使用RGB模式显示
            colormap: OpenCV颜色映射
            save_path (str): 保存路径，默认为None(不保存)
        """
        # 处理各种输入图像格式
        if isinstance(original_img, Image.Image):
            img = np.array(original_img)
            if use_rgb:
                img = img[:, :, ::-1]  # RGB -> BGR (for OpenCV)
        elif isinstance(original_img, torch.Tensor):
            img = original_img.squeeze().cpu().numpy()
            if img.shape[0] == 3:  # CHW格式，转为HWC
                img = np.transpose(img, (1, 2, 0))
            # 归一化到[0, 255]
            img = (img - img.min()) / (img.max() - img.min()) * 255
            img = img.astype(np.uint8)
            if use_rgb:
                img = img[:, :, ::-1]  # RGB -> BGR (for OpenCV)
        else:
            img = original_img.copy()
        
        # 调整大小
        if target_size:
            img = cv2.resize(img, target_size)
            cam = cv2.resize(cam, target_size)
        
        # 生成热力图
        heatmap = cv2.applyColorMap(np.uint8(255 * cam), colormap)
        
        # 叠加热力图到原始图像
        result = heatmap * alpha + img * (1 - alpha)
        result = np.clip(result, 0, 255).astype(np.uint8)
        
        if use_rgb:
            result = result[:, :, ::-1]  # BGR -> RGB (for matplotlib)
            img = img[:, :, ::-1]  # BGR -> RGB (for matplotlib)
            heatmap = heatmap[:, :, ::-1]  # BGR -> RGB (for matplotlib)
        
        # 显示图像
        plt.figure(figsize=(12, 4))
        plt.subplot(131)
        plt.title('Original Image')
        plt.imshow(img)
        plt.axis('off')
        
        plt.subplot(132)
        plt.title('Grad-CAM Heatmap')
        plt.imshow(heatmap)
        plt.axis('off')
        
        plt.subplot(133)
        plt.title('Overlaid Result')
        plt.imshow(result)
        plt.axis('off')
        
        plt.tight_layout()
        
        # 保存图像
        if save_path:
            plt.savefig(save_path, bbox_inches='tight', pad_inches=0.1, dpi=300)
        
        plt.show()


# 使用示例
def apply_grad_cam(model, img_path, target_layer_name, target_class=None, transform=None, device=None, save_path=None):
    """
    应用Grad-CAM到指定模型和图像
    
    Args:
        model (nn.Module): PyTorch模型
        img_path (str): 图像路径
        target_layer_name (str): 目标卷积层名称
        target_class (int, optional): 目标类别索引，默认None(使用预测的最高概率类别)
        transform (callable, optional): 图像预处理转换
        device (torch.device, optional): 计算设备
        save_path (str, optional): 结果保存路径
    
    Returns:
        numpy.ndarray: Grad-CAM热力图
    """
    # 加载图像
    img = Image.open(img_path).convert('RGB')
    
    # 应用转换
    if transform:
        input_tensor = transform(img).unsqueeze(0)
    else:
        # 默认转换
        from torchvision import transforms
        preprocess = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        input_tensor = preprocess(img).unsqueeze(0)
    
    # 设置设备
    if device is None:
        device = next(model.parameters()).device
    input_tensor = input_tensor.to(device)
    
    # 使用GradCAM
    with GradCAM(model, target_layer_name, device) as cam:
        # 生成CAM
        cam_map = cam.generate(input_tensor, target_class)
        
        # 可视化并保存
        GradCAM.visualize(img, cam_map, save_path=save_path)
        
    return cam_map 