"""
ABIDE预处理数据批量功能连接矩阵计算脚本
功能：批量计算Fisher Z变换后的功能连接矩阵，并生成可视化图像
"""

import os
import logging
import numpy as np
from nilearn.connectome import ConnectivityMeasure
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

# --------------------- 配置参数 ---------------------
# 使用相对路径替代绝对路径
INPUT_DIR = r"../download-ABIDE-Preprocessed-dataset/abide_i_cc200/Outputs/cpac/filt_global/rois_cc200" # 原始ROI数据
OUTPUT_DIR = r"../processed_data/rois_cc200/fc_matrices"          # 矩阵存储目录
FIGURE_DIR = r"../processed_data/rois_cc200/fc_heatmaps"         # 热图存储目录
LOG_FILE = r"../logs/rois_cc200_data_processing.log"             # 日志文件路径

# --------------------- 初始化设置 ---------------------
# 配置日志记录
logging.basicConfig(
    filename=LOG_FILE,
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)

# 确保输出目录存在
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(FIGURE_DIR, exist_ok=True)

# --------------------- 核心处理函数 ---------------------
def process_single_file(input_path, output_dir, figure_dir):
    """处理单个.1D文件生成功能连接矩阵
    
    Args:
        input_path (str): 输入文件路径
        output_dir (str): 矩阵输出目录
        figure_dir (str): 热图输出目录
    
    Returns:
        bool: 是否成功处理
    """
    try:
        # 读取时间序列数据
        time_series = np.loadtxt(input_path)
        logging.info(f"成功加载: {os.path.basename(input_path)}")

        # 数据质量检查
        
        """
        完善的错误处理：

            数据维度校验

            NaN值检测

            ROI数量验证

            异常捕获和日志记录
        """
        
        if time_series.ndim != 2:
            raise ValueError("数据维度错误，应为2维数组")
        if time_series.shape[1] != 200:
            raise ValueError(f"ROI数量应为200，当前为{time_series.shape[1]}")
        if np.isnan(time_series).any():
            raise ValueError("数据包含NaN值")

        # 计算功能连接矩阵
        correlation_measure = ConnectivityMeasure(kind='correlation')
        fc_matrix = correlation_measure.fit_transform([time_series])[0]
        
        # 将对角线值设置为略小于1，以避免Fisher Z变换时出现无穷大
        np.fill_diagonal(fc_matrix, 0.9999)

        # Fisher Z变换
        z_matrix = np.arctanh(fc_matrix)

        # 生成输出文件名
        base_name = os.path.splitext(os.path.basename(input_path))[0]
        matrix_path = os.path.join(output_dir, f"{base_name}_fc.npy")
        figure_path = os.path.join(figure_dir, f"{base_name}_heatmap.png")

        # 保存矩阵
        np.save(matrix_path, z_matrix)
        
        # # 屏蔽右上角（包括对角线）
        # mask = np.triu(np.ones_like(z_matrix), k=0)  # 生成上三角掩码
        # masked_z_matrix = np.ma.masked_where(mask, z_matrix)

        # 生成并保存热力图
        # figsize和dpi的最佳组合取决于具体需求:
        # - 对于116x116的ROI矩阵:
        #   - 8x8英寸 + 100dpi = 800x800像素 (较小文件，适合网页)
        #   - 8x8英寸 + 150dpi = 1200x1200像素 (平衡质量和大小)
        plt.figure(figsize=(4, 4))  # 增加图像尺寸以提高清晰度
        plt.imshow(matrix_path, cmap='YlGnBu', vmin=-1, vmax=1, interpolation='none')
#         plt.colorbar()  # 右侧的热力条
#         plt.title(f"Functional Connectivity: {base_name}")  # 标签
#         plt.axis('off')  # 刻度尺
        # 隐藏坐标轴边框
        plt.gca().spines[:].set_visible(False)
        
        # 使用150dpi提供良好的质量和文件大小平衡
        plt.savefig(figure_path, bbox_inches='tight', dpi=150, transparent=True)
        plt.close()

        logging.info(f"成功处理: {base_name}")
        return True

    except Exception as e:
        logging.error(f"处理失败 {os.path.basename(input_path)}: {str(e)}")
        return False


# --------------------- 批量处理主程序 ---------------------
if __name__ == "__main__":
    logging.info("========== 开始批量处理 ==========")
    
    processed_count = 0
    error_count = 0

    # 遍历输入目录
    for filename in os.listdir(INPUT_DIR):
        if not filename.endswith(".1D"):
            continue

        input_path = os.path.join(INPUT_DIR, filename)
        
        # 处理单个文件
        if process_single_file(input_path, OUTPUT_DIR, FIGURE_DIR):
            processed_count += 1
        else:
            error_count += 1

    # 生成总结报告
    logging.info("\n========== 处理完成 ==========")
    logging.info(f"总处理文件: {processed_count + error_count}")
    logging.info(f"成功处理: {processed_count}")
    logging.info(f"失败文件: {error_count}")
    print(f"处理完成！详细信息请查看日志文件：{LOG_FILE}") 