import os
import shutil
import torch.nn as nn
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from tools.ABIDE_dataset import ABIDEDataset
from tools.common_tools_torchmetrics import get_net, CustomNetTrainer, get_logger
from datetime import datetime
from torch.utils.tensorboard import SummaryWriter

# 本地测试用private_config,云环境用config
if os.path.exists("private_config.py"):
    import private_config as cfg
else:
    import config as cfg

BASE_DIR = os.path.dirname(os.path.abspath(__file__))                  # 基础路径
device = torch.device("cpu")  # 强制使用 CPU


if __name__ == "__main__":
    # 网络配置
    data_dir = cfg.DATA_DIR      # 基础路径
    label_dir = cfg.LABEL_DIR    # 标签路径
    max_epoch = cfg.MAX_EPOCH    # 跑多少轮
    batch_size = cfg.BATCH_SIZE  # 每次载入多少图片
    model_path = cfg.MODEL_PATH  # 预训练模型

    # 优化器配置
    lr = cfg.LR                  # 学习率
    milestones = cfg.MILESTONES  # 学习率在第多少个epoch下降
    gamma = cfg.GAMMA            # 下降参数

    # 输出结果目录
    output_dir = cfg.LOG_DIR     # 结果保存路径
    log_name = cfg.log_name      # 日志文件路径

    # 若文件夹不存在,则创建
    os.makedirs(output_dir, exist_ok=True)

    writer = SummaryWriter(log_dir=output_dir)  # 创建tensorboard文件

    if os.path.exists("private_config.py"):
        shutil.copy("private_config.py", output_dir)  # 将当前配置文件拷贝一份到输出文件夹
    else:
        shutil.copy("config.py", output_dir)          # 将当前配置文件拷贝一份到输出文件夹

    logger = get_logger(output_dir, log_name)   # 创建日志文件

    logger.info(f'Start | Model starts training!!!\n')

    # ============================ step 1/5 数据 ============================

    # 构建数据集
    train_data = ABIDEDataset(data_dir=data_dir, label_dir=label_dir,
                              mode='train', use_augmentation=True)  # 启用数据增强
    valid_data = ABIDEDataset(data_dir=data_dir, label_dir=label_dir,
                              mode='val', use_augmentation=False)   # 验证集不使用增强

    # 构建DataLoader
    train_loader = DataLoader(dataset=train_data, batch_size=batch_size,
                              shuffle=True, num_workers=cfg.DATALOADER_WORKERS)
    valid_loader = DataLoader(dataset=valid_data, batch_size=batch_size,
                              shuffle=True, num_workers=cfg.DATALOADER_WORKERS)

    # ============================ step 2/5 模型 ============================

    custom_model = get_net(device=device, vis_model=False,
                           path_state_dict=model_path)  # 获取预训练模型,不打印模型结构
    # writer.add_graph(custom_model, input_to_model=torch.rand(1, 3, 224, 224).to(device))

    # ============================ step 3/5 损失函数 ============================
    # 定义类别权重
    # class_weights = torch.tensor([0.5, 0.5], dtype=torch.float).to(device)  # 根据类别分布设置权重
    # criterion = nn.CrossEntropyLoss(label_smoothing=0.1, weight=class_weights)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    # criterion = nn.BCEWithLogitsLoss()  # 内部集成了sigmoid

    # ============================ step 4/5 优化器 ============================

    # optimizer = torch.optim.SGD(custom_model.parameters(), lr=lr, momentum=0.9, weight_decay=1e-2)   # 优化器
    # optimizer = torch.optim.RMSprop(custom_model.parameters(), lr=1e-3, alpha=0.99, eps=1e-8, weight_decay=1e-2)
    optimizer = torch.optim.AdamW(
        custom_model.parameters(), lr=lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, gamma=gamma, milestones=milestones)  # 设置学习率下降策略

    # ============================ step 5/5 训练 ============================

    start_time = datetime.now()          # 训练开始时间
    best_models = []                     # 用于保存效果最好的模型及其指标
    save_model_num = cfg.SAVE_MODEL_NUM  # 保存效果最好的模型数量
    for epoch in range(0, max_epoch):    # 模型开始训练

        # 得到train loss, valid loss
        loss_train = CustomNetTrainer.train(
            train_loader, custom_model, criterion, optimizer, epoch, device, max_epoch, logger)
        loss_valid, valid_acc = CustomNetTrainer.valid(
            valid_loader, custom_model, criterion, epoch, device, max_epoch, logger)

        logger.info(
            f'Stage | Epoch[{epoch + 1:0>3}/{max_epoch:0>3}] Train loss:{loss_train:.8f}')
        logger.info(
            f'Stage | Epoch[{epoch + 1:0>3}/{max_epoch:0>3}] Valid loss:{loss_valid:.8f}')
        logger.info(
            f'Stage | Epoch[{epoch + 1:0>3}/{max_epoch:0>3}] LR:{optimizer.param_groups[0]["lr"]}\n')

        scheduler.step()  # 更新学习率

        # tensorboard绘制loss曲线和acc曲线
        writer.add_scalars(
            "Loss", {"train": loss_train, "valid": loss_valid}, epoch)
        writer.add_scalar("LR", optimizer.param_groups[0]['lr'], epoch)
        writer.add_scalar("ACC", valid_acc, epoch)

        if cfg.SAVE_MODEL:
            # 如果当前模型优于之前保存的最差模型或者还未保存足够数量的模型，则保存当前模型
            if len(best_models) < save_model_num or valid_acc > best_models[-1][1]:
                # 模型参数
                checkpoint = {"CustomNet": custom_model.state_dict()}
                path_checkpoint = os.path.join(
                    output_dir, f"{cfg.TAG}_{epoch+1}e_{valid_acc:.4%}.pkl")     # 模型保存路径
                # 保存模型
                torch.save(checkpoint, path_checkpoint)

                # 更新保存的模型列表
                best_models.append((path_checkpoint, valid_acc))
                # 按照mean_acc降序排序
                best_models.sort(key=lambda x: x[1], reverse=True)
                if len(best_models) > save_model_num:
                    # 如果保存的模型数量超过指定数量，则删除最差的模型
                    worst_model_path = best_models[-1][0]
                    os.remove(worst_model_path)
                    del best_models[-1]

    end_time = datetime.now()                     # 训练结束时间
    spend_time = (end_time - start_time).seconds  # 训练花费时间(s)
    logger.info(f'Final | Model training completed!!!')

    logger.info(
        f'Final | Start time: {datetime.strftime(start_time, "%Y-%m-%d %H:%M:%S")}')
    logger.info(
        f'Final | End time: {datetime.strftime(end_time, "%Y-%m-%d %H:%M:%S")}')
    logger.info(f'Final | Spend time: {spend_time}s')
    logger.info(f'Final | Best_mACC: {best_models[-1][1]:.8%}')
    logger.info(f'Final | Final epoch is {max_epoch}')
    logger.info(f'Final | Each epoch spend {spend_time/max_epoch}s')

    writer.close()  # 关闭writer
