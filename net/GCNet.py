import torch
import torch.nn as nn
import torch.nn.functional as F


class GraphConvolution(nn.Module):
    """
    简单的图卷积层
    """

    def __init__(self, in_features, out_features, bias=True):
        super(GraphConvolution, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(
            torch.FloatTensor(in_features, out_features))
        if bias:
            self.bias = nn.Parameter(torch.FloatTensor(out_features))
        else:
            self.register_parameter('bias', None)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, input, adj):
        """
        :param input: 节点特征 [batch_size, num_nodes, in_features]
        :param adj: 邻接矩阵 [batch_size, num_nodes, num_nodes]
        :return: 更新后的节点特征
        """
        support = torch.matmul(
            input, self.weight)  # [batch_size, num_nodes, out_features]
        # [batch_size, num_nodes, out_features]
        output = torch.matmul(adj, support)
        if self.bias is not None:
            return output + self.bias
        else:
            return output


class GCNet(nn.Module):
    """
    用于功能性连接矩阵的图卷积网络
    """

    def __init__(self, num_nodes=200, hidden_dim=64, num_classes=2, dropout=0.5):
        super(GCNet, self).__init__()

        # 节点数量和特征维度
        self.num_nodes = num_nodes
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes

        # 图卷积层
        self.gc1 = GraphConvolution(1, hidden_dim)
        self.gc2 = GraphConvolution(hidden_dim, hidden_dim)

        # Batch Normalization
        self.bn1 = nn.BatchNorm1d(num_nodes)
        self.bn2 = nn.BatchNorm1d(num_nodes)

        # 全连接层
        self.fc1 = nn.Linear(num_nodes * hidden_dim, 128)
        self.fc2 = nn.Linear(128, num_classes)

        # Dropout
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        """
        :param x: 输入的功能性连接矩阵 [batch_size, 1, num_nodes, num_nodes]
        :return: 分类结果
        """
        batch_size = x.size(0)

        # 提取邻接矩阵 (连接矩阵)
        adj = x.squeeze(1)  # [batch_size, num_nodes, num_nodes]

        # 归一化邻接矩阵 (可选，但通常对GCN有帮助)
        adj = F.normalize(adj, p=1, dim=2)

        # 创建初始节点特征 (每个节点初始只有一个特征)
        features = torch.ones(batch_size, self.num_nodes, 1).to(x.device)

        # 第一个图卷积层
        x = self.gc1(features, adj)  # [batch_size, num_nodes, hidden_dim]
        x = x.transpose(1, 2)  # 转置以适应BatchNorm1d
        x = self.bn1(x)
        x = x.transpose(1, 2)  # 转置回来
        x = F.relu(x)
        x = self.dropout(x)

        # 第二个图卷积层
        x = self.gc2(x, adj)  # [batch_size, num_nodes, hidden_dim]
        x = x.transpose(1, 2)  # 转置以适应BatchNorm1d
        x = self.bn2(x)
        x = x.transpose(1, 2)  # 转置回来
        x = F.relu(x)

        # 全局平均池化 (可选)
        # x = torch.mean(x, dim=1)  # [batch_size, hidden_dim]

        # 展平
        x = x.reshape(batch_size, -1)  # [batch_size, num_nodes * hidden_dim]

        # 全连接层
        x = self.fc1(x)  # [batch_size, 128]
        x = F.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)  # [batch_size, num_classes]

        return x


def get_gcn_model(num_nodes=200, hidden_dim=64, num_classes=2, dropout=0.5):
    """
    获取GCN模型实例
    :param num_nodes: 节点数量 (默认200，对应200x200的功能性连接矩阵)
    :param hidden_dim: 隐藏层维度
    :param num_classes: 类别数量 (默认2，二分类任务)
    :param dropout: Dropout比率
    :return: GCN模型实例
    """
    model = GCNet(num_nodes, hidden_dim, num_classes, dropout)
    return model
