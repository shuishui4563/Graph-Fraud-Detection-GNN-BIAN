import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, MessagePassing
from torch_geometric.data import Data
from torch_geometric.utils import degree, subgraph, sort_edge_index
from torch_geometric.transforms import LineGraph
from torch_geometric.sampler import NodeSamplerInput  # 子图抽样核心工具
from torch_geometric.loader import NeighborLoader
import math
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from utils import build_graph_from_csv
from sklearn.model_selection import train_test_split
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm


# --------------------------- 线图构建（PyG 2.7.0 兼容） ---------------------------
def build_line_graph(edge_index, force_directed=True, device='cpu'):
    num_edges = edge_index.shape[1]
    if num_edges == 0:
        return torch.empty((2, 0), dtype=torch.long, device=device), None

    src, dst = edge_index[0].to(device), edge_index[1].to(device)
    line_edges = []

    # 单条边遍历，确保维度匹配（1D张量操作）
    for edge_idx in range(num_edges):
        target_node = dst[edge_idx]
        # 找到所有以target_node为起点的边（邻居边）
        neighbor_edge_indices = torch.where(src == target_node)[0]
        # 过滤当前边自身（1D vs 0D，维度匹配）
        valid_neighbors = neighbor_edge_indices[neighbor_edge_indices != edge_idx]
        line_edges.extend([[edge_idx, neighbor_idx.item()] for neighbor_idx in valid_neighbors])

    # 无向图补充反向边
    if not force_directed and line_edges:
        reverse_edges = [[j, i] for i, j in line_edges]
        line_edges += reverse_edges

    if not line_edges:
        return torch.empty((2, 0), dtype=torch.long, device=device), None

    line_edge_index = torch.tensor(line_edges, dtype=torch.long, device=device).t().contiguous()
    return line_edge_index, None


# --------------------------- 核心工具函数（替代return_e_id） ---------------------------
def get_subgraph_e_id(full_edge_index, subgraph_edge_index, subgraph_node_orig_ids, device='cpu'):
    """
    手动推导子图边对应的原始图边ID（PyG 2.7.0 替代return_e_id）
    参数：
        full_edge_index: 原始图的边索引 (2, E)
        subgraph_edge_index: 子图的边索引（重编号）(2, E_sub)
        subgraph_node_orig_ids: 子图节点对应的原始ID (N_sub,)
    返回：
        subgraph_e_id: 子图边对应的原始图边ID (E_sub,)
    """
    # 1. 构建子图重编号 -> 原始ID的映射
    node_id_map = {sub_idx: orig_id.item() for sub_idx, orig_id in enumerate(subgraph_node_orig_ids)}

    # 2. 将子图边索引从“重编号”转换为“原始ID”
    sub_src = [node_id_map[int(i)] for i in subgraph_edge_index[0].cpu().numpy()]
    sub_dst = [node_id_map[int(i)] for i in subgraph_edge_index[1].cpu().numpy()]

    # 3. 在原始图中查找对应的边ID
    full_src = full_edge_index[0].cpu().numpy()
    full_dst = full_edge_index[1].cpu().numpy()
    subgraph_e_id = []

    for s, d in zip(sub_src, sub_dst):
        # 找到原始图中所有 (s,d) 边的索引
        match_mask = (full_src == s) & (full_dst == d)
        match_indices = np.where(match_mask)[0]
        if len(match_indices) > 0:
            subgraph_e_id.append(match_indices[0])  # 取第一个匹配项（无向图可忽略顺序）

    # 转换为张量并移到指定设备
    return torch.tensor(subgraph_e_id, dtype=torch.long, device=device)


# --------------------------- 新增工具函数：全局ID→局部ID映射 ---------------------------
def map_global_to_local(global_ids, local_node_ids, device='cpu'):
    """
    将全局节点ID转换为子图内的局部ID
    参数：
        global_ids: 全局节点ID张量 (任意形状)
        local_node_ids: 子图节点的全局ID列表 (N_sub,)
    返回：
        local_ids: 转换后的局部ID张量（超出范围的设为-1）
    """
    # 构建全局ID→局部ID的映射字典
    global_to_local = {g_id.item(): l_id for l_id, g_id in enumerate(local_node_ids)}
    # 向量化转换（避免循环）
    global_ids_np = global_ids.cpu().numpy()
    local_ids_np = np.array([global_to_local.get(g, -1) for g in global_ids_np.flatten()]).reshape(global_ids.shape)
    # 转换为张量并移到设备
    local_ids = torch.tensor(local_ids_np, dtype=torch.long, device=device)
    return local_ids


class TemporalEncoding(nn.Module):
    """时间编码模块（论文3.3.2）：Fourier级数编码，与交叉相关理论对应"""

    def __init__(self, d_model, max_len=10000):
        super().__init__()
        self.d_model = d_model
        # 预计算频率基（论文公式：sin/cos编码）
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(max_len) / d_model))
        self.register_buffer('div_term', div_term)

    def forward(self, ts):
        """
        Args:
            ts: 时间戳张量 (num_edges,)
        Returns:
            时间编码特征 (num_edges, d_model)
        """
        ts = ts.unsqueeze(-1)  # (num_edges, 1)
        pe = torch.zeros(ts.shape[:-1] + (self.d_model,), device=ts.device)
        pe[..., 0::2] = torch.cos(ts * self.div_term[:self.d_model // 2])
        pe[..., 1::2] = torch.sin(ts * self.div_term[:self.d_model // 2])
        return pe / math.sqrt(self.d_model)  # 归一化（论文附录证明要求）


class EdgeRepresentationLearner(nn.Module):
    """邻边表示学习模块（论文3.3）：子图线图上的GAT/TGAT"""

    def __init__(self, edge_dim, hidden_dim, num_heads=2, use_temporal=True):
        super().__init__()
        self.use_temporal = use_temporal
        self.edge_type_emb = nn.Embedding(edge_dim, hidden_dim)
        self.temp_enc = TemporalEncoding(hidden_dim) if use_temporal else None
        self.temp_fc = nn.Linear(hidden_dim, hidden_dim) if use_temporal else None

        self.line_gat1 = GATConv(
            in_channels=hidden_dim,
            out_channels=hidden_dim // num_heads,
            heads=num_heads,
            concat=True,
            dropout=0.2
        )
        self.line_gat2 = GATConv(
            in_channels=hidden_dim,
            out_channels=hidden_dim // num_heads,
            heads=num_heads,
            concat=True,
            dropout=0.2
        )

    def forward(self, edge_attr, edge_ts, edge_index, device):
        """
        适配子图抽样：仅处理当前批次子图的边
        Args:
            edge_attr: 边类型 (num_total_edges,) → 子图中为 (num_subgraph_edges,)
            edge_ts: 边时间戳 (num_total_edges,) → 子图中为 (num_subgraph_edges,)
            edge_index: 子图边索引 (2, num_subgraph_edges)
        Returns:
            Z_e: 子图边表示 (num_subgraph_edges, hidden_dim)
        """
        # 空值兼容
        if edge_attr.numel() == 0:
            return torch.empty((0, self.edge_type_emb.embedding_dim), device=device)

        # 标准化维度+索引范围限制
        edge_attr = edge_attr.flatten().long()
        max_valid_idx = self.edge_type_emb.num_embeddings - 1
        edge_attr = edge_attr.clamp(0, max_valid_idx)
        valid_attr_mask = (edge_attr >= 0) & (edge_attr <= max_valid_idx)
        edge_attr = edge_attr[valid_attr_mask]

        # 同步过滤时间特征和边索引
        edge_ts = edge_ts.flatten()[valid_attr_mask] if edge_ts.numel() > 0 else torch.tensor([], device=device)
        if edge_index.shape[1] == len(valid_attr_mask):
            edge_index = edge_index[:, valid_attr_mask]

        if edge_attr.numel() == 0:
            return torch.empty((0, self.edge_type_emb.embedding_dim), device=device)

        # Embedding查找（绝对合法）
        edge_feat = self.edge_type_emb(edge_attr.to(device))

        # 时间特征融合
        if self.use_temporal and edge_ts.numel() > 0:
            temp_feat = self.temp_enc(edge_ts.to(device))
            temp_feat = self.temp_fc(temp_feat)
            if temp_feat.shape[1] != edge_feat.shape[1]:
                temp_feat = temp_feat[:, :edge_feat.shape[1]]
            if temp_feat.shape[0] != edge_feat.shape[0]:
                min_len = min(temp_feat.shape[0], edge_feat.shape[0])
                edge_feat = edge_feat[:min_len]
                temp_feat = temp_feat[:min_len]
            edge_feat = edge_feat + temp_feat

        edge_feat = F.relu(edge_feat)

        # 线图构建与GAT前向
        line_edge_index, _ = build_line_graph(edge_index, force_directed=True, device=device)
        if line_edge_index.shape[1] == 0:
            return edge_feat

        # 维度对齐
        if edge_feat.shape[0] < line_edge_index.max().item() + 1:
            pad_len = line_edge_index.max().item() + 1 - edge_feat.shape[0]
            edge_feat = F.pad(edge_feat, (0, 0, 0, pad_len))

        Z_e = self.line_gat1(x=edge_feat, edge_index=line_edge_index)
        Z_e = F.relu(Z_e)
        Z_e = self.line_gat2(x=Z_e, edge_index=line_edge_index)
        Z_e = F.relu(Z_e)

        return Z_e


class ETNConv(MessagePassing):
    """Edge-To-Node卷积层（论文3.4）：子图级边→节点聚合"""

    """Edge-To-Node卷积（空值兼容+索引范围防护）"""

    def __init__(self, edge_hidden_dim, node_hidden_dim, aggr='add'):
        super().__init__(aggr=aggr)
        self.proj = nn.Linear(edge_hidden_dim, node_hidden_dim)
        self.activation = nn.ReLU()

    def forward(self, Z_e, edge_index, num_subgraph_nodes, device='cpu'):
        if Z_e.numel() == 0:
            return torch.empty((num_subgraph_nodes, self.proj.out_features), device=device)

        Z_e_proj = self.proj(Z_e.to(device))

        # ========== 核心修复1：强制限制edge_index在子图范围内 ==========
        row, col = edge_index
        # 1. 截断超出范围的索引
        row = row.clamp(0, num_subgraph_nodes - 1)
        col = col.clamp(0, num_subgraph_nodes - 1)
        # 2. 过滤无效索引（避免-1等非法值）
        valid_mask = (row >= 0) & (row < num_subgraph_nodes) & (col >= 0) & (col < num_subgraph_nodes)
        row = row[valid_mask]
        col = col[valid_mask]
        # 3. 重新构建合法的edge_index
        edge_index_valid = torch.stack([row, col], dim=0)

        # ========== 核心修复2：度矩阵计算（基于合法索引） ==========
        deg = degree(row, num_nodes=num_subgraph_nodes, dtype=Z_e_proj.dtype, device=device)
        deg_inv = deg.pow(-1)
        deg_inv[deg_inv == float('inf')] = 0

        # ========== 兼容空边情况 ==========
        if edge_index_valid.shape[1] == 0:
            return torch.zeros((num_subgraph_nodes, self.proj.out_features), device=device)

        Z_e_merged = self.propagate(edge_index_valid, x=Z_e_proj, deg_inv=deg_inv)
        Z_e_merged = self.activation(Z_e_merged)

        return Z_e_merged

    def message(self, x_j):
        return x_j

    def update(self, aggr_out, deg_inv):
        return deg_inv.unsqueeze(-1) * aggr_out


class BIAN(nn.Module):
    """BIAN模型（含NeighborSampler子图抽样适配）"""

    def __init__(self, config):
        super().__init__()
        self.config = config

        self.node_emb = nn.Linear(config.node_input_dim, config.node_hidden_dim)
        self.node_dropout = nn.Dropout(config.dropout)

        self.edge_learner = EdgeRepresentationLearner(
            edge_dim=config.num_edge_types,
            hidden_dim=config.edge_hidden_dim,
            num_heads=config.num_heads,
            use_temporal=config.use_temporal
        )

        self.etn_conv = ETNConv(
            edge_hidden_dim=config.edge_hidden_dim,
            node_hidden_dim=config.node_hidden_dim
        )

        self.fusion_attn = nn.MultiheadAttention(
            embed_dim=config.node_hidden_dim,
            num_heads=config.num_heads,
            batch_first=True,
            dropout=config.dropout
        )

        self.classifier = nn.Sequential(
            nn.Linear(config.node_hidden_dim * 2, config.node_hidden_dim),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.node_hidden_dim, 2)
        )

    def forward(self, batch, data, device='cpu'):
        """
        核心修改：用手动推导的subgraph_e_id替代batch.e_id + 全局ID→局部ID映射
        """
        # 1. 基础数据提取与校验
        if not hasattr(batch, 'x') or batch.x.numel() == 0:
            return torch.tensor([], device=device), torch.tensor([], device=device)
        subgraph_x = batch.x.to(device)
        subgraph_edge_index = batch.edge_index.to(device) if hasattr(batch, 'edge_index') else torch.empty((2, 0),
                                                                                                           device=device)
        subgraph_y = batch.y.to(device) if hasattr(batch, 'y') else torch.tensor([], device=device)
        batch_size = batch.batch_size if hasattr(batch, 'batch_size') else 0
        subgraph_node_orig_ids = batch.n_id.to(device) if hasattr(batch, 'n_id') else torch.tensor([], device=device)

        # 2. 手动推导子图边对应的原始ID（替代return_e_id）
        if subgraph_node_orig_ids.numel() == 0 or subgraph_edge_index.shape[1] == 0:
            return torch.tensor([], device=device), torch.tensor([], device=device)

        subgraph_e_id = get_subgraph_e_id(
            full_edge_index=data.edge_index,
            subgraph_edge_index=subgraph_edge_index,
            subgraph_node_orig_ids=subgraph_node_orig_ids,
            device=device
        )

        # 过滤无效的边ID
        valid_e_mask = (subgraph_e_id >= 0) & (subgraph_e_id < data.edge_type.shape[0])
        subgraph_e_id = subgraph_e_id[valid_e_mask]
        if subgraph_edge_index.shape[1] == len(valid_e_mask):
            subgraph_edge_index = subgraph_edge_index[:, valid_e_mask]

        if len(subgraph_e_id) == 0:
            return torch.tensor([], device=device), torch.tensor([], device=device)

        # 3. 提取合法的边特征
        subgraph_edge_type = data.edge_type[subgraph_e_id].to(device)
        subgraph_edge_ts = data.edge_ts[subgraph_e_id].to(device)

        # 额外防护：限制边类型范围
        subgraph_edge_type = subgraph_edge_type.clamp(1, self.config.num_edge_types - 1)

        num_subgraph_nodes = subgraph_x.shape[0]

        # ========== 核心修复3：将subgraph_edge_index从全局ID转为局部ID ==========
        # 转换源节点
        subgraph_edge_index[0] = map_global_to_local(
            subgraph_edge_index[0],
            subgraph_node_orig_ids,
            device=device
        )
        # 转换目标节点
        subgraph_edge_index[1] = map_global_to_local(
            subgraph_edge_index[1],
            subgraph_node_orig_ids,
            device=device
        )
        # 过滤转换后的无效索引（-1）
        valid_edge_mask = (subgraph_edge_index[0] != -1) & (subgraph_edge_index[1] != -1)
        subgraph_edge_index = subgraph_edge_index[:, valid_edge_mask]
        # 同步过滤边特征（保证维度匹配）
        subgraph_edge_type = subgraph_edge_type[valid_edge_mask] if len(valid_edge_mask) == len(
            subgraph_edge_type) else subgraph_edge_type[:subgraph_edge_index.shape[1]]
        subgraph_edge_ts = subgraph_edge_ts[valid_edge_mask] if len(valid_edge_mask) == len(
            subgraph_edge_ts) else subgraph_edge_ts[:subgraph_edge_index.shape[1]]

        # 4. 节点特征编码
        if subgraph_x.shape[1] != self.config.node_input_dim:
            subgraph_x = F.pad(subgraph_x, (0, self.config.node_input_dim - subgraph_x.shape[1])) if subgraph_x.shape[
                                                                                                         1] < self.config.node_input_dim else \
            subgraph_x[:, :self.config.node_input_dim]

        Z_n = self.node_emb(subgraph_x)
        Z_n = self.node_dropout(Z_n)
        Z_n = F.relu(Z_n)

        # 5. 边表示学习
        Z_e = self.edge_learner(
            edge_attr=subgraph_edge_type,
            edge_ts=subgraph_edge_ts,
            edge_index=subgraph_edge_index,
            device=device
        )

        # 6. ETNConv聚合（此时edge_index已是局部ID，且ETNConv内有二次校验）
        Z_e_merged = self.etn_conv(Z_e, subgraph_edge_index, num_subgraph_nodes, device=device)

        # 7. 核心节点过滤
        if subgraph_y.numel() == 0:
            return torch.tensor([], device=device), torch.tensor([], device=device)

        subgraph_y_1d = subgraph_y.flatten()[:num_subgraph_nodes]
        core_mask = torch.arange(num_subgraph_nodes, device=device) < batch_size
        non_bg_mask = (subgraph_y_1d != 2)
        core_non_bg_mask = core_mask & non_bg_mask

        if not core_non_bg_mask.any():
            return torch.tensor([], device=device), torch.tensor([], device=device)

        # 8. 特征融合

        Z_n_filtered = Z_n[core_non_bg_mask]
        Z_e_merged_filtered = Z_e_merged[core_non_bg_mask]

        # 维度对齐
        Z_n_filtered = Z_n_filtered[:, :self.config.node_hidden_dim] if Z_n_filtered.shape[
                                                                            1] > self.config.node_hidden_dim else Z_n_filtered
        Z_e_merged_filtered = Z_e_merged_filtered[:, :self.config.node_hidden_dim] if Z_e_merged_filtered.shape[
                                                                                          1] > self.config.node_hidden_dim else Z_e_merged_filtered

        # 补全维度（避免维度不足）
        if Z_n_filtered.shape[1] < self.config.node_hidden_dim:
            Z_n_filtered = F.pad(Z_n_filtered, (0, self.config.node_hidden_dim - Z_n_filtered.shape[1]))
        if Z_e_merged_filtered.shape[1] < self.config.node_hidden_dim:
            Z_e_merged_filtered = F.pad(Z_e_merged_filtered,
                                        (0, self.config.node_hidden_dim - Z_e_merged_filtered.shape[1]))

        Z_n_reshaped = Z_n_filtered.unsqueeze(0)
        Z_e_reshaped = Z_e_merged_filtered.unsqueeze(0)

        try:
            attn_output, _ = self.fusion_attn(Z_e_reshaped, Z_n_reshaped, Z_n_reshaped)
        except Exception as e:
            print(f"Attention fusion error: {e}, fallback to direct concat")
            attn_output = Z_e_reshaped

        Z_fused = torch.cat([Z_n_filtered, attn_output.squeeze(0)], dim=-1)

        # 9. 分类预测
        logits = self.classifier(Z_fused)
        true_labels = subgraph_y[core_non_bg_mask].clamp(0, 1)

        return logits, true_labels


# --------------------------- 配置类（适配大规模图） ---------------------------
class BIANConfig:
    node_input_dim = 17  # 节点属性维度（论文DGraph为17维）
    node_hidden_dim = 32  # 节点隐藏层维度（论文最优64/128）
    edge_hidden_dim = 32  # 边隐藏层维度（与节点隐藏层一致）
    train_ratio = 0.7  # 训练集占比
    random_state = 42  # 随机种子
    num_edge_types = 12  # 边类型1-11
    num_heads = 2  # GAT注意力头数（论文默认）
    use_temporal = True  # 启用时间戳特征
    dropout = 0.3  # Dropout概率（论文消融实验验证0.3最优）
    learning_rate = 1e-3  # 学习率（Adam优化器）
    weight_decay = 1e-5  # 权重衰减（防止过拟合）
    batch_size = 256  # 核心节点批次大小（论文用32G GPU，可设256~512）
    num_neighbors = [10, 10]  # 2-hop邻域采样数（论文：每层最大10个邻居）
    epochs = 50  # 训练轮数


# --------------------------- 数据预处理（适配NeighborSampler） ---------------------------
def prepare_data(raw_data, config):
    """
    准备PyG数据对象，确保边索引排序（NeighborSampler要求）
    Args:
        raw_data: 原始数据字典
            - x: 节点属性 (num_nodes, node_input_dim)
            - edge_index: 边索引 (2, num_edges)
            - edge_type: 边类型 (num_edges,)
            - edge_ts: 边时间戳 (num_edges,)
            - y: 节点标签 (num_nodes,) → 0=正常，1=欺诈，2=背景
    Returns:
        data: 排序后的PyG Data对象
    """
    # 排序边索引（NeighborSampler要求边索引按目标节点排序）
    edge_index, edge_attr = sort_edge_index(
        edge_index=raw_data['edge_index'],
        edge_attr=torch.stack([raw_data['edge_type'], raw_data['edge_ts']], dim=1),
        sort_by_row=False  # 按目标节点（col）排序
    )
    edge_type = edge_attr[:, 0].long()
    edge_ts = edge_attr[:, 1]

    # 标签统一：确保背景节点为2
    y = raw_data['y'].clone().flatten()
    y[(y == 3) | (y == 2)] = 2  # 背景节点
    y[y == 1] = 1  # 欺诈
    y[y == 0] = 0  # 正常

    data = Data(
        x=raw_data['x'],
        edge_index=edge_index,
        edge_type=edge_type,
        edge_ts=edge_ts,
        y=y
    )

    # 3. 提取非背景节点（仅这些节点参与训练/测试划分）
    non_bg_nodes = torch.where(data.y != 2)[0].cpu().numpy()
    non_bg_labels = data.y[non_bg_nodes].cpu().numpy()  # 0=正常，1=欺诈

    # 4. 分层随机划分（保持欺诈节点比例，避免数据分布偏移）
    train_nodes, test_nodes = train_test_split(
        non_bg_nodes,
        train_size=config.train_ratio,
        random_state=config.random_state,
        stratify=non_bg_labels  # 分层抽样：关键！保证训练/测试集欺诈节点比例一致
    )

    # 转回tensor
    train_core_nodes = torch.tensor(train_nodes, dtype=torch.long)
    test_core_nodes = torch.tensor(test_nodes, dtype=torch.long)

    return data, train_core_nodes, test_core_nodes


# --------------------------- 训练/评估函数（子图抽样适配） ---------------------------
def train_epoch(model, data, loader, criterion, optimizer, device):
    """单轮训练（基于子图抽样）"""
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    global_step = 0
    for batch in loader:
        # 前向传播
        optimizer.zero_grad(set_to_none=True)
        logits, true_labels = model(batch, data, device=device)

        # 跳过无有效节点的批次
        if logits.shape[0] == 0:
            continue

        # 计算损失（加权交叉熵，适配不平衡数据）
        loss = criterion(logits, true_labels)
        loss.backward()
        optimizer.step()

        # 统计指标
        total_loss += loss.item() * logits.shape[0]
        pred = logits.argmax(dim=1)
        total_correct += int((pred == true_labels).sum())
        total_samples += logits.shape[0]
        acc = total_correct / total_samples
        # 1. 基础指标：损失、准确率
        writer.add_scalar('Train/Batch_Loss', loss.item(), global_step)
        writer.add_scalar('Train/Batch_Acc', acc, global_step)
        # 2. 图专属指标：批次节点数、边数、采样深度
        writer.add_scalar('Graph/Batch_Nodes', batch.x.shape[0], global_step)  # 采样总节点数
        writer.add_scalar('Graph/Batch_Edges', batch.edge_index.shape[1], global_step)  # 采样总边数
        global_step += 1

    if total_samples == 0:
        return 0.0, 0.0
    avg_loss = total_loss / total_samples
    avg_acc = total_correct / total_samples
    # 进度条实时显示批次指标
    train_pbar.set_postfix({
        'batch_loss': f'{avg_loss:.4f}',
        'batch_acc': f'{avg_acc:.4f}',
        'global_step': global_step
    })
    return avg_loss, avg_acc


@torch.no_grad()
def evaluate(model, data, loader, criterion, device):
    """评估（基于子图抽样，计算AUROC）"""
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_trues = []

    for batch in loader:
        logits, true_labels = model(batch_data)
        if logits.shape[0] == 0:
            continue

        # 损失统计
        loss = criterion(logits, true_labels)
        total_loss += loss.item() * logits.shape[0]

        # 保存预测概率和真实标签（用于AUROC）
        fraud_probs = F.softmax(logits, dim=1)[:, 1]  # 欺诈类概率
        all_preds.append(fraud_probs.cpu())
        all_trues.append(true_labels.cpu())

        # 释放内存
        del batch, logits, true_labels, loss
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
    # 计算指标
    if len(all_preds) == 0:
        return 0.0, 0.0, 0.0
    total_samples = sum([p.shape[0] for p in all_preds])
    avg_loss = total_loss / total_samples

    all_preds = torch.cat(all_preds).numpy()
    all_trues = torch.cat(all_trues).numpy()
    avg_acc = (all_preds.argmax(axis=1) == all_trues).mean()
    auroc = roc_auc_score(all_trues, all_preds)

    # ===================== 关键：记录epoch级验证指标 =====================
    writer.add_scalar('Val/Epoch_Loss', avg_loss, epoch)
    writer.add_scalar('Val/Epoch_Acc', avg_acc, epoch)
    writer.add_scalar('Val/Epoch_AUROC', auroc, epoch)
    return avg_loss, avg_acc, auroc


# --------------------------- 主函数（子图抽样训练示例） ---------------------------
if __name__ == "__main__":
    # 设备配置
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    # 日志路径：按时间/模型命名，避免覆盖
    writer = SummaryWriter(log_dir='./logs/bian_model_v3')

    # 1. 初始化配置
    config = BIANConfig()
    torch.manual_seed(config.random_state)  # 固定随机种子，确保结果可复现
    # np.random.seed(config.random_state)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(config.random_state)
        torch.cuda.manual_seed_all(config.random_state)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    # 2. 模拟大规模业务数据（适配DGraph规模：370万节点，430万边）
    DATA_CSV = "/workspace/data/dgraphfin.npz"
    raw_data = build_graph_from_csv(DATA_CSV)

    # 3. 数据预处理（排序边索引，适配NeighborSampler）
    data, train_core_nodes, test_core_nodes = prepare_data(raw_data, config)
    data = data.to(device)

    # 打印划分信息
    print(f"\n数据集划分结果：")
    print(f"总非背景节点数：{len(train_core_nodes) + len(test_core_nodes)}")
    print(f"训练集核心节点数：{len(train_core_nodes)} (占比{config.train_ratio:.1f})")
    print(f"测试集核心节点数：{len(test_core_nodes)} (占比{1 - config.train_ratio:.1f})")

    # 验证分层抽样效果
    train_labels = data.y[train_core_nodes].cpu().numpy()
    test_labels = data.y[test_core_nodes].cpu().numpy()
    train_fraud_ratio = (train_labels == 1).sum() / len(train_labels)
    test_fraud_ratio = (test_labels == 1).sum() / len(test_labels)
    print(f"训练集欺诈节点比例：{train_fraud_ratio:.4f}")
    print(f"测试集欺诈节点比例：{test_fraud_ratio:.4f}")

    # 4. 构建NeighborSampler（子图抽样，论文核心训练方式）
    # 训练集：非背景节点作为核心节点（背景节点不参与训练）

    train_loader = NeighborLoader(
        data,
        num_neighbors=config.num_neighbors,  # 2-hop邻域采样数
        input_nodes=train_core_nodes.to(device),  # 仅对非背景节点抽样
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=2,
        # persistent_workers=False,
        pin_memory=False
    )

    # 测试集：复用训练集核心节点（实际中需划分train/test core nodes）
    test_loader = NeighborLoader(
        data,
        input_nodes=test_core_nodes.to(device),
        num_neighbors=config.num_neighbors,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=2,
        # persistent_workers=False,
        pin_memory=False
    )

    # 5. 初始化模型、优化器、损失函数
    model = BIAN(config).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
        foreach=False
    )
    # 加权交叉熵
    train_class_counts = [
        (data.y[train_core_nodes] == 0).sum().cpu().item(),
        (data.y[train_core_nodes] == 1).sum().cpu().item()
    ]
    class_weights = torch.tensor([
        1.0, train_class_counts[0] / train_class_counts[1]
    ], device=device, dtype=torch.float32)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    # 6. 训练与评估
    best_auroc = 0.0
    for epoch in range(config.epochs):
        train_pbar = tqdm(train_loader, desc=f'Epoch {epoch + 1}/{config.epochs}', unit='batch')
        train_loss, train_acc = train_epoch(model, data, train_loader, criterion, optimizer, device)
        writer.add_scalar('Train/Epoch_Loss', train_loss, epoch)
        writer.add_scalar('Train/Epoch_Acc', train_acc, epoch)
        test_loss, test_acc, test_auroc = evaluate(model, data, test_loader, criterion, device)

        # 打印epoch汇总信息
        print(
            f'Epoch {epoch + 1} | Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | Val Loss: {test_loss:.4f} | Val Acc: {test_acc:.4f} | Val AUROC: {test_auroc:.4f}')

        # 保存最优模型
        if test_auroc > best_auroc:
            best_auroc = test_auroc
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_core_nodes': train_core_nodes,
                'test_core_nodes': test_core_nodes,
                'best_auroc': best_auroc
            }, "bian_best_model_with_sampler.pth")

        print(f"Epoch {epoch + 1:2d}/{config.epochs} "
              f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | "
              f"Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.4f} | "
              f"Test AUROC: {test_auroc:.4f} | Best AUROC: {best_auroc:.4f}")
        # 释放显存
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
    # 关闭数据加载器（释放资源）
    train_loader.shutdown()
    test_loader.shutdown()
    writer.close()