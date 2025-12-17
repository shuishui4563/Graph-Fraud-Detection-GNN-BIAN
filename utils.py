# encoding=utf-8
"""
author:ouyangbina
data:2025/12/15
相关数据处理等函数
"""
import torch
import numpy as np
import pandas as pd
from torch_geometric.data import Data


def build_graph_from_csv(
        data_csv_path: str,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
) -> Data:
    """
    从CSV文件构建PyG Data对象（适配BIAN模型）
    :param data_csv_path: 所有数据csv文件
    :return: PyG Data对象（包含x, edge_index, edge_attr, edge_timestamp, y）
    """
    # ===================== 1. 读取节点数据 =====================
    data = np.load(data_csv_path)
    node_array = data['x']
    node_feat_cols = None
    # 默认特征列（适配DGraph的17维节点特征）
    if node_feat_cols is None:
        node_feat_cols = [f"feat_{i}" for i in range(17)]

    # （1）节点特征：[num_nodes, 17]
    # 确保节点按ID升序排列（避免索引混乱）
    node_df = pd.DataFrame(node_array, columns=node_feat_cols)
    node_id_col = None
    if node_id_col is not None:
        node_df = node_df.sort_values(by=node_id_col).reset_index(drop=True)
    else:
        node_id_col = 'id'
        node_df['id'] = node_df.index
    x = torch.tensor(node_df[node_feat_cols].values, dtype=torch.float32).to(device)

    # （2）节点标签（欺诈/正常）：[num_nodes]
    node_lable_data = pd.DataFrame(data['y'], columns=['label'])
    y = torch.tensor(node_lable_data.values, dtype=torch.long).to(device)

    # （3）节点ID映射（确保节点ID连续，适配PyG索引）
    node_id_map = {node_id: idx for idx, node_id in enumerate(node_df[node_id_col].values)}
    num_nodes = len(node_id_map)

    # ===================== 2. 读取边数据 =====================
    edge_df = pd.DataFrame(data['edge_index'], columns=['src', 'dst'])
    # 默认特征列（适配DGraph的4维边特征）

    # （1）边索引：[2, num_edges]（PyG要求格式：src行、dst行）
    edge_src_col = 'src'
    edge_dst_col = 'dst'
    # 映射边的起点/终点ID到连续索引
    edge_df["src_idx"] = edge_df[edge_src_col].map(node_id_map)
    edge_df["dst_idx"] = edge_df[edge_dst_col].map(node_id_map)
    # 过滤掉无效边（起点/终点不在节点列表中）
    edge_df = edge_df.dropna(subset=["src_idx", "dst_idx"])
    edge_index = torch.tensor(
        [edge_df["src_idx"].values, edge_df["dst_idx"].values],
        dtype=torch.long
    ).to(device)

    # （2）边特征：[num_edges, 1]
    edge_attr = torch.tensor(data['edge_type'], dtype=torch.float32).to(device)

    # （3）边时间戳：[num_edges, 1]
    edge_timestamp = torch.tensor(
        data['edge_timestamp'],
        dtype=torch.float32
    ).to(device)

    # ===================== 3. 构建PyG Data对象 =====================
    graph_data = Data(
        x=x,  # 节点特征 [num_nodes, 17]
        edge_index=edge_index,  # 边索引 [2, num_edges]
        edge_type=edge_attr,  # 边特征 [num_edges, 1]
        edge_ts=edge_timestamp,  # 边时间戳 [num_edges, 1]
        y=y,  # 节点标签 [num_nodes]
        num_nodes=num_nodes  # 节点总数
    )

    return graph_data


# ===================== 调用示例 =====================
if __name__ == "__main__":
    # 本地CSV文件路径（替换为你的实际路径）
    DATA_CSV = "/workspace/data/dgraphfin.npz"

    # 构建图
    graph = build_graph_from_csv(
        data_csv_path=DATA_CSV,
    )

    # 打印图信息（验证构建结果）
    print("图数据基本信息：")
    print(f"节点数: {graph.num_nodes}, 节点特征维度: {graph.x.shape}")
    print(f"边数: {graph.edge_index.shape[1]}, 边特征维度: {graph.edge_attr.shape}")
    print(f"时间戳维度: {graph.edge_timestamp.shape}")
    print(f"标签维度: {graph.y.shape}")
    print(f"欺诈样本数: {torch.sum(graph.y == 1).item()}")