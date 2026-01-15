"""
Dataset Loader for GCN-MHA Project

将 feature_data 中的 npz 文件加载为 PyTorch Geometric 图数据。

由于 ARFF 数据不包含五元组信息，采用论文的"会话级图"方法：
- 同一场景/时间窗口的所有流作为一个图的节点
- 使用特征相似度或随机连接创建边
- 或者将每个样本作为独立单节点图

使用方法:
    from data.dataset_loader import load_feature_dataset, create_session_graphs
    
    # 加载为单节点图列表
    graphs, labels = load_feature_dataset()
    
    # 加载为会话级图
    session_graphs = create_session_graphs()
"""

import numpy as np
import torch
from torch_geometric.data import Data, InMemoryDataset
from typing import List, Tuple, Dict, Optional
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


def load_npz_file(npz_path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    加载单个 npz 文件
    
    Args:
        npz_path: npz 文件路径
        
    Returns:
        (features, binary_labels, multi_labels)
    """
    data = np.load(npz_path)
    return data['features'], data['binary_labels'], data['multi_labels']


def load_all_npz_files(
    feature_dir: str = None,
    scenarios: Optional[List[str]] = None
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """
    加载 feature_data 目录下的所有 npz 文件
    
    Args:
        feature_dir: 特征数据目录，默认为 data/feature_data
        scenarios: 要加载的场景列表，None 表示加载所有
        
    Returns:
        (features, binary_labels, multi_labels, file_sources)
    """
    if feature_dir is None:
        feature_dir = Path(__file__).parent / "feature_data"
    else:
        feature_dir = Path(feature_dir)
    
    all_features = []
    all_binary = []
    all_multi = []
    file_sources = []
    
    for scenario_dir in sorted(feature_dir.iterdir()):
        if not scenario_dir.is_dir():
            continue
        
        scenario_name = scenario_dir.name
        if scenarios and scenario_name not in scenarios:
            continue
        
        for npz_file in sorted(scenario_dir.glob("*.npz")):
            try:
                features, binary_labels, multi_labels = load_npz_file(str(npz_file))
                all_features.append(features)
                all_binary.append(binary_labels)
                all_multi.append(multi_labels)
                
                # 记录每个样本的来源
                file_sources.extend([npz_file.stem] * len(features))
                
                logger.info(f"Loaded {len(features)} samples from {scenario_name}/{npz_file.name}")
            except Exception as e:
                logger.warning(f"Failed to load {npz_file}: {e}")
    
    if not all_features:
        raise ValueError(f"No npz files found in {feature_dir}")
    
    features = np.vstack(all_features)
    binary_labels = np.concatenate(all_binary)
    multi_labels = np.concatenate(all_multi)
    
    logger.info(f"Total: {len(features)} samples loaded")
    return features, binary_labels, multi_labels, file_sources


def load_feature_dataset(
    feature_dir: str = None,
    as_single_node_graphs: bool = True
) -> Tuple[List[Data], List[int], List[int]]:
    """
    加载特征数据为 PyG 图列表
    
    Args:
        feature_dir: 特征数据目录
        as_single_node_graphs: True 则每个样本为单节点图，False 则返回原始数据
        
    Returns:
        (graphs, multi_labels, binary_labels)
    """
    features, binary_labels, multi_labels, _ = load_all_npz_files(feature_dir)
    
    if as_single_node_graphs:
        graphs = []
        for i in range(len(features)):
            x = torch.tensor(features[i:i+1], dtype=torch.float)
            edge_index = torch.zeros((2, 0), dtype=torch.long)
            
            g = Data(
                x=x,
                edge_index=edge_index,
                y=torch.tensor([multi_labels[i]], dtype=torch.long),
                y_binary=torch.tensor([binary_labels[i]], dtype=torch.long),
                num_nodes=1
            )
            graphs.append(g)
        
        logger.info(f"Created {len(graphs)} single-node graphs")
        return graphs, multi_labels.tolist(), binary_labels.tolist()
    else:
        return features, multi_labels.tolist(), binary_labels.tolist()


def create_session_graphs(
    feature_dir: str = None,
    nodes_per_graph: int = 50,
    edge_method: str = 'knn',
    k_neighbors: int = 5
) -> List[Data]:
    """
    创建会话级图 - 将多个流样本组合成图
    
    这是处理 ARFF 数据时的替代方案，因为 ARFF 不包含五元组信息。
    
    Args:
        feature_dir: 特征数据目录
        nodes_per_graph: 每个图的节点数
        edge_method: 边创建方法 - 'knn' (k近邻) 或 'random'
        k_neighbors: KNN 的 k 值
        
    Returns:
        会话级图列表
    """
    features, binary_labels, multi_labels, file_sources = load_all_npz_files(feature_dir)
    
    # 按文件来源分组
    source_to_indices = {}
    for i, source in enumerate(file_sources):
        if source not in source_to_indices:
            source_to_indices[source] = []
        source_to_indices[source].append(i)
    
    graphs = []
    
    for source, indices in source_to_indices.items():
        # 将该来源的样本分成多个图
        indices = np.array(indices)
        np.random.shuffle(indices)
        
        for start in range(0, len(indices), nodes_per_graph):
            end = min(start + nodes_per_graph, len(indices))
            graph_indices = indices[start:end]
            
            if len(graph_indices) < 3:  # 至少需要3个节点
                continue
            
            # 节点特征
            x = torch.tensor(features[graph_indices], dtype=torch.float)
            n_nodes = len(graph_indices)
            
            # 创建边
            if edge_method == 'knn':
                edge_index = _create_knn_edges(x, k=min(k_neighbors, n_nodes - 1))
            else:
                edge_index = _create_random_edges(n_nodes, n_edges=n_nodes * 2)
            
            # 标签 - 使用图中恶意样本的比例来决定
            graph_binary = binary_labels[graph_indices]
            graph_multi = multi_labels[graph_indices]
            
            # 图级标签：如果有恶意样本，取恶意类别中最多的
            if graph_binary.sum() > 0:
                malicious_multi = graph_multi[graph_binary == 1]
                unique, counts = np.unique(malicious_multi, return_counts=True)
                graph_label = unique[counts.argmax()]
                graph_binary_label = 1
            else:
                graph_label = 0  # Benign
                graph_binary_label = 0
            
            g = Data(
                x=x,
                edge_index=edge_index,
                y=torch.tensor([graph_label], dtype=torch.long),
                y_binary=torch.tensor([graph_binary_label], dtype=torch.long),
                num_nodes=n_nodes
            )
            graphs.append(g)
    
    logger.info(f"Created {len(graphs)} session graphs (avg {nodes_per_graph} nodes each)")
    return graphs


def _create_knn_edges(x: torch.Tensor, k: int = 5) -> torch.Tensor:
    """使用 KNN 创建边"""
    from sklearn.neighbors import NearestNeighbors
    
    n_nodes = x.shape[0]
    k = min(k, n_nodes - 1)
    
    if k < 1:
        return torch.zeros((2, 0), dtype=torch.long)
    
    nn = NearestNeighbors(n_neighbors=k + 1, metric='euclidean')
    nn.fit(x.numpy())
    distances, indices = nn.kneighbors(x.numpy())
    
    # 构建边（双向）
    edges = []
    for i in range(n_nodes):
        for j in indices[i, 1:]:  # 跳过自己
            edges.append([i, j])
            edges.append([j, i])
    
    if edges:
        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
        # 去重
        edge_index = torch.unique(edge_index, dim=1)
    else:
        edge_index = torch.zeros((2, 0), dtype=torch.long)
    
    return edge_index


def _create_random_edges(n_nodes: int, n_edges: int) -> torch.Tensor:
    """创建随机边"""
    edges = set()
    while len(edges) < n_edges:
        i = np.random.randint(0, n_nodes)
        j = np.random.randint(0, n_nodes)
        if i != j:
            edges.add((i, j))
            edges.add((j, i))
    
    edge_list = list(edges)
    return torch.tensor(edge_list, dtype=torch.long).t().contiguous()


class ISCXDataset(InMemoryDataset):
    """
    ISCX-VPN2016 数据集的 PyG 封装
    
    使用方法:
        dataset = ISCXDataset(root='data/processed')
        train_loader = DataLoader(dataset[:8000], batch_size=64, shuffle=True)
    """
    
    def __init__(self, 
                 root: str = 'data/processed',
                 feature_dir: str = None,
                 session_graphs: bool = False,
                 nodes_per_graph: int = 50,
                 transform=None,
                 pre_transform=None):
        self.feature_dir = feature_dir
        self.session_graphs = session_graphs
        self.nodes_per_graph = nodes_per_graph
        super().__init__(root, transform, pre_transform)
        self.load(self.processed_paths[0])
    
    @property
    def raw_file_names(self):
        return []
    
    @property
    def processed_file_names(self):
        suffix = '_session' if self.session_graphs else '_single'
        return [f'iscx_data{suffix}.pt']
    
    def download(self):
        pass
    
    def process(self):
        if self.session_graphs:
            graphs = create_session_graphs(
                self.feature_dir,
                nodes_per_graph=self.nodes_per_graph
            )
        else:
            graphs, _, _ = load_feature_dataset(self.feature_dir)
        
        self.save(graphs, self.processed_paths[0])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    
    print("=" * 60)
    print("Dataset Loader Test")
    print("=" * 60)
    
    # 测试加载
    try:
        graphs, multi_labels, binary_labels = load_feature_dataset()
        print(f"\nLoaded {len(graphs)} graphs")
        print(f"Benign: {sum(1 for b in binary_labels if b == 0)}")
        print(f"Malicious: {sum(1 for b in binary_labels if b == 1)}")
        
        if graphs:
            print(f"\nSample graph:")
            print(f"  Nodes: {graphs[0].num_nodes}")
            print(f"  Features: {graphs[0].x.shape}")
            print(f"  Edges: {graphs[0].edge_index.shape}")
    except Exception as e:
        print(f"Error: {e}")
        print("Make sure to run arff_parser.py first to generate npz files")
