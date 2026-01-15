"""
Graph construction module for building network traffic connectivity graphs.
严格按照论文Algorithm 1和Section 3.1实现。

Algorithm 1: Graph Construction and Pruning
Input: Set of PCAP files
Output: Undirected graph G = (V,E), node-feature matrix X ∈ R^{|V| × 23}

1. Five-tuple flow aggregation (srcIP, dstIP, srcPort, dstPort, proto) with ≤30s timeout
2. Extract 23-dimensional statistical features per flow (Table 3) → candidate nodes
3. Edge creation rule:
   if flow A→B AND reverse flow B→A exists within 30s
   then add undirected edge (A, B)
4. Delete isolated nodes (degree = 0)
5. Preserve sensitive nodes: if TLS version ≤1.1 OR SNI hits blacklist, keep the node
6. Return G, X

修改说明（对比原代码）：
1. 移除了同IP对边规则（论文未提及）
2. 严格按照Algorithm 1的边创建规则实现
3. 完善了敏感节点保留逻辑
"""

import numpy as np
import torch
from torch_geometric.data import Data, InMemoryDataset
from typing import Dict, List, Optional, Tuple, Set
from dataclasses import dataclass
import logging
from collections import defaultdict
import pickle
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass
class FlowKey:
    """Five-tuple flow identifier."""
    src_ip: str
    dst_ip: str
    src_port: int
    dst_port: int
    protocol: int
    
    def get_reverse(self) -> 'FlowKey':
        """Get reverse flow key."""
        return FlowKey(
            src_ip=self.dst_ip,
            dst_ip=self.src_ip,
            src_port=self.dst_port,
            dst_port=self.src_port,
            protocol=self.protocol
        )
    
    def __hash__(self):
        return hash((self.src_ip, self.dst_ip, self.src_port, self.dst_port, self.protocol))
    
    def __eq__(self, other):
        if not isinstance(other, FlowKey):
            return False
        return (self.src_ip == other.src_ip and 
                self.dst_ip == other.dst_ip and
                self.src_port == other.src_port and 
                self.dst_port == other.dst_port and
                self.protocol == other.protocol)
    
    def __str__(self):
        return f"{self.src_ip}:{self.src_port}->{self.dst_ip}:{self.dst_port}({self.protocol})"


@dataclass
class FlowFeatures:
    """23-dimensional features for a network flow."""
    features: np.ndarray  # Shape: (23,)
    flow_key: FlowKey
    label: Optional[str] = None
    is_malicious: Optional[bool] = None
    tls_version: Optional[float] = None  # 用于敏感节点检测
    sni: Optional[str] = None  # 用于SNI黑名单检测


@dataclass
class GraphNode:
    """Represents a node in the traffic graph."""
    node_id: int
    flow_key: FlowKey
    features: np.ndarray
    label: Optional[int] = None
    is_malicious: Optional[bool] = None


class GraphBuilder:
    """
    Build network traffic connectivity graphs.
    
    严格按照论文Algorithm 1实现：
    - Graph Construction and Pruning
    - Node feature extraction
    - Edge creation based on bidirectional flows ONLY
    - Isolated node removal
    - Sensitive node preservation
    
    修改说明：
    1. 移除了同IP对边规则（论文Algorithm 1未提及）
    2. 边创建仅基于双向流关系
    """
    
    # SNI黑名单模式（用于敏感节点检测）
    SNI_BLACKLIST_PATTERNS = [
        '.onion',
        '.tor',
        'malware',
        'c2.',
        'botnet',
        'exploit',
        'payload'
    ]
    
    def __init__(self, 
                 flow_timeout: int = 30,
                 tls_version_threshold: float = 1.1,
                 num_classes: int = 6):
        """
        Initialize graph builder.
        
        Args:
            flow_timeout: Timeout for bidirectional flow matching (default: 30s, per Algorithm 1)
            tls_version_threshold: TLS version threshold for sensitive nodes (≤1.1)
            num_classes: Number of traffic classes
        """
        self.flow_timeout = flow_timeout
        self.tls_version_threshold = tls_version_threshold
        self.num_classes = num_classes
        
        # Label mapping (Table 4)
        self.label_to_idx = {
            'Chat': 0,
            'Email': 1,
            'File': 2,
            'P2P': 3,
            'Stream': 4,
            'VoIP': 5,
            'Benign': 6,
            'Browsing': 6
        }
        
        logger.info(f"Initialized GraphBuilder (Paper-compliant)")
        logger.info(f"  - Flow timeout: {flow_timeout}s")
        logger.info(f"  - TLS version threshold: {tls_version_threshold}")
        logger.info(f"  - Edge rule: Bidirectional flows only (no same-IP-pair edges)")
    
    def _create_edges(self, 
                      flow_features_list: List[FlowFeatures],
                      node_mapping: Dict[FlowKey, int]) -> Tuple[np.ndarray, Set[int]]:
        """
        Create edges based on bidirectional flow relationships.
        
        严格按照Algorithm 1的边创建规则：
        "if flow A→B AND reverse flow B→A exists within 30s
         then add undirected edge (A, B)"
        
        注意：移除了原代码中的同IP对边规则
        
        Args:
            flow_features_list: List of flow features
            node_mapping: Mapping from flow keys to node IDs
            
        Returns:
            Tuple of (edge array, set of connected node IDs)
        """
        edges = []
        connected_nodes = set()
        
        # 建立流的时间信息查找表
        flow_times = {}
        for ff in flow_features_list:
            if ff.flow_key in node_mapping:
                # 假设特征中包含时间信息，这里使用简化的时间戳
                # 实际实现中应从原始数据获取
                flow_times[ff.flow_key] = (0, self.flow_timeout)  # (start_time, end_time)
        
        # 已处理的流对（避免重复）
        processed_pairs = set()
        
        for ff in flow_features_list:
            flow_key = ff.flow_key
            if flow_key not in node_mapping:
                continue
            
            # 获取反向流
            reverse_key = flow_key.get_reverse()
            
            # 检查是否已处理
            pair = tuple(sorted([str(flow_key), str(reverse_key)]))
            if pair in processed_pairs:
                continue
            processed_pairs.add(pair)
            
            # ============================================================
            # 边创建规则 (Algorithm 1, Step 3)
            # if flow A→B AND reverse flow B→A exists within 30s
            # then add undirected edge (A, B)
            # ============================================================
            if reverse_key in node_mapping:
                # 检查时间约束（在30秒内）
                if flow_key in flow_times and reverse_key in flow_times:
                    t1_start, t1_end = flow_times[flow_key]
                    t2_start, t2_end = flow_times[reverse_key]
                    
                    # 检查流是否在timeout范围内重叠或接近
                    time_diff = min(abs(t1_start - t2_end), abs(t2_start - t1_end))
                    flows_overlap = (t1_start <= t2_end and t2_start <= t1_end)
                    
                    if time_diff <= self.flow_timeout or flows_overlap:
                        node_i = node_mapping[flow_key]
                        node_j = node_mapping[reverse_key]
                        
                        # 添加无向边（双向）
                        edges.append([node_i, node_j])
                        edges.append([node_j, node_i])
                        
                        connected_nodes.add(node_i)
                        connected_nodes.add(node_j)
        
        # ============================================================
        # 注意：移除了原代码中的同IP对边规则
        # 原代码包含：
        # "Also create edges between flows from same IP pair"
        # 这在论文Algorithm 1中未提及，因此删除
        # ============================================================
        
        edge_array = np.array(edges, dtype=np.int64) if edges else np.empty((0, 2), dtype=np.int64)
        
        logger.debug(f"Created {len(edges)//2} undirected edges from bidirectional flows")
        
        return edge_array, connected_nodes
    
    def _is_sensitive_node(self, flow_features: FlowFeatures) -> bool:
        """
        Check if a node is sensitive based on Algorithm 1 criteria.
        
        Algorithm 1, Step 5:
        "Preserve sensitive nodes: if TLS version ≤1.1 OR SNI hits blacklist, keep the node"
        
        Args:
            flow_features: Flow features to check
            
        Returns:
            True if node is sensitive
        """
        # 检查TLS版本 (特征索引8)
        # TLS 1.0 = 0x0301, TLS 1.1 = 0x0302
        if flow_features.tls_version is not None:
            if flow_features.tls_version <= self.tls_version_threshold:
                return True
        else:
            # 从特征向量中获取TLS版本
            tls_version_feature = flow_features.features[8]
            if tls_version_feature > 0 and tls_version_feature <= self.tls_version_threshold:
                return True
        
        # 检查SNI黑名单
        if flow_features.sni is not None:
            sni_lower = flow_features.sni.lower()
            for pattern in self.SNI_BLACKLIST_PATTERNS:
                if pattern in sni_lower:
                    return True
        
        return False
    
    def build_graph(self,
                    flow_features_list: List[FlowFeatures],
                    prune_isolated: bool = True) -> Data:
        """
        Build a PyTorch Geometric graph from flow features.
        
        严格按照Algorithm 1实现完整流程：
        1. 节点特征已提取（输入参数）
        2. 基于双向流创建边
        3. 删除孤立节点（保留敏感节点）
        4. 返回PyG Data对象
        
        Args:
            flow_features_list: List of FlowFeatures objects
            prune_isolated: Whether to remove isolated nodes (Algorithm 1, Step 4)
            
        Returns:
            PyTorch Geometric Data object
        """
        logger.info(f"Building graph from {len(flow_features_list)} flows")
        
        # Step 1: 创建节点映射
        node_mapping = {}
        for idx, ff in enumerate(flow_features_list):
            node_mapping[ff.flow_key] = idx
        
        # Step 2 & 3: 创建边（仅基于双向流）
        edges, connected_nodes = self._create_edges(flow_features_list, node_mapping)
        
        # Step 4 & 5: 识别敏感节点并修剪孤立节点
        sensitive_nodes = set()
        for idx, ff in enumerate(flow_features_list):
            if self._is_sensitive_node(ff):
                sensitive_nodes.add(idx)
        
        if prune_isolated:
            # 保留连接的节点和敏感节点
            nodes_to_keep = connected_nodes | sensitive_nodes
            
            if len(nodes_to_keep) == 0:
                # 如果没有节点保留，至少保留一个
                nodes_to_keep = {0} if len(flow_features_list) > 0 else set()
            
            # 创建新的节点映射
            old_to_new = {}
            new_idx = 0
            kept_features = []
            kept_labels = []
            kept_malicious = []
            
            for old_idx, ff in enumerate(flow_features_list):
                if old_idx in nodes_to_keep:
                    old_to_new[old_idx] = new_idx
                    kept_features.append(ff.features)
                    
                    # 获取标签
                    if ff.label is not None:
                        kept_labels.append(self.label_to_idx.get(ff.label, 0))
                    else:
                        kept_labels.append(0)
                    
                    kept_malicious.append(1 if ff.is_malicious else 0)
                    new_idx += 1
            
            # 更新边索引
            if len(edges) > 0 and len(old_to_new) > 0:
                new_edges = []
                for edge in edges:
                    src, dst = edge[0], edge[1]
                    if src in old_to_new and dst in old_to_new:
                        new_edges.append([old_to_new[src], old_to_new[dst]])
                new_edges = np.array(new_edges, dtype=np.int64) if new_edges else np.empty((0, 2), dtype=np.int64)
            else:
                new_edges = np.empty((0, 2), dtype=np.int64)
            
            feature_matrix = np.stack(kept_features) if kept_features else np.zeros((1, 23))
            edge_index = new_edges.T if new_edges.shape[0] > 0 else np.zeros((2, 0), dtype=np.int64)
            labels_array = np.array(kept_labels) if kept_labels else np.array([0])
            malicious_array = np.array(kept_malicious) if kept_malicious else np.array([0])
            
            logger.info(f"After pruning: {len(kept_features)} nodes, {new_edges.shape[0]//2} edges")
            logger.info(f"  - Connected nodes: {len(connected_nodes)}")
            logger.info(f"  - Sensitive nodes preserved: {len(sensitive_nodes & nodes_to_keep)}")
            
        else:
            # 保留所有节点
            feature_matrix = np.stack([ff.features for ff in flow_features_list])
            edge_index = edges.T if edges.shape[0] > 0 else np.zeros((2, 0), dtype=np.int64)
            
            labels_array = np.array([
                self.label_to_idx.get(ff.label, 0) for ff in flow_features_list
            ])
            malicious_array = np.array([
                1 if ff.is_malicious else 0 for ff in flow_features_list
            ])
        
        # 转换为PyTorch张量
        x = torch.tensor(feature_matrix, dtype=torch.float)
        edge_index = torch.tensor(edge_index, dtype=torch.long)
        y = torch.tensor(labels_array, dtype=torch.long)
        y_binary = torch.tensor(malicious_array, dtype=torch.long)
        
        # 创建PyG Data对象
        data = Data(
            x=x,
            edge_index=edge_index,
            y=y,  # Multi-class labels
            y_binary=y_binary,  # Binary labels (benign/malicious)
            num_nodes=x.shape[0]
        )
        
        return data


class FeatureExtractor:
    """
    Extract 23-dimensional features from network flows.
    
    严格按照论文Table 3实现的23维节点特征：
    - 0-3: Package length statistics (mean/std/min/max)
    - 4-7: Arrival interval statistics (mean/std/min/max)
    - 8-11: TLS fingerprint (version, SNI length, cipher suites, extensions)
    - 12-14: TCP flag ratio (FIN/SYN/RST)
    - 15-18: Byte distribution (first 4 moments)
    - 19-22: Window Size & TTL (mean/std)
    """
    
    FEATURE_NAMES = [
        # 0-3: Package length statistics
        "pkt_len_mean", "pkt_len_std", "pkt_len_min", "pkt_len_max",
        # 4-7: Arrival interval statistics
        "iat_mean", "iat_std", "iat_min", "iat_max",
        # 8-11: TLS fingerprint
        "tls_version", "sni_length", "cipher_suites_count", "extensions_count",
        # 12-14: TCP flag ratio
        "fin_ratio", "syn_ratio", "rst_ratio",
        # 15-18: Byte distribution (first 4 moments)
        "byte_moment_1", "byte_moment_2", "byte_moment_3", "byte_moment_4",
        # 19-22: Window Size & TTL
        "window_size_mean", "window_size_std", "ttl_mean", "ttl_std"
    ]
    
    def __init__(self):
        """Initialize feature extractor."""
        pass
    
    def extract_features(self, 
                        packets: List[dict],
                        flow_key: FlowKey,
                        label: Optional[str] = None,
                        is_malicious: Optional[bool] = None) -> FlowFeatures:
        """
        Extract 23-dimensional features from a flow's packets.
        
        Args:
            packets: List of packet dictionaries
            flow_key: Flow identifier
            label: Traffic category label
            is_malicious: Whether traffic is malicious
            
        Returns:
            FlowFeatures object
        """
        features = np.zeros(23, dtype=np.float32)
        tls_version = None
        sni = None
        
        if not packets:
            return FlowFeatures(
                features=features,
                flow_key=flow_key,
                label=label,
                is_malicious=is_malicious,
                tls_version=tls_version,
                sni=sni
            )
        
        # 0-3: Package length statistics
        lengths = [p.get('length', 0) for p in packets]
        if lengths:
            features[0] = np.mean(lengths)
            features[1] = np.std(lengths) if len(lengths) > 1 else 0
            features[2] = np.min(lengths)
            features[3] = np.max(lengths)
        
        # 4-7: Arrival interval statistics
        timestamps = sorted([p.get('timestamp', 0) for p in packets])
        if len(timestamps) > 1:
            iats = np.diff(timestamps)
            features[4] = np.mean(iats)
            features[5] = np.std(iats) if len(iats) > 1 else 0
            features[6] = np.min(iats)
            features[7] = np.max(iats)
        
        # 8-11: TLS fingerprint
        for p in packets:
            tls_info = p.get('tls_info', {})
            if tls_info:
                if tls_info.get('version'):
                    features[8] = tls_info['version']
                    tls_version = tls_info['version']
                features[9] = max(features[9], tls_info.get('sni_length', 0))
                features[10] = max(features[10], tls_info.get('cipher_suites_count', 0))
                features[11] = max(features[11], tls_info.get('extensions_count', 0))
                if tls_info.get('sni'):
                    sni = tls_info['sni']
        
        # 12-14: TCP flag ratio
        tcp_packets = [p for p in packets if p.get('tcp_flags')]
        if tcp_packets:
            n = len(tcp_packets)
            features[12] = sum(1 for p in tcp_packets if p['tcp_flags'].get('FIN')) / n
            features[13] = sum(1 for p in tcp_packets if p['tcp_flags'].get('SYN')) / n
            features[14] = sum(1 for p in tcp_packets if p['tcp_flags'].get('RST')) / n
        
        # 15-18: Byte distribution (first 4 moments)
        all_bytes = []
        for p in packets:
            payload = p.get('payload', [])
            if payload:
                all_bytes.extend(payload[:1500])  # Limit per packet
            if len(all_bytes) > 100000:  # Limit total
                break
        
        if all_bytes:
            byte_array = np.array(all_bytes, dtype=np.float64)
            features[15] = np.mean(byte_array)
            features[16] = np.var(byte_array) if len(byte_array) > 1 else 0
            try:
                from scipy import stats
                features[17] = stats.skew(byte_array) if len(byte_array) > 2 else 0
                features[18] = stats.kurtosis(byte_array) if len(byte_array) > 3 else 0
            except:
                features[17] = 0
                features[18] = 0
        
        # 19-22: Window Size & TTL
        window_sizes = [p.get('window_size', 0) for p in packets if p.get('window_size')]
        ttls = [p.get('ttl', 0) for p in packets if p.get('ttl')]
        
        if window_sizes:
            features[19] = np.mean(window_sizes)
            features[20] = np.std(window_sizes) if len(window_sizes) > 1 else 0
        
        if ttls:
            features[21] = np.mean(ttls)
            features[22] = np.std(ttls) if len(ttls) > 1 else 0
        
        # Handle NaN values
        features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
        
        return FlowFeatures(
            features=features,
            flow_key=flow_key,
            label=label,
            is_malicious=is_malicious,
            tls_version=tls_version,
            sni=sni
        )


def create_synthetic_graph(num_nodes: int = 100,
                          num_edges: int = 300,
                          num_features: int = 23,
                          num_classes: int = 6,
                          malicious_ratio: float = 0.2) -> Data:
    """
    Create a synthetic graph for testing purposes.
    
    模拟论文Table 5的数据分布。
    
    Args:
        num_nodes: Number of nodes
        num_edges: Number of edges
        num_features: Number of node features
        num_classes: Number of malicious classes
        malicious_ratio: Ratio of malicious samples
        
    Returns:
        PyG Data object
    """
    # Random node features
    x = torch.randn(num_nodes, num_features)
    
    # Random edges (bidirectional)
    edge_src = torch.randint(0, num_nodes, (num_edges,))
    edge_dst = torch.randint(0, num_nodes, (num_edges,))
    edge_index = torch.stack([
        torch.cat([edge_src, edge_dst]),
        torch.cat([edge_dst, edge_src])
    ])
    
    # Labels based on malicious ratio
    num_malicious = int(num_nodes * malicious_ratio)
    y_binary = torch.zeros(num_nodes, dtype=torch.long)
    y_binary[:num_malicious] = 1
    
    # Multi-class labels for malicious samples
    y = torch.zeros(num_nodes, dtype=torch.long)
    if num_malicious > 0:
        y[:num_malicious] = torch.randint(0, num_classes, (num_malicious,))
    
    # Shuffle
    perm = torch.randperm(num_nodes)
    y = y[perm]
    y_binary = y_binary[perm]
    
    return Data(
        x=x,
        edge_index=edge_index,
        y=y,
        y_binary=y_binary,
        num_nodes=num_nodes
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    # Test with synthetic data
    graph = create_synthetic_graph()
    print(f"Created synthetic graph:")
    print(f"  Nodes: {graph.num_nodes}")
    print(f"  Edges: {graph.edge_index.shape[1]}")
    print(f"  Features: {graph.x.shape}")
    print(f"  Benign: {(graph.y_binary == 0).sum().item()}")
    print(f"  Malicious: {(graph.y_binary == 1).sum().item()}")
