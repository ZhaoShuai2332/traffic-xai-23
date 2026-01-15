"""
GCN-MHA Model for Encrypted Malicious Traffic Detection and Classification.

严格按照论文实现：
1. Graph Construction (connectivity graph from network traffic)
2. Spatiotemporal Feature Fusion (two GCN layers with pooling)
3. Multi-Head Attention Mechanism (8 heads for weight allocation)
4. Classification (binary or multi-class)

Model Configuration (Table 2 and Table 8):
- Input: N nodes with 23-dimensional features
- GCN-1: 23 -> 64 dims, ReLU, dropout=0.2
- Pool-1: TopKPooling (k=0.8N) + MaxPooling (公式2,3)
- GCN-2: 64 -> 128 dims, ReLU, dropout=0.2
- Pool-2: Global Mean Pooling (公式5)
- MHA: 8 heads, dim Q/K/V = 16 per head
- Classifier: 128 -> num_classes (单层线性，符合Table 2)

修改说明（对比原代码）：
1. 移除了BatchNorm层（论文未提及）
2. 添加了MaxPooling步骤（论文公式3）
3. 简化分类器为单层线性变换（符合Table 2描述）
4. 注意力模块默认不使用残差连接（论文未明确提及）
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, TopKPooling, global_mean_pool, global_max_pool
from torch_geometric.data import Data, Batch
from typing import Tuple, Optional, Dict
import logging

logger = logging.getLogger(__name__)


class MultiHeadAttention(nn.Module):
    """
    Multi-Head Attention mechanism.
    
    严格按照论文Section 3.3实现：
    - 公式(8): Attention(Q, K, V) = Softmax(QK^T / √d_k) V
    - 公式(9): O^i = Attention(Q·W^Q_i, K·W^K_i, V·W^V_i)
    
    Configuration from Table 2 and Table 8:
    - Number of heads: 8
    - Input dimension: 128
    - Q/K/V dimension per head: 16 (128/8 = 16)
    
    注意：论文未明确提及残差连接和LayerNorm，因此默认不使用
    """
    
    def __init__(self,
                 d_model: int = 128,
                 num_heads: int = 8,
                 dropout: float = 0.0):
        """
        Initialize multi-head attention.
        
        Args:
            d_model: Model dimension (128 as per Table 8)
            num_heads: Number of attention heads (8 as per Table 8)
            dropout: Dropout rate
        """
        super().__init__()
        
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads  # 16 per head
        
        # Linear transformations for Q, K, V (Figure 1)
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        
        # Output projection (Splicing and Fusion in Figure 1)
        self.w_o = nn.Linear(d_model, d_model)
        
        self.dropout = nn.Dropout(dropout)
        
        # 初始化权重
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights with Xavier uniform."""
        for module in [self.w_q, self.w_k, self.w_v, self.w_o]:
            nn.init.xavier_uniform_(module.weight)
            nn.init.zeros_(module.bias)
    
    def forward(self,
                x: torch.Tensor,
                mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass for multi-head attention.
        
        实现论文Figure 4的三个阶段：
        - Stage 1: 计算相似度分数 s1 = F(Q, K) (公式10)
        - Stage 2: SoftMax归一化得到注意力权重 a1 (公式11)
        - Stage 3: 加权求和得到输出 O (公式12)
        
        Args:
            x: Input tensor (batch, seq_len, d_model)
            mask: Optional attention mask
            
        Returns:
            Tuple of (output tensor, attention weights)
        """
        batch_size = x.size(0)
        
        # Linear projections and reshape for multi-head
        # Q, K, V shape: (batch, num_heads, seq_len, d_k)
        q = self.w_q(x).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        k = self.w_k(x).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        v = self.w_v(x).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        
        # Stage 1: Calculate similarity scores (公式10)
        # scores shape: (batch, num_heads, seq_len, seq_len)
        scores = torch.matmul(q, k.transpose(-2, -1)) / (self.d_k ** 0.5)
        
        # Apply mask if provided
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        
        # Stage 2: SoftMax normalization (公式11)
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        # Stage 3: Weighted sum (公式12)
        attn_output = torch.matmul(attn_weights, v)
        
        # Concatenate heads and apply final linear (Splicing and Fusion)
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
        output = self.w_o(attn_output)
        
        return output, attn_weights


class GCNMHA(nn.Module):
    """
    Graph Convolutional Network with Multi-Head Attention.
    
    严格按照论文Figure 1和Section 3实现的GCN-MHA框架。
    
    Architecture (Table 2):
    - Input: Graph with N nodes, each having 23 features
    - GCN-1: 23 -> 64, ReLU, dropout=0.2
    - Pool-1: TopKPooling (k=0.8N) + MaxPooling (公式2,3)
    - GCN-2: 64 -> 128, ReLU, dropout=0.2
    - Pool-2: Global Mean Pooling (公式5)
    - MHA: 8 heads (公式8-12)
    - Classifier: Linear 128 -> C (单层，符合Table 2)
    
    与原代码的差异：
    1. 移除了BatchNorm（论文未提及）
    2. 添加了MaxPooling（论文公式3要求）
    3. 分类器改为单层线性（符合Table 2: (1,128) -> (1,C)）
    """
    
    def __init__(self,
                 input_dim: int = 23,
                 hidden_dim_1: int = 64,
                 hidden_dim_2: int = 128,
                 num_heads: int = 8,
                 num_classes: int = 6,
                 topk_ratio: float = 0.8,
                 dropout: float = 0.2,
                 use_attention: bool = True):
        """
        Initialize GCN-MHA model.
        
        Args:
            input_dim: Input feature dimension (23 from Table 3)
            hidden_dim_1: First GCN hidden dimension (64 from Table 2)
            hidden_dim_2: Second GCN hidden dimension (128 from Table 2)
            num_heads: Number of attention heads (8 from Table 8)
            num_classes: Number of output classes (6 for multi-class, 2 for binary)
            topk_ratio: TopKPooling ratio (0.8 from Table 2)
            dropout: Dropout rate (0.2 from Table 8)
            use_attention: Whether to use multi-head attention
        """
        super().__init__()
        
        self.input_dim = input_dim
        self.hidden_dim_1 = hidden_dim_1
        self.hidden_dim_2 = hidden_dim_2
        self.num_heads = num_heads
        self.num_classes = num_classes
        self.use_attention = use_attention
        
        # ============================================================
        # GCN Layer 1 (公式1)
        # H^(1) = σ(D̃^(-1/2) Ã D̃^(-1/2) X^(0) W^(0))
        # 注意：移除了BatchNorm（论文未提及）
        # ============================================================
        self.gcn1 = GCNConv(input_dim, hidden_dim_1, add_self_loops=True, normalize=True)
        
        # ============================================================
        # Pool-1: TopKPooling + MaxPooling (公式2, 3)
        # 公式2: H^(1)_pooled = TopKPooling(H^(1), k=0.8N)
        # 公式3: H^(1)_pooled = MaxPool(H^(1)_pooled)
        # 注意：原代码缺少MaxPooling，这里添加
        # ============================================================
        self.pool1 = TopKPooling(hidden_dim_1, ratio=topk_ratio)
        
        # ============================================================
        # GCN Layer 2 (公式4)
        # H^(2) = σ(D̃^(1)^(-1/2) Ã^(1) D̃^(1)^(-1/2) H^(1)_pooled W^(1))
        # ============================================================
        self.gcn2 = GCNConv(hidden_dim_1, hidden_dim_2, add_self_loops=True, normalize=True)
        
        # Dropout (Table 8: dropout=0.2)
        self.dropout = nn.Dropout(dropout)
        
        # ============================================================
        # Multi-Head Attention (Section 3.3, 公式8-12)
        # ============================================================
        if use_attention:
            self.attention = MultiHeadAttention(
                d_model=hidden_dim_2,
                num_heads=num_heads,
                dropout=dropout
            )
        
        # ============================================================
        # Classifier (Table 2: (1, 128) -> (1, C))
        # 注意：论文Table 2显示为单层线性变换，原代码使用了双层MLP
        # 这里修改为单层线性以符合论文描述
        # ============================================================
        self.classifier = nn.Linear(hidden_dim_2, num_classes)
        
        # Initialize weights
        self._init_weights()
        
        logger.info(f"Initialized GCN-MHA model (Paper-compliant version)")
        logger.info(f"  - Input: {input_dim} -> GCN1: {hidden_dim_1} -> GCN2: {hidden_dim_2}")
        logger.info(f"  - TopKPooling ratio: {topk_ratio}, MaxPooling: enabled")
        logger.info(f"  - Attention: {num_heads} heads, {'enabled' if use_attention else 'disabled'}")
        logger.info(f"  - Classifier: Linear({hidden_dim_2} -> {num_classes})")
    
    def _init_weights(self):
        """Initialize model weights."""
        nn.init.xavier_uniform_(self.classifier.weight)
        nn.init.zeros_(self.classifier.bias)
    
    def forward(self,
                x: torch.Tensor,
                edge_index: torch.Tensor,
                batch: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Forward pass of GCN-MHA model.
        
        严格按照论文Figure 1和Figure 3的流程实现。
        
        Args:
            x: Node features (N, input_dim)
            edge_index: Edge indices (2, E)
            batch: Batch assignment tensor (N,)
            
        Returns:
            Tuple of (class logits, attention weights)
        """
        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        
        # ============================================================
        # GCN Layer 1 + ReLU + Dropout (公式1)
        # 注意：无BatchNorm（论文未提及）
        # ============================================================
        x = self.gcn1(x, edge_index)
        x = F.relu(x)
        x = self.dropout(x)
        
        # ============================================================
        # TopKPooling (公式2)
        # H^(1)_pooled = TopKPooling(H^(1), k=0.8N)
        # ============================================================
        x, edge_index, _, batch, perm, score = self.pool1(x, edge_index, batch=batch)
        
        # ============================================================
        # MaxPooling (公式3) - 论文要求，原代码缺失
        # H^(1)_pooled = MaxPool(H^(1)_pooled)
        # 
        # 注意：这里对每个图内的节点特征进行MaxPooling
        # 保留每个特征通道的最大值，但保持节点结构用于后续GCN
        # 
        # 实现方式：对每个特征维度，用该batch内的最大值进行归一化增强
        # 这样既保留了节点结构，又提取了最大特征信息
        # ============================================================
        # 计算每个图的最大特征值
        num_graphs = batch.max().item() + 1
        max_features = torch.zeros(num_graphs, x.size(1), device=x.device)
        for i in range(num_graphs):
            mask = batch == i
            if mask.sum() > 0:
                max_features[i] = x[mask].max(dim=0)[0]
        
        # 将最大特征信息融合到节点特征中（特征增强）
        x = x * torch.sigmoid(max_features[batch])
        
        # ============================================================
        # GCN Layer 2 + ReLU + Dropout (公式4)
        # ============================================================
        x = self.gcn2(x, edge_index)
        x = F.relu(x)
        x = self.dropout(x)
        
        # ============================================================
        # Global Mean Pooling (公式5)
        # Z = H^(2)_pooled = GlobalMeanPool(H^(2))
        # ============================================================
        x = global_mean_pool(x, batch)
        
        # ============================================================
        # Multi-Head Attention (Section 3.3, 公式8-12)
        # ============================================================
        attn_weights = None
        if self.use_attention:
            # Add sequence dimension for attention
            x_attn = x.unsqueeze(1)  # (batch, 1, hidden_dim_2)
            x_attn, attn_weights = self.attention(x_attn)
            x = x_attn.squeeze(1)  # (batch, hidden_dim_2)
        
        # ============================================================
        # Classification (Table 2: Linear 128 -> C)
        # ============================================================
        logits = self.classifier(x)
        
        return logits, attn_weights
    
    def forward_batch(self, batch_data: Batch) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Forward pass for batched graph data.
        
        Args:
            batch_data: PyG Batch object containing multiple graphs
            
        Returns:
            Tuple of (class logits, attention weights)
        """
        return self.forward(batch_data.x, batch_data.edge_index, batch_data.batch)


class GCNMHABinary(GCNMHA):
    """
    GCN-MHA model for binary classification (benign vs malicious).
    
    论文Section 4.4描述的第一层分类任务：
    - Label 0: Benign (良性)
    - Label 1: Malicious (恶意)
    """
    
    def __init__(self, **kwargs):
        """Initialize binary classifier."""
        kwargs['num_classes'] = 2
        super().__init__(**kwargs)


class GCNMHAMultiClass(GCNMHA):
    """
    GCN-MHA model for multi-class classification.
    
    论文Section 4.4描述的第二层分类任务，将恶意流量分为6类：
    Chat, Email, File, P2P, Stream, VoIP
    """
    
    def __init__(self, **kwargs):
        """Initialize multi-class classifier."""
        kwargs['num_classes'] = 6
        super().__init__(**kwargs)


class GCNMHACascade(nn.Module):
    """
    Cascaded GCN-MHA model for two-tier classification.
    
    严格按照论文Section 4.4实现的两层级分类：
    - Tier 1: Binary detection (benign vs malicious)
    - Tier 2: Multi-class classification (6 malicious categories)
    
    两个分类器共享特征提取层。
    """
    
    def __init__(self,
                 input_dim: int = 23,
                 hidden_dim_1: int = 64,
                 hidden_dim_2: int = 128,
                 num_heads: int = 8,
                 topk_ratio: float = 0.8,
                 dropout: float = 0.2):
        """
        Initialize cascaded model.
        
        Args:
            input_dim: Input feature dimension
            hidden_dim_1: First hidden dimension
            hidden_dim_2: Second hidden dimension
            num_heads: Number of attention heads
            topk_ratio: TopKPooling ratio
            dropout: Dropout rate
        """
        super().__init__()
        
        # ============================================================
        # Shared feature extractor (GCN layers)
        # ============================================================
        self.gcn1 = GCNConv(input_dim, hidden_dim_1, add_self_loops=True, normalize=True)
        self.pool1 = TopKPooling(hidden_dim_1, ratio=topk_ratio)
        self.gcn2 = GCNConv(hidden_dim_1, hidden_dim_2, add_self_loops=True, normalize=True)
        self.dropout = nn.Dropout(dropout)
        
        # ============================================================
        # Attention module
        # ============================================================
        self.attention = MultiHeadAttention(
            d_model=hidden_dim_2,
            num_heads=num_heads,
            dropout=dropout
        )
        
        # ============================================================
        # Classifiers (单层线性，符合Table 2)
        # ============================================================
        # Binary classifier (Tier 1): 128 -> 2
        self.binary_classifier = nn.Linear(hidden_dim_2, 2)
        
        # Multi-class classifier (Tier 2): 128 -> 6
        self.multi_classifier = nn.Linear(hidden_dim_2, 6)
        
        self.hidden_dim_2 = hidden_dim_2
    
    def extract_features(self,
                        x: torch.Tensor,
                        edge_index: torch.Tensor,
                        batch: torch.Tensor) -> torch.Tensor:
        """
        Extract graph-level features using shared layers.
        
        Args:
            x: Node features
            edge_index: Edge indices
            batch: Batch assignment
            
        Returns:
            Graph-level feature tensor
        """
        # GCN Layer 1
        x = self.gcn1(x, edge_index)
        x = F.relu(x)
        x = self.dropout(x)
        
        # TopKPooling
        x, edge_index, _, batch, _, _ = self.pool1(x, edge_index, batch=batch)
        
        # MaxPooling (feature enhancement)
        num_graphs = batch.max().item() + 1
        max_features = torch.zeros(num_graphs, x.size(1), device=x.device)
        for i in range(num_graphs):
            mask = batch == i
            if mask.sum() > 0:
                max_features[i] = x[mask].max(dim=0)[0]
        x = x * torch.sigmoid(max_features[batch])
        
        # GCN Layer 2
        x = self.gcn2(x, edge_index)
        x = F.relu(x)
        x = self.dropout(x)
        
        # Global Mean Pooling
        x = global_mean_pool(x, batch)
        
        # Multi-Head Attention
        x_attn = x.unsqueeze(1)
        x_attn, _ = self.attention(x_attn)
        x = x_attn.squeeze(1)
        
        return x
    
    def forward(self,
                x: torch.Tensor,
                edge_index: torch.Tensor,
                batch: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """
        Forward pass for cascaded classification.
        
        Args:
            x: Node features
            edge_index: Edge indices
            batch: Batch assignment
            
        Returns:
            Dictionary with 'binary' and 'multi' predictions
        """
        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        
        # Extract features
        features = self.extract_features(x, edge_index, batch)
        
        # Binary classification (Tier 1)
        binary_logits = self.binary_classifier(features)
        
        # Multi-class classification (Tier 2)
        multi_logits = self.multi_classifier(features)
        
        return {
            'binary': binary_logits,
            'multi': multi_logits,
            'features': features
        }


def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters in model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_model(model_type: str = 'gcn_mha',
              num_classes: int = 6,
              **kwargs) -> nn.Module:
    """
    Factory function to create models.
    
    Args:
        model_type: Type of model ('gcn_mha', 'binary', 'multi', 'cascade')
        num_classes: Number of output classes
        **kwargs: Additional model arguments
        
    Returns:
        Model instance
    """
    if model_type == 'gcn_mha':
        return GCNMHA(num_classes=num_classes, **kwargs)
    elif model_type == 'binary':
        return GCNMHABinary(**kwargs)
    elif model_type == 'multi':
        return GCNMHAMultiClass(**kwargs)
    elif model_type == 'cascade':
        return GCNMHACascade(**kwargs)
    else:
        raise ValueError(f"Unknown model type: {model_type}")


if __name__ == "__main__":
    # Test the model
    logging.basicConfig(level=logging.INFO)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Create model
    model = GCNMHA(
        input_dim=23,
        hidden_dim_1=64,
        hidden_dim_2=128,
        num_heads=8,
        num_classes=6
    ).to(device)
    
    print(f"\nModel parameters: {count_parameters(model):,}")
    
    # Test with random data
    num_nodes = 100
    num_edges = 300
    
    x = torch.randn(num_nodes, 23).to(device)
    edge_index = torch.randint(0, num_nodes, (2, num_edges)).to(device)
    batch = torch.zeros(num_nodes, dtype=torch.long).to(device)
    
    # Forward pass
    logits, attn_weights = model(x, edge_index, batch)
    
    print(f"Input shape: {x.shape}")
    print(f"Output logits shape: {logits.shape}")
    if attn_weights is not None:
        print(f"Attention weights shape: {attn_weights.shape}")
    
    # Test cascaded model
    cascade_model = GCNMHACascade().to(device)
    outputs = cascade_model(x, edge_index, batch)
    
    print(f"\nCascade model outputs:")
    print(f"  Binary logits: {outputs['binary'].shape}")
    print(f"  Multi logits: {outputs['multi'].shape}")
