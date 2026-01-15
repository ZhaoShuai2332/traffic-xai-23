"""
GCN-MHA Training Script - Paper-Compliant Version

严格按照论文实现的训练脚本。

训练配置 (Table 8):
- Optimizer: Adam
- Initial learning rate: 0.01
- L2 regularization: 1e-5
- Batch size: 4096
- Epochs: 50
- Loss function: Cross-Entropy (公式6, 7)
- 10-fold cross-validation

修改说明：
1. 使用修改后的GCN-MHA模型（无BatchNorm，有MaxPooling，单层分类器）
2. 使用修改后的图构建（仅双向流边）
3. 严格按照论文的评估流程

Paper Reference:
"GCN-MHA Method for Encrypted Malicious Traffic Detection and Classification"
Liu, Y.; Wang, S.; Zhang, Z.; et al. Electronics 2025, 14, 4627.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch_geometric.loader import DataLoader as GeometricDataLoader
from torch_geometric.data import Data
import numpy as np
from typing import Dict, List, Tuple, Optional
import logging
import time
from pathlib import Path
import json
from tqdm import tqdm
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)
from dataclasses import dataclass, field
import os

logger = logging.getLogger(__name__)


# ============================================================================
# Configuration (Table 8)
# ============================================================================

@dataclass
class DataConfig:
    """Data processing configuration."""
    num_features: int = 23  # 23-dimensional node features (Table 3)
    max_packets_per_flow: int = 1024
    flow_timeout: int = 30  # Algorithm 1: ≤30s timeout
    train_ratio: float = 0.8
    test_ratio: float = 0.2
    n_folds: int = 10  # 10-fold cross-validation


@dataclass
class ModelConfig:
    """Model architecture configuration (Table 2 and Table 8)."""
    input_dim: int = 23
    hidden_dim_1: int = 64  # GCN-1 output
    hidden_dim_2: int = 128  # GCN-2 output
    topk_ratio: float = 0.8  # TopKPooling ratio
    num_heads: int = 8  # Attention heads
    qkv_dim: int = 16  # Q/K/V dim per head (128/8=16)
    num_classes_binary: int = 2
    num_classes_multi: int = 6
    dropout: float = 0.2


@dataclass
class TrainingConfig:
    """Training configuration (Table 8)."""
    optimizer: str = "Adam"
    initial_lr: float = 0.01
    min_lr: float = 1e-4  # Cosine annealing minimum
    weight_decay: float = 1e-5  # L2 regularization
    epochs: int = 50
    batch_size: int = 4096
    patience: int = 10  # Early stopping
    seed: int = 42


@dataclass
class Config:
    """Main configuration."""
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    output_dir: str = "./outputs"
    checkpoint_dir: str = "./checkpoints"
    
    def __post_init__(self):
        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(self.checkpoint_dir, exist_ok=True)


# ============================================================================
# Multi-Head Attention (Section 3.3)
# ============================================================================

class MultiHeadAttention(nn.Module):
    """
    Multi-Head Attention mechanism.
    
    公式(8): Attention(Q, K, V) = Softmax(QK^T / √d_k) V
    公式(9): O^i = Attention(Q·W^Q_i, K·W^K_i, V·W^V_i)
    """
    
    def __init__(self, d_model: int = 128, num_heads: int = 8, dropout: float = 0.0):
        super().__init__()
        assert d_model % num_heads == 0
        
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        
        self._init_weights()
    
    def _init_weights(self):
        for m in [self.w_q, self.w_k, self.w_v, self.w_o]:
            nn.init.xavier_uniform_(m.weight)
            nn.init.zeros_(m.bias)
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size = x.size(0)
        
        q = self.w_q(x).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        k = self.w_k(x).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        v = self.w_v(x).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        
        # 公式(8): Scaled dot-product attention
        scores = torch.matmul(q, k.transpose(-2, -1)) / (self.d_k ** 0.5)
        attn_weights = torch.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        output = torch.matmul(attn_weights, v)
        output = output.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
        output = self.w_o(output)
        
        return output, attn_weights


# ============================================================================
# GCN-MHA Model (Section 3, Figure 1)
# ============================================================================

from torch_geometric.nn import GCNConv, TopKPooling, global_mean_pool


class GCNMHA(nn.Module):
    """
    Graph Convolutional Network with Multi-Head Attention.
    
    严格按照论文实现：
    - 无BatchNorm（论文未提及）
    - 有MaxPooling（论文公式3）
    - 单层线性分类器（Table 2）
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
        super().__init__()
        
        self.use_attention = use_attention
        self.hidden_dim_1 = hidden_dim_1
        self.hidden_dim_2 = hidden_dim_2
        
        # GCN Layer 1 (公式1) - 无BatchNorm
        self.gcn1 = GCNConv(input_dim, hidden_dim_1, add_self_loops=True, normalize=True)
        
        # TopKPooling (公式2)
        self.pool1 = TopKPooling(hidden_dim_1, ratio=topk_ratio)
        
        # GCN Layer 2 (公式4) - 无BatchNorm
        self.gcn2 = GCNConv(hidden_dim_1, hidden_dim_2, add_self_loops=True, normalize=True)
        
        self.dropout = nn.Dropout(dropout)
        
        # Multi-Head Attention (公式8-12)
        if use_attention:
            self.attention = MultiHeadAttention(d_model=hidden_dim_2, num_heads=num_heads, dropout=dropout)
        
        # Classifier - 单层线性 (Table 2: 128 -> C)
        self.classifier = nn.Linear(hidden_dim_2, num_classes)
        
        nn.init.xavier_uniform_(self.classifier.weight)
        nn.init.zeros_(self.classifier.bias)
    
    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, 
                batch: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        
        # GCN-1 + ReLU + Dropout (公式1)
        x = self.gcn1(x, edge_index)
        x = torch.relu(x)
        x = self.dropout(x)
        
        # TopKPooling (公式2)
        x, edge_index, _, batch, perm, score = self.pool1(x, edge_index, batch=batch)
        
        # MaxPooling feature enhancement (公式3)
        num_graphs = batch.max().item() + 1
        max_features = torch.zeros(num_graphs, x.size(1), device=x.device)
        for i in range(num_graphs):
            mask = batch == i
            if mask.sum() > 0:
                max_features[i] = x[mask].max(dim=0)[0]
        x = x * torch.sigmoid(max_features[batch])
        
        # GCN-2 + ReLU + Dropout (公式4)
        x = self.gcn2(x, edge_index)
        x = torch.relu(x)
        x = self.dropout(x)
        
        # Global Mean Pooling (公式5)
        x = global_mean_pool(x, batch)
        
        # Multi-Head Attention (公式8-12)
        attn_weights = None
        if self.use_attention:
            x_attn = x.unsqueeze(1)
            x_attn, attn_weights = self.attention(x_attn)
            x = x_attn.squeeze(1)
        
        # Classification
        logits = self.classifier(x)
        
        return logits, attn_weights


def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ============================================================================
# Metrics Calculator (Section 4.3, 公式13-16)
# ============================================================================

class MetricsCalculator:
    """
    Calculate evaluation metrics.
    
    公式(13): Precision = TP / (TP + FP)
    公式(14): Recall = TP / (TP + FN)
    公式(15): F1 = 2 * Precision * Recall / (Precision + Recall)
    公式(16): Accuracy = (TP + TN) / (TP + TN + FP + FN)
    """
    
    def __init__(self, num_classes: int = 6, class_names: Optional[List[str]] = None):
        self.num_classes = num_classes
        self.class_names = class_names or [f'Class_{i}' for i in range(num_classes)]
        self.reset()
    
    def reset(self):
        self.predictions = []
        self.labels = []
        self.probs = []
    
    def update(self, preds: torch.Tensor, labels: torch.Tensor, probs: Optional[torch.Tensor] = None):
        self.predictions.extend(preds.cpu().numpy())
        self.labels.extend(labels.cpu().numpy())
        if probs is not None:
            self.probs.extend(probs.cpu().numpy())
    
    def compute_metrics(self) -> Dict[str, float]:
        y_true = np.array(self.labels)
        y_pred = np.array(self.predictions)
        
        # 公式13-16
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, average='weighted', zero_division=0),
            'recall': recall_score(y_true, y_pred, average='weighted', zero_division=0),
            'f1': f1_score(y_true, y_pred, average='weighted', zero_division=0)
        }
        
        # Per-class metrics
        for i, name in enumerate(self.class_names[:self.num_classes]):
            y_true_binary = (y_true == i).astype(int)
            y_pred_binary = (y_pred == i).astype(int)
            
            metrics[f'{name}_precision'] = precision_score(y_true_binary, y_pred_binary, zero_division=0)
            metrics[f'{name}_recall'] = recall_score(y_true_binary, y_pred_binary, zero_division=0)
            metrics[f'{name}_f1'] = f1_score(y_true_binary, y_pred_binary, zero_division=0)
        
        # AUC-ROC if probabilities available
        if self.probs and self.num_classes == 2:
            try:
                y_prob = np.array(self.probs)[:, 1]
                metrics['auc_roc'] = roc_auc_score(y_true, y_prob)
            except:
                pass
        
        return metrics
    
    def compute_confusion_matrix(self) -> np.ndarray:
        return confusion_matrix(self.labels, self.predictions)


# ============================================================================
# Trainer (Section 4.4)
# ============================================================================

class Trainer:
    """
    Trainer for GCN-MHA model.
    
    Training settings (Table 8):
    - Optimizer: Adam (lr=0.01, weight_decay=1e-5)
    - Scheduler: CosineAnnealing (eta_min=1e-4)
    - Loss: CrossEntropy
    - Epochs: 50
    - Early stopping: patience=10
    """
    
    def __init__(self, model: nn.Module, config: Config, device: torch.device):
        self.model = model.to(device)
        self.config = config
        self.device = device
        
        # Loss function (公式6, 7)
        self.criterion = nn.CrossEntropyLoss()
        
        # Optimizer (Table 8)
        self.optimizer = optim.Adam(
            model.parameters(),
            lr=config.training.initial_lr,
            weight_decay=config.training.weight_decay
        )
        
        # Scheduler (Cosine Annealing)
        self.scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=config.training.epochs,
            eta_min=config.training.min_lr
        )
        
        self.metrics = MetricsCalculator(num_classes=config.model.num_classes_multi)
        
        self.history = {
            'train_loss': [], 'train_acc': [],
            'val_loss': [], 'val_acc': [],
            'val_precision': [], 'val_recall': [], 'val_f1': []
        }
        
        self.best_val_acc = 0.0
        self.patience_counter = 0
    
    def train_epoch(self, train_loader: GeometricDataLoader) -> Dict[str, float]:
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        
        for batch in tqdm(train_loader, desc='Training', leave=False):
            batch = batch.to(self.device)
            
            self.optimizer.zero_grad()
            logits, _ = self.model(batch.x, batch.edge_index, batch.batch)
            
            labels = batch.y
            loss = self.criterion(logits, labels)
            
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item() * batch.num_graphs
            correct += (logits.argmax(1) == labels).sum().item()
            total += batch.num_graphs
        
        return {'loss': total_loss / total, 'accuracy': correct / total}
    
    @torch.no_grad()
    def evaluate(self, val_loader: GeometricDataLoader) -> Dict[str, float]:
        self.model.eval()
        self.metrics.reset()
        total_loss = 0.0
        total = 0
        
        for batch in tqdm(val_loader, desc='Evaluating', leave=False):
            batch = batch.to(self.device)
            
            logits, _ = self.model(batch.x, batch.edge_index, batch.batch)
            labels = batch.y
            
            loss = self.criterion(logits, labels)
            total_loss += loss.item() * batch.num_graphs
            total += batch.num_graphs
            
            probs = torch.softmax(logits, dim=1)
            preds = logits.argmax(1)
            self.metrics.update(preds, labels, probs)
        
        metrics = self.metrics.compute_metrics()
        metrics['loss'] = total_loss / total
        return metrics
    
    def train(self, train_loader: GeometricDataLoader, val_loader: GeometricDataLoader,
              epochs: Optional[int] = None) -> Dict[str, List[float]]:
        epochs = epochs or self.config.training.epochs
        
        logger.info(f"Training for {epochs} epochs")
        logger.info(f"Model parameters: {count_parameters(self.model):,}")
        
        for epoch in range(epochs):
            start = time.time()
            
            train_metrics = self.train_epoch(train_loader)
            val_metrics = self.evaluate(val_loader)
            
            self.scheduler.step()
            lr = self.scheduler.get_last_lr()[0]
            
            # Update history
            self.history['train_loss'].append(train_metrics['loss'])
            self.history['train_acc'].append(train_metrics['accuracy'])
            self.history['val_loss'].append(val_metrics['loss'])
            self.history['val_acc'].append(val_metrics['accuracy'])
            self.history['val_precision'].append(val_metrics['precision'])
            self.history['val_recall'].append(val_metrics['recall'])
            self.history['val_f1'].append(val_metrics['f1'])
            
            elapsed = time.time() - start
            logger.info(
                f"Epoch {epoch+1}/{epochs} ({elapsed:.1f}s) | LR: {lr:.6f} | "
                f"Train: loss={train_metrics['loss']:.4f}, acc={train_metrics['accuracy']:.4f} | "
                f"Val: loss={val_metrics['loss']:.4f}, acc={val_metrics['accuracy']:.4f}, "
                f"P={val_metrics['precision']:.4f}, R={val_metrics['recall']:.4f}, F1={val_metrics['f1']:.4f}"
            )
            
            # Save best model
            if val_metrics['accuracy'] > self.best_val_acc:
                self.best_val_acc = val_metrics['accuracy']
                self.save_checkpoint('best_model.pt')
                logger.info(f"  -> New best: {self.best_val_acc:.4f}")
                self.patience_counter = 0
            else:
                self.patience_counter += 1
            
            # Early stopping
            if self.patience_counter >= self.config.training.patience:
                logger.info(f"Early stopping at epoch {epoch+1}")
                break
        
        return self.history
    
    def save_checkpoint(self, filename: str):
        path = Path(self.config.checkpoint_dir) / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'history': self.history,
            'best_val_acc': self.best_val_acc
        }, path)


# ============================================================================
# Data Utilities
# ============================================================================

def generate_synthetic_dataset(
    num_benign: int = 6868,
    num_malicious: int = 1652,
    num_nodes_range: Tuple[int, int] = (10, 100),
    num_features: int = 23,
    num_classes: int = 6
) -> Tuple[List[Data], List[int], List[int]]:
    """
    Generate synthetic dataset simulating Table 5 distribution.
    
    Benign: ~80%, Malicious: ~20%
    """
    graphs = []
    multi_labels = []
    binary_labels = []
    
    # Malicious category distribution (Table 5)
    mal_dist = {0: 0.40, 1: 0.44, 2: 0.02, 3: 0.01, 4: 0.03, 5: 0.10}
    
    # Benign samples
    for _ in range(num_benign):
        n = np.random.randint(*num_nodes_range)
        e = np.random.randint(n, n * 3)
        x = torch.randn(n, num_features)
        edge_index = torch.randint(0, n, (2, e))
        graphs.append(Data(x=x, edge_index=edge_index))
        multi_labels.append(-1)  # Benign
        binary_labels.append(0)
    
    # Malicious samples
    for _ in range(num_malicious):
        n = np.random.randint(*num_nodes_range)
        e = np.random.randint(n, n * 3)
        x = torch.randn(n, num_features)
        edge_index = torch.randint(0, n, (2, e))
        graphs.append(Data(x=x, edge_index=edge_index))
        
        # Sample category
        r = np.random.random()
        cum = 0
        label = 0
        for l, p in mal_dist.items():
            cum += p
            if r < cum:
                label = l
                break
        multi_labels.append(label)
        binary_labels.append(1)
    
    # Shuffle
    idx = np.random.permutation(len(graphs))
    graphs = [graphs[i] for i in idx]
    multi_labels = [multi_labels[i] for i in idx]
    binary_labels = [binary_labels[i] for i in idx]
    
    logger.info(f"Generated {len(graphs)} samples: {num_benign} benign, {num_malicious} malicious")
    return graphs, multi_labels, binary_labels


def create_data_loaders(graphs: List[Data], labels: List[int], binary_labels: List[int],
                       batch_size: int, train_ratio: float = 0.8
                       ) -> Tuple[GeometricDataLoader, GeometricDataLoader]:
    """Create train/test data loaders with stratified split."""
    
    # Prepare graphs with labels
    for i, g in enumerate(graphs):
        g.y = torch.tensor(max(0, labels[i]), dtype=torch.long)  # -1 -> 0 for benign
        g.y_binary = torch.tensor(binary_labels[i], dtype=torch.long)
    
    # Stratified split
    indices = np.arange(len(graphs))
    train_idx, test_idx = train_test_split(
        indices, train_size=train_ratio,
        stratify=binary_labels, random_state=42
    )
    
    train_graphs = [graphs[i] for i in train_idx]
    test_graphs = [graphs[i] for i in test_idx]
    
    train_loader = GeometricDataLoader(train_graphs, batch_size=batch_size, shuffle=True)
    test_loader = GeometricDataLoader(test_graphs, batch_size=batch_size, shuffle=False)
    
    logger.info(f"Train: {len(train_graphs)}, Test: {len(test_graphs)}")
    return train_loader, test_loader


def create_cv_folds(graphs: List[Data], labels: List[int], binary_labels: List[int],
                    n_folds: int = 10, batch_size: int = 4096):
    """Create k-fold cross-validation loaders."""
    
    for i, g in enumerate(graphs):
        g.y = torch.tensor(max(0, labels[i]), dtype=torch.long)
        g.y_binary = torch.tensor(binary_labels[i], dtype=torch.long)
    
    kfold = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
    indices = np.arange(len(graphs))
    
    for fold, (train_idx, val_idx) in enumerate(kfold.split(indices, binary_labels)):
        train_graphs = [graphs[i] for i in train_idx]
        val_graphs = [graphs[i] for i in val_idx]
        
        train_loader = GeometricDataLoader(train_graphs, batch_size=batch_size, shuffle=True)
        val_loader = GeometricDataLoader(val_graphs, batch_size=batch_size, shuffle=False)
        
        yield fold, train_loader, val_loader


# ============================================================================
# Cross-Validation (Section 4.4)
# ============================================================================

def train_with_cv(config: Config, graphs: List[Data], labels: List[int], 
                  binary_labels: List[int], n_folds: int = 10) -> Dict[str, float]:
    """
    10-fold cross-validation as described in Section 4.4.
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    fold_results = []
    
    for fold, train_loader, val_loader in create_cv_folds(
        graphs, labels, binary_labels, n_folds, config.training.batch_size
    ):
        logger.info(f"\n{'='*50}")
        logger.info(f"Fold {fold+1}/{n_folds}")
        logger.info(f"{'='*50}")
        
        # Fresh model for each fold
        model = GCNMHA(
            input_dim=config.model.input_dim,
            hidden_dim_1=config.model.hidden_dim_1,
            hidden_dim_2=config.model.hidden_dim_2,
            num_heads=config.model.num_heads,
            num_classes=config.model.num_classes_multi,
            topk_ratio=config.model.topk_ratio,
            dropout=config.model.dropout
        )
        
        trainer = Trainer(model, config, device)
        trainer.train(train_loader, val_loader)
        
        metrics = trainer.evaluate(val_loader)
        fold_results.append(metrics)
        
        logger.info(f"Fold {fold+1} - Acc: {metrics['accuracy']:.4f}, "
                   f"P: {metrics['precision']:.4f}, R: {metrics['recall']:.4f}, F1: {metrics['f1']:.4f}")
    
    # Average results
    avg = {}
    for key in ['accuracy', 'precision', 'recall', 'f1']:
        values = [r[key] for r in fold_results]
        avg[f'{key}_mean'] = np.mean(values)
        avg[f'{key}_std'] = np.std(values)
    
    logger.info(f"\n{'='*50}")
    logger.info("Cross-Validation Results (mean ± std):")
    logger.info(f"  Accuracy:  {avg['accuracy_mean']:.4f} ± {avg['accuracy_std']:.4f}")
    logger.info(f"  Precision: {avg['precision_mean']:.4f} ± {avg['precision_std']:.4f}")
    logger.info(f"  Recall:    {avg['recall_mean']:.4f} ± {avg['recall_std']:.4f}")
    logger.info(f"  F1-Score:  {avg['f1_mean']:.4f} ± {avg['f1_std']:.4f}")
    
    return avg


# ============================================================================
# Main
# ============================================================================

def main():
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    
    logger.info("="*60)
    logger.info("GCN-MHA Training (Paper-Compliant Version)")
    logger.info("="*60)
    
    config = Config()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Device: {device}")
    
    # Set seed
    torch.manual_seed(config.training.seed)
    np.random.seed(config.training.seed)
    
    # Generate synthetic data (simulating Table 5)
    logger.info("\nGenerating synthetic dataset (Table 5 distribution)...")
    graphs, labels, binary_labels = generate_synthetic_dataset(
        num_benign=6868,
        num_malicious=1652
    )
    
    # Simple train/test split
    logger.info("\n" + "="*50)
    logger.info("Training with train/test split")
    logger.info("="*50)
    
    train_loader, test_loader = create_data_loaders(
        graphs, labels, binary_labels,
        config.training.batch_size, config.data.train_ratio
    )
    
    # Create model
    model = GCNMHA(
        input_dim=config.model.input_dim,
        hidden_dim_1=config.model.hidden_dim_1,
        hidden_dim_2=config.model.hidden_dim_2,
        num_heads=config.model.num_heads,
        num_classes=config.model.num_classes_multi,
        topk_ratio=config.model.topk_ratio,
        dropout=config.model.dropout
    )
    
    logger.info(f"\nModel parameters: {count_parameters(model):,}")
    
    # Train
    trainer = Trainer(model, config, device)
    history = trainer.train(train_loader, test_loader)
    
    # Final evaluation
    logger.info("\n" + "="*50)
    logger.info("Final Evaluation")
    logger.info("="*50)
    
    final_metrics = trainer.evaluate(test_loader)
    logger.info(f"Accuracy:  {final_metrics['accuracy']:.4f}")
    logger.info(f"Precision: {final_metrics['precision']:.4f}")
    logger.info(f"Recall:    {final_metrics['recall']:.4f}")
    logger.info(f"F1-Score:  {final_metrics['f1']:.4f}")
    
    # Save results
    results_path = Path(config.output_dir) / 'training_results.json'
    with open(results_path, 'w') as f:
        json.dump({
            'history': {k: [float(v) for v in vals] for k, vals in history.items()},
            'final_metrics': {k: float(v) if isinstance(v, (float, np.floating)) else v 
                            for k, v in final_metrics.items()}
        }, f, indent=2)
    logger.info(f"\nResults saved to {results_path}")
    
    # Optional: 10-fold CV
    # logger.info("\n" + "="*50)
    # logger.info("10-Fold Cross-Validation")
    # logger.info("="*50)
    # cv_results = train_with_cv(config, graphs, labels, binary_labels, n_folds=10)
    
    logger.info("\nTraining complete!")


if __name__ == "__main__":
    main()
