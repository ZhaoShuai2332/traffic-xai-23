"""
GCN-MHA 二分类训练脚本

基于论文 Section 4.4 的描述实现：
"This article addresses a two-tier classification task. The first tier performs binary
detection, distinguishing malicious traffic from benign traffic, where benign is labeled
as 0 and malicious as 1."

训练数据分布（Table 5）：
- 良性流量 (Benign): 68,678 样本 (80.6%)
- 恶意流量 (Malicious): 16,515 样本 (19.4%)
  - Chat: 6,523
  - Email: 7,312
  - File: 276
  - P2P: 178
  - Stream: 445
  - VoIP: 1,781

损失函数：Binary Cross-Entropy (公式6)
L_binary = -1/N * Σ[y_i * log(p_i) + (1-y_i) * log(1-p_i)]

其中：
- y_i ∈ {0, 1} 是样本i的真实标签（1为恶意，0为正常）
- p_i 是模型预测样本i为恶意流量的概率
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

# 导入模型和配置
from config import get_config, Config
from models import GCNMHA, count_parameters

logger = logging.getLogger(__name__)


# ============================================================================
# 二分类模型定义
# ============================================================================

class GCNMHABinaryClassifier(GCNMHA):
    """
    GCN-MHA 二分类模型
    
    实现论文 Section 4.4 描述的第一层分类：
    - 输入: 图结构的网络流量数据
    - 输出: 二分类预测 (0: benign, 1: malicious)
    
    架构与多分类模型相同，仅输出层改为2类
    """
    
    def __init__(self,
                 input_dim: int = 23,
                 hidden_dim_1: int = 64,
                 hidden_dim_2: int = 128,
                 num_heads: int = 8,
                 topk_ratio: float = 0.8,
                 dropout: float = 0.2,
                 use_attention: bool = True):
        """
        初始化二分类模型
        
        Args:
            input_dim: 输入特征维度 (23维，见Table 3)
            hidden_dim_1: 第一GCN层隐藏维度 (64，见Table 2)
            hidden_dim_2: 第二GCN层隐藏维度 (128，见Table 2)
            num_heads: 注意力头数 (8，见Table 8)
            topk_ratio: TopKPooling比率 (0.8，见Table 2)
            dropout: Dropout率 (0.2，见Table 8)
            use_attention: 是否使用多头注意力
        """
        super().__init__(
            input_dim=input_dim,
            hidden_dim_1=hidden_dim_1,
            hidden_dim_2=hidden_dim_2,
            num_heads=num_heads,
            num_classes=2,  # 二分类：benign(0) vs malicious(1)
            topk_ratio=topk_ratio,
            dropout=dropout,
            use_attention=use_attention
        )
        
        logger.info("Initialized GCN-MHA Binary Classifier")
        logger.info(f"  - Input dim: {input_dim}")
        logger.info(f"  - Hidden dims: {hidden_dim_1} -> {hidden_dim_2}")
        logger.info(f"  - Attention heads: {num_heads}")
        logger.info(f"  - Output: 2 classes (benign/malicious)")


# ============================================================================
# 二分类损失函数 (公式6)
# ============================================================================

class BinaryCrossEntropyLoss(nn.Module):
    """
    二分类交叉熵损失函数
    
    实现论文公式(6):
    L_binary = -1/N * Σ[y_i * log(p_i) + (1-y_i) * log(1-p_i)]
    
    其中:
    - N: 批次中的样本数量
    - y_i ∈ {0, 1}: 样本i的真实标签 (1=恶意, 0=正常)
    - p_i: 模型预测样本i为恶意流量的概率
    """
    
    def __init__(self, pos_weight: Optional[torch.Tensor] = None):
        """
        初始化损失函数
        
        Args:
            pos_weight: 正类权重，用于处理类别不平衡
                       根据Table 5，恶意:良性 ≈ 1:4，可设置pos_weight=4
        """
        super().__init__()
        self.pos_weight = pos_weight
        
    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        计算二分类交叉熵损失
        
        Args:
            logits: 模型输出的logits (batch_size, 2)
            targets: 真实标签 (batch_size,)，值为0或1
            
        Returns:
            标量损失值
        """
        # 使用CrossEntropyLoss（内部会应用softmax）
        if self.pos_weight is not None:
            # 创建权重张量 [weight_class_0, weight_class_1]
            weight = torch.tensor([1.0, self.pos_weight.item()], device=logits.device)
            loss_fn = nn.CrossEntropyLoss(weight=weight)
        else:
            loss_fn = nn.CrossEntropyLoss()
        
        return loss_fn(logits, targets)


# ============================================================================
# 二分类评估指标
# ============================================================================

class BinaryMetricsCalculator:
    """
    二分类评估指标计算器
    
    计算论文Section 4.3中描述的评估指标：
    - Accuracy (公式16)
    - Precision (公式13)
    - Recall (公式14)
    - F1-Score (公式15)
    - AUC-ROC
    """
    
    def __init__(self):
        """初始化指标计算器"""
        self.reset()
        self.class_names = ['Benign', 'Malicious']
        
    def reset(self):
        """重置累积的预测结果"""
        self.all_predictions = []
        self.all_labels = []
        self.all_probs = []
        
    def update(self, 
               predictions: torch.Tensor, 
               labels: torch.Tensor,
               probs: Optional[torch.Tensor] = None):
        """
        更新预测结果
        
        Args:
            predictions: 预测类别 (batch_size,)
            labels: 真实标签 (batch_size,)
            probs: 预测概率 (batch_size, 2)
        """
        self.all_predictions.extend(predictions.cpu().numpy())
        self.all_labels.extend(labels.cpu().numpy())
        
        if probs is not None:
            # 获取恶意类(类1)的概率
            malicious_probs = probs[:, 1].cpu().numpy()
            self.all_probs.extend(malicious_probs)
    
    def compute_metrics(self) -> Dict[str, float]:
        """
        计算所有评估指标
        
        Returns:
            包含各项指标的字典
        """
        y_true = np.array(self.all_labels)
        y_pred = np.array(self.all_predictions)
        
        # 基础指标 (公式13-16)
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, pos_label=1, zero_division=0),
            'recall': recall_score(y_true, y_pred, pos_label=1, zero_division=0),
            'f1': f1_score(y_true, y_pred, pos_label=1, zero_division=0)
        }
        
        # AUC-ROC (如果有概率预测)
        if self.all_probs:
            y_prob = np.array(self.all_probs)
            try:
                metrics['auc_roc'] = roc_auc_score(y_true, y_prob)
            except ValueError:
                metrics['auc_roc'] = 0.0
        
        # 混淆矩阵元素
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        metrics['true_negative'] = int(tn)
        metrics['false_positive'] = int(fp)
        metrics['false_negative'] = int(fn)
        metrics['true_positive'] = int(tp)
        
        # 特异度 (Specificity)
        metrics['specificity'] = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        
        return metrics
    
    def compute_confusion_matrix(self) -> np.ndarray:
        """计算混淆矩阵"""
        y_true = np.array(self.all_labels)
        y_pred = np.array(self.all_predictions)
        return confusion_matrix(y_true, y_pred, labels=[0, 1])
    
    def get_classification_report(self) -> str:
        """获取详细分类报告"""
        y_true = np.array(self.all_labels)
        y_pred = np.array(self.all_predictions)
        return classification_report(
            y_true, y_pred, 
            target_names=self.class_names,
            digits=4
        )


# ============================================================================
# 二分类数据集处理
# ============================================================================

class BinaryTrafficDataset:
    """
    二分类流量数据集
    
    根据论文Table 5的描述处理数据：
    - 良性流量 (label=0): 68,678 样本
    - 恶意流量 (label=1): 16,515 样本
    
    数据集划分：
    - 训练集: 80%
    - 测试集: 20%
    """
    
    # 恶意流量子类别（用于从多分类标签转换）
    MALICIOUS_CATEGORIES = ['Chat', 'Email', 'File', 'P2P', 'Stream', 'VoIP']
    
    def __init__(self, graphs: List[Data], multi_labels: List[int], 
                 binary_labels: Optional[List[int]] = None):
        """
        初始化数据集
        
        Args:
            graphs: 图数据列表
            multi_labels: 多分类标签（6类恶意流量）
            binary_labels: 二分类标签（可选，如果没有则从multi_labels推断）
        """
        self.graphs = graphs
        self.multi_labels = multi_labels
        
        # 如果提供了二分类标签，直接使用
        if binary_labels is not None:
            self.binary_labels = binary_labels
        else:
            # 否则，假设所有multi_labels都是恶意流量（标签1）
            # 在实际使用中，需要正确区分良性和恶意样本
            self.binary_labels = [1] * len(graphs)
            logger.warning("Binary labels not provided, assuming all samples are malicious")
        
        self._log_distribution()
    
    def _log_distribution(self):
        """记录数据分布"""
        benign_count = sum(1 for l in self.binary_labels if l == 0)
        malicious_count = sum(1 for l in self.binary_labels if l == 1)
        
        logger.info(f"Dataset distribution:")
        logger.info(f"  - Benign (0): {benign_count} ({100*benign_count/len(self.binary_labels):.1f}%)")
        logger.info(f"  - Malicious (1): {malicious_count} ({100*malicious_count/len(self.binary_labels):.1f}%)")
    
    def get_class_weights(self) -> torch.Tensor:
        """
        计算类别权重用于处理不平衡
        
        根据Table 5，良性:恶意 ≈ 4:1，因此恶意类权重应为4
        
        Returns:
            正类(恶意)的权重
        """
        benign_count = sum(1 for l in self.binary_labels if l == 0)
        malicious_count = sum(1 for l in self.binary_labels if l == 1)
        
        if malicious_count > 0:
            pos_weight = benign_count / malicious_count
        else:
            pos_weight = 1.0
            
        logger.info(f"Calculated pos_weight for class imbalance: {pos_weight:.2f}")
        return torch.tensor([pos_weight])
    
    def create_data_loaders(self, 
                           batch_size: int = 4096,
                           train_ratio: float = 0.8,
                           random_state: int = 42) -> Tuple[GeometricDataLoader, GeometricDataLoader]:
        """
        创建训练和测试数据加载器
        
        Args:
            batch_size: 批大小 (默认4096，见Table 8)
            train_ratio: 训练集比例 (默认0.8)
            random_state: 随机种子
            
        Returns:
            (train_loader, test_loader)
        """
        # 分层采样划分
        indices = np.arange(len(self.graphs))
        train_idx, test_idx = train_test_split(
            indices,
            train_size=train_ratio,
            stratify=self.binary_labels,
            random_state=random_state
        )
        
        # 创建训练集和测试集
        train_graphs = [self._prepare_graph(i) for i in train_idx]
        test_graphs = [self._prepare_graph(i) for i in test_idx]
        
        # 创建数据加载器
        train_loader = GeometricDataLoader(
            train_graphs,
            batch_size=batch_size,
            shuffle=True
        )
        
        test_loader = GeometricDataLoader(
            test_graphs,
            batch_size=batch_size,
            shuffle=False
        )
        
        logger.info(f"Created data loaders:")
        logger.info(f"  - Train: {len(train_graphs)} samples, {len(train_loader)} batches")
        logger.info(f"  - Test: {len(test_graphs)} samples, {len(test_loader)} batches")
        
        return train_loader, test_loader
    
    def _prepare_graph(self, idx: int) -> Data:
        """准备单个图数据，添加二分类标签"""
        graph = self.graphs[idx].clone()
        graph.y = torch.tensor(self.binary_labels[idx], dtype=torch.long)
        graph.y_multi = torch.tensor(self.multi_labels[idx], dtype=torch.long)
        return graph
    
    def create_cv_folds(self, 
                        n_folds: int = 10,
                        batch_size: int = 4096,
                        random_state: int = 42):
        """
        创建K折交叉验证数据加载器
        
        实现论文Section 4.4描述的10折交叉验证
        
        Args:
            n_folds: 折数 (默认10)
            batch_size: 批大小
            random_state: 随机种子
            
        Yields:
            (fold_idx, train_loader, val_loader)
        """
        kfold = StratifiedKFold(
            n_splits=n_folds,
            shuffle=True,
            random_state=random_state
        )
        
        indices = np.arange(len(self.graphs))
        
        for fold_idx, (train_idx, val_idx) in enumerate(kfold.split(indices, self.binary_labels)):
            train_graphs = [self._prepare_graph(i) for i in train_idx]
            val_graphs = [self._prepare_graph(i) for i in val_idx]
            
            train_loader = GeometricDataLoader(
                train_graphs,
                batch_size=batch_size,
                shuffle=True
            )
            
            val_loader = GeometricDataLoader(
                val_graphs,
                batch_size=batch_size,
                shuffle=False
            )
            
            yield fold_idx, train_loader, val_loader


# ============================================================================
# 二分类训练器
# ============================================================================

class BinaryTrainer:
    """
    二分类训练器
    
    实现论文Section 4.4中描述的训练流程：
    - 优化器: Adam
    - 学习率: 0.01，使用余弦退火策略
    - 损失函数: Binary Cross-Entropy (公式6)
    - 正则化: L2, weight_decay=1e-5
    - 早停: 监控验证准确率
    """
    
    def __init__(self,
                 model: nn.Module,
                 config: Config,
                 device: torch.device,
                 pos_weight: Optional[torch.Tensor] = None):
        """
        初始化训练器
        
        Args:
            model: GCN-MHA二分类模型
            config: 配置对象
            device: 训练设备
            pos_weight: 正类权重，用于处理类别不平衡
        """
        self.model = model.to(device)
        self.config = config
        self.device = device
        
        # 损失函数 - Binary Cross-Entropy (公式6)
        self.criterion = BinaryCrossEntropyLoss(pos_weight=pos_weight)
        
        # 优化器 - Adam (Table 8)
        self.optimizer = optim.Adam(
            model.parameters(),
            lr=config.training.initial_lr,  # 0.01
            weight_decay=config.training.weight_decay  # 1e-5
        )
        
        # 学习率调度器 - 余弦退火
        self.scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=config.training.epochs,  # 50
            eta_min=config.training.min_lr  # 1e-4
        )
        
        # 评估指标
        self.metrics = BinaryMetricsCalculator()
        
        # 训练历史
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': [],
            'val_precision': [],
            'val_recall': [],
            'val_f1': [],
            'val_auc': [],
            'learning_rate': []
        }
        
        # 早停
        self.best_val_acc = 0.0
        self.patience_counter = 0
        self.patience = config.training.patience
        
        logger.info("Initialized Binary Trainer")
        logger.info(f"  - Optimizer: Adam (lr={config.training.initial_lr})")
        logger.info(f"  - Scheduler: CosineAnnealing (eta_min={config.training.min_lr})")
        logger.info(f"  - Loss: BinaryCrossEntropy" + 
                   (f" (pos_weight={pos_weight.item():.2f})" if pos_weight is not None else ""))
    
    def train_epoch(self, train_loader: GeometricDataLoader) -> Dict[str, float]:
        """
        训练一个epoch
        
        Args:
            train_loader: 训练数据加载器
            
        Returns:
            训练指标字典
        """
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        
        pbar = tqdm(train_loader, desc='Training', leave=False)
        for batch in pbar:
            batch = batch.to(self.device)
            
            # 前向传播
            self.optimizer.zero_grad()
            logits, _ = self.model(batch.x, batch.edge_index, batch.batch)
            
            # 获取二分类标签
            labels = batch.y
            
            # 计算损失 (公式6)
            loss = self.criterion(logits, labels)
            
            # 反向传播
            loss.backward()
            self.optimizer.step()
            
            # 统计
            total_loss += loss.item() * batch.num_graphs
            predictions = logits.argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += batch.num_graphs
            
            # 更新进度条
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{correct/total:.4f}'
            })
        
        return {
            'loss': total_loss / total,
            'accuracy': correct / total
        }
    
    @torch.no_grad()
    def evaluate(self, val_loader: GeometricDataLoader) -> Dict[str, float]:
        """
        评估模型
        
        Args:
            val_loader: 验证数据加载器
            
        Returns:
            评估指标字典
        """
        self.model.eval()
        self.metrics.reset()
        
        total_loss = 0.0
        total = 0
        
        for batch in tqdm(val_loader, desc='Evaluating', leave=False):
            batch = batch.to(self.device)
            
            # 前向传播
            logits, _ = self.model(batch.x, batch.edge_index, batch.batch)
            labels = batch.y
            
            # 计算损失
            loss = self.criterion(logits, labels)
            total_loss += loss.item() * batch.num_graphs
            total += batch.num_graphs
            
            # 获取预测
            probs = torch.softmax(logits, dim=1)
            predictions = logits.argmax(dim=1)
            
            # 更新指标
            self.metrics.update(predictions, labels, probs)
        
        # 计算最终指标
        metrics = self.metrics.compute_metrics()
        metrics['loss'] = total_loss / total
        
        return metrics
    
    def train(self,
              train_loader: GeometricDataLoader,
              val_loader: GeometricDataLoader,
              epochs: Optional[int] = None) -> Dict[str, List[float]]:
        """
        完整训练流程
        
        Args:
            train_loader: 训练数据加载器
            val_loader: 验证数据加载器
            epochs: 训练轮数
            
        Returns:
            训练历史
        """
        epochs = epochs or self.config.training.epochs
        
        logger.info(f"Starting binary classification training for {epochs} epochs")
        logger.info(f"Model parameters: {count_parameters(self.model):,}")
        
        for epoch in range(epochs):
            start_time = time.time()
            
            # 训练
            train_metrics = self.train_epoch(train_loader)
            
            # 评估
            val_metrics = self.evaluate(val_loader)
            
            # 更新学习率
            self.scheduler.step()
            current_lr = self.scheduler.get_last_lr()[0]
            
            # 更新历史
            self.history['train_loss'].append(train_metrics['loss'])
            self.history['train_acc'].append(train_metrics['accuracy'])
            self.history['val_loss'].append(val_metrics['loss'])
            self.history['val_acc'].append(val_metrics['accuracy'])
            self.history['val_precision'].append(val_metrics['precision'])
            self.history['val_recall'].append(val_metrics['recall'])
            self.history['val_f1'].append(val_metrics['f1'])
            self.history['val_auc'].append(val_metrics.get('auc_roc', 0.0))
            self.history['learning_rate'].append(current_lr)
            
            # 日志
            epoch_time = time.time() - start_time
            logger.info(
                f"Epoch {epoch+1}/{epochs} ({epoch_time:.1f}s) | "
                f"LR: {current_lr:.6f} | "
                f"Train Loss: {train_metrics['loss']:.4f}, Acc: {train_metrics['accuracy']:.4f} | "
                f"Val Loss: {val_metrics['loss']:.4f}, Acc: {val_metrics['accuracy']:.4f}, "
                f"P: {val_metrics['precision']:.4f}, R: {val_metrics['recall']:.4f}, "
                f"F1: {val_metrics['f1']:.4f}"
            )
            
            # 保存最佳模型
            if val_metrics['accuracy'] > self.best_val_acc:
                self.best_val_acc = val_metrics['accuracy']
                self.save_checkpoint('best_binary_model.pt')
                logger.info(f"  -> New best model saved (acc: {self.best_val_acc:.4f})")
                self.patience_counter = 0
            else:
                self.patience_counter += 1
            
            # 早停
            if self.patience_counter >= self.patience:
                logger.info(f"Early stopping triggered at epoch {epoch+1}")
                break
        
        return self.history
    
    def save_checkpoint(self, filename: str):
        """保存模型检查点"""
        path = Path(self.config.checkpoint_dir) / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'history': self.history,
            'best_val_acc': self.best_val_acc
        }, path)
    
    def load_checkpoint(self, filename: str):
        """加载模型检查点"""
        path = Path(self.config.checkpoint_dir) / filename
        checkpoint = torch.load(path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.history = checkpoint['history']
        self.best_val_acc = checkpoint['best_val_acc']


# ============================================================================
# 10折交叉验证
# ============================================================================

def train_with_cross_validation(
    config: Config,
    dataset: BinaryTrafficDataset,
    n_folds: int = 10
) -> Dict[str, float]:
    """
    使用K折交叉验证训练
    
    实现论文Section 4.4描述的10折交叉验证：
    "To ensure reliable results, we used 10-fold cross-validation"
    
    Args:
        config: 配置对象
        dataset: 二分类数据集
        n_folds: 折数
        
    Returns:
        平均指标
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    pos_weight = dataset.get_class_weights()
    
    fold_results = []
    
    for fold_idx, train_loader, val_loader in dataset.create_cv_folds(
        n_folds=n_folds,
        batch_size=config.training.batch_size
    ):
        logger.info(f"\n{'='*60}")
        logger.info(f"Fold {fold_idx + 1}/{n_folds}")
        logger.info(f"{'='*60}")
        
        # 为每折创建新模型
        model = GCNMHABinaryClassifier(
            input_dim=config.model.input_dim,
            hidden_dim_1=config.model.hidden_dim_1,
            hidden_dim_2=config.model.hidden_dim_2,
            num_heads=config.model.num_heads,
            topk_ratio=config.model.topk_ratio,
            dropout=config.model.dropout
        )
        
        # 创建训练器
        trainer = BinaryTrainer(model, config, device, pos_weight)
        
        # 训练
        trainer.train(train_loader, val_loader)
        
        # 最终评估
        final_metrics = trainer.evaluate(val_loader)
        fold_results.append(final_metrics)
        
        logger.info(f"\nFold {fold_idx + 1} Results:")
        logger.info(f"  Accuracy:  {final_metrics['accuracy']:.4f}")
        logger.info(f"  Precision: {final_metrics['precision']:.4f}")
        logger.info(f"  Recall:    {final_metrics['recall']:.4f}")
        logger.info(f"  F1-Score:  {final_metrics['f1']:.4f}")
        logger.info(f"  AUC-ROC:   {final_metrics.get('auc_roc', 0.0):.4f}")
    
    # 计算平均结果
    avg_results = {}
    for key in ['accuracy', 'precision', 'recall', 'f1', 'auc_roc']:
        values = [r.get(key, 0.0) for r in fold_results]
        avg_results[f'{key}_mean'] = np.mean(values)
        avg_results[f'{key}_std'] = np.std(values)
    
    logger.info(f"\n{'='*60}")
    logger.info("Cross-Validation Results (mean ± std):")
    logger.info(f"{'='*60}")
    logger.info(f"  Accuracy:  {avg_results['accuracy_mean']:.4f} ± {avg_results['accuracy_std']:.4f}")
    logger.info(f"  Precision: {avg_results['precision_mean']:.4f} ± {avg_results['precision_std']:.4f}")
    logger.info(f"  Recall:    {avg_results['recall_mean']:.4f} ± {avg_results['recall_std']:.4f}")
    logger.info(f"  F1-Score:  {avg_results['f1_mean']:.4f} ± {avg_results['f1_std']:.4f}")
    logger.info(f"  AUC-ROC:   {avg_results['auc_roc_mean']:.4f} ± {avg_results['auc_roc_std']:.4f}")
    
    return avg_results


# ============================================================================
# 合成数据集生成（用于测试）
# ============================================================================

def generate_synthetic_binary_dataset(
    num_benign: int = 6868,
    num_malicious: int = 1652,
    num_nodes_range: Tuple[int, int] = (10, 100),
    num_features: int = 23
) -> Tuple[List[Data], List[int], List[int]]:
    """
    生成合成二分类数据集
    
    模拟论文Table 5的数据分布：
    - 良性流量约占80%
    - 恶意流量约占20%
    
    Args:
        num_benign: 良性样本数
        num_malicious: 恶意样本数
        num_nodes_range: 每个图的节点数范围
        num_features: 节点特征维度
        
    Returns:
        (graphs, multi_labels, binary_labels)
    """
    graphs = []
    multi_labels = []
    binary_labels = []
    
    # 恶意流量子类别分布（模拟Table 5）
    malicious_distribution = {
        0: 0.40,  # Chat: 6523/16515 ≈ 40%
        1: 0.44,  # Email: 7312/16515 ≈ 44%
        2: 0.02,  # File: 276/16515 ≈ 2%
        3: 0.01,  # P2P: 178/16515 ≈ 1%
        4: 0.03,  # Stream: 445/16515 ≈ 3%
        5: 0.10   # VoIP: 1781/16515 ≈ 10%
    }
    
    # 生成良性样本
    for _ in range(num_benign):
        graph = _create_random_graph(num_nodes_range, num_features)
        graphs.append(graph)
        multi_labels.append(-1)  # -1 表示良性（非恶意类别）
        binary_labels.append(0)  # 良性
    
    # 生成恶意样本
    for _ in range(num_malicious):
        graph = _create_random_graph(num_nodes_range, num_features)
        
        # 根据分布选择恶意子类别
        r = np.random.random()
        cumsum = 0
        multi_label = 0
        for label, prob in malicious_distribution.items():
            cumsum += prob
            if r < cumsum:
                multi_label = label
                break
        
        graphs.append(graph)
        multi_labels.append(multi_label)
        binary_labels.append(1)  # 恶意
    
    # 打乱数据
    indices = np.random.permutation(len(graphs))
    graphs = [graphs[i] for i in indices]
    multi_labels = [multi_labels[i] for i in indices]
    binary_labels = [binary_labels[i] for i in indices]
    
    logger.info(f"Generated synthetic dataset:")
    logger.info(f"  - Total: {len(graphs)} samples")
    logger.info(f"  - Benign: {num_benign} ({100*num_benign/(num_benign+num_malicious):.1f}%)")
    logger.info(f"  - Malicious: {num_malicious} ({100*num_malicious/(num_benign+num_malicious):.1f}%)")
    
    return graphs, multi_labels, binary_labels


def _create_random_graph(num_nodes_range: Tuple[int, int], num_features: int) -> Data:
    """创建随机图"""
    num_nodes = np.random.randint(*num_nodes_range)
    num_edges = np.random.randint(num_nodes, num_nodes * 3)
    
    x = torch.randn(num_nodes, num_features)
    edge_index = torch.randint(0, num_nodes, (2, num_edges))
    
    return Data(x=x, edge_index=edge_index)


# ============================================================================
# 主函数
# ============================================================================

def main():
    """主函数 - 二分类训练"""
    # 设置日志
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    
    logger.info("="*60)
    logger.info("GCN-MHA Binary Classification Training")
    logger.info("Based on paper Section 4.4: Two-tier classification (Tier 1)")
    logger.info("="*60)
    
    # 加载配置
    config = get_config()
    
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    
    # 设置随机种子
    torch.manual_seed(config.training.seed)
    np.random.seed(config.training.seed)
    
    # 尝试加载真实数据，否则使用合成数据
    data_path = Path('data/processed/processed_data.pkl')
    
    if data_path.exists():
        logger.info(f"Loading data from {data_path}")
        import pickle
        with open(data_path, 'rb') as f:
            data = pickle.load(f)
        
        if isinstance(data, dict):
            graphs = data.get('graphs', data)
            multi_labels = data.get('labels', [0] * len(graphs))
            binary_labels = data.get('binary_labels', [1] * len(graphs))
        else:
            graphs = data
            multi_labels = [g.y.item() if hasattr(g, 'y') else 0 for g in graphs]
            binary_labels = [g.y_binary.item() if hasattr(g, 'y_binary') else 1 for g in graphs]
    else:
        logger.info("Real data not found, generating synthetic dataset")
        logger.info("Simulating Table 5 distribution (80% benign, 20% malicious)")
        
        graphs, multi_labels, binary_labels = generate_synthetic_binary_dataset(
            num_benign=6868,   # 模拟 68,678 的 1/10
            num_malicious=1652  # 模拟 16,515 的 1/10
        )
    
    # 创建数据集
    dataset = BinaryTrafficDataset(graphs, multi_labels, binary_labels)
    
    # 获取类别权重
    pos_weight = dataset.get_class_weights()
    
    # 创建数据加载器
    train_loader, test_loader = dataset.create_data_loaders(
        batch_size=config.training.batch_size,
        train_ratio=config.data.train_ratio
    )
    
    # 创建模型
    model = GCNMHABinaryClassifier(
        input_dim=config.model.input_dim,
        hidden_dim_1=config.model.hidden_dim_1,
        hidden_dim_2=config.model.hidden_dim_2,
        num_heads=config.model.num_heads,
        topk_ratio=config.model.topk_ratio,
        dropout=config.model.dropout
    )
    
    logger.info(f"\nModel Architecture:")
    logger.info(f"  Parameters: {count_parameters(model):,}")
    
    # 创建训练器
    trainer = BinaryTrainer(model, config, device, pos_weight)
    
    # 训练
    logger.info("\n" + "="*60)
    logger.info("Starting Training (Simple Train/Test Split)")
    logger.info("="*60)
    
    history = trainer.train(train_loader, test_loader)
    
    # 最终评估
    logger.info("\n" + "="*60)
    logger.info("Final Evaluation on Test Set")
    logger.info("="*60)
    
    final_metrics = trainer.evaluate(test_loader)
    
    logger.info(f"\nBinary Classification Results:")
    logger.info(f"  Accuracy:    {final_metrics['accuracy']:.4f}")
    logger.info(f"  Precision:   {final_metrics['precision']:.4f}")
    logger.info(f"  Recall:      {final_metrics['recall']:.4f}")
    logger.info(f"  F1-Score:    {final_metrics['f1']:.4f}")
    logger.info(f"  AUC-ROC:     {final_metrics.get('auc_roc', 0.0):.4f}")
    logger.info(f"  Specificity: {final_metrics['specificity']:.4f}")
    
    logger.info(f"\nConfusion Matrix:")
    logger.info(f"  TN: {final_metrics['true_negative']:>6}  FP: {final_metrics['false_positive']:>6}")
    logger.info(f"  FN: {final_metrics['false_negative']:>6}  TP: {final_metrics['true_positive']:>6}")
    
    logger.info(f"\nClassification Report:")
    logger.info(trainer.metrics.get_classification_report())
    
    # 保存结果
    results_path = Path(config.output_dir) / 'binary_training_results.json'
    results_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(results_path, 'w') as f:
        json.dump({
            'history': {k: [float(v) for v in vals] for k, vals in history.items()},
            'final_metrics': {k: float(v) if isinstance(v, (float, np.floating)) else v 
                            for k, v in final_metrics.items()}
        }, f, indent=2)
    
    logger.info(f"\nResults saved to {results_path}")
    
    # 可选：10折交叉验证
    # logger.info("\n" + "="*60)
    # logger.info("10-Fold Cross-Validation")
    # logger.info("="*60)
    # cv_results = train_with_cross_validation(config, dataset, n_folds=10)
    
    logger.info("\nBinary classification training complete!")


if __name__ == "__main__":
    main()
