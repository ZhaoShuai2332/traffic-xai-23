# GCN-MHA 论文复刻版本

## 概述

本项目严格按照论文《GCN-MHA Method for Encrypted Malicious Traffic Detection and Classification》(Liu et al., Electronics 2025) 实现。

相比原始代码，本版本修复了以下差异以确保与论文描述一致。

---

## 项目结构

```
gcn_mha_paper/
├── models/
│   ├── __init__.py
│   └── gcn_mha.py          # GCN-MHA模型（论文复刻版）
├── data/
│   ├── __init__.py
│   ├── graph_builder.py    # 图构建（Algorithm 1）
│   ├── arff_parser.py      # ARFF文件解析器
│   └── pcap_processor.py   # PCAP文件处理器
├── xai/
│   ├── __init__.py
│   ├── feature_names.py    # 23维特征名称（Table 3）
│   ├── attribution.py      # 归因分析（IG, DeepLift, Grad×Input）
│   ├── aggregation.py      # 特征重要性聚合
│   ├── sanity_check.py     # 忠实性验证
│   ├── run_explain.py      # XAI命令行工具
│   └── features_23.json    # 特征配置文件
├── train.py                # 多分类训练脚本
├── train_binary.py         # 二分类训练脚本
├── requirements.txt
└── README.md
```

---

## 数据支持

### ARFF文件（ISCX-VPN2016格式）

```python
from data import load_arff_dataset

# 加载单个ARFF文件
features, binary_labels, multi_labels = load_arff_dataset('data.arff')

# 加载目录下所有ARFF文件
from data import load_multiple_arff_files
features, binary_labels, multi_labels = load_multiple_arff_files('data/arff/')
```

### PCAP文件

```python
from data import PCAPProcessor

processor = PCAPProcessor(flow_timeout=30)  # Algorithm 1
flows = processor.process_pcap('capture.pcap')
```

---

## XAI可解释性分析

### 命令行使用

```bash
# 使用合成数据测试
python -m xai.run_explain --use_synthetic --no_ckpt

# 使用ARFF数据
python -m xai.run_explain --ckpt checkpoints/best.pt --arff_file data.arff

# 使用PCAP数据
python -m xai.run_explain --ckpt checkpoints/best.pt --pcap_file capture.pcap

# 使用会话级图（ARFF）
python -m xai.run_explain --ckpt checkpoints/best.pt --arff_file data.arff --session_graphs
```

### 编程接口

```python
from xai import FeatureAttributor, FeatureImportanceAggregator

# 创建归因器
attributor = FeatureAttributor(model, device, method='auto')

# 解释单个样本
result = attributor.explain_sample(graph_data, top_k=10)
print(f"Top features: {result.top_k_features}")

# 聚合多个样本
aggregator = FeatureImportanceAggregator()
aggregator.add_samples(attributions)
global_df = aggregator.compute_global_importance()
```

### 输出文件

- `global_feature_importance.csv`: 全局特征重要性
- `classwise_feature_importance.csv`: 类别级特征重要性
- `group_feature_importance.csv`: 特征组重要性
- `sample_explanations.csv`: 样本级解释
- `sanity_check_report.json`: 忠实性检查报告

---

## 修改内容汇总

### 1. 模型架构修改 (`gcn_mha_paper.py`)

| 修改项 | 原代码 | 修改后（符合论文） | 论文依据 |
|--------|--------|-------------------|----------|
| **BatchNorm** | GCN层后有BatchNorm | ❌ 移除 | 论文未提及 |
| **MaxPooling** | 无 | ✅ 添加 | 公式(3): \(H^{(1)}_{pooled} = MaxPool(H^{(1)}_{pooled})\) |
| **分类器结构** | 两层MLP (128→64→C) | 单层线性 (128→C) | Table 2: (1,128)→(1,C) |
| **残差连接** | 注意力模块有残差 | ❌ 默认关闭 | 论文未明确提及 |

#### 代码对比

**原代码（错误）：**
```python
# 有BatchNorm
self.gcn1 = GCNConv(input_dim, hidden_dim_1)
self.bn1 = nn.BatchNorm1d(hidden_dim_1)  # 论文未提及

# 分类器为两层MLP
self.classifier = nn.Sequential(
    nn.Linear(hidden_dim_2, hidden_dim_2 // 2),
    nn.ReLU(),
    nn.Dropout(dropout),
    nn.Linear(hidden_dim_2 // 2, num_classes)
)
```

**修改后（正确）：**
```python
# 无BatchNorm
self.gcn1 = GCNConv(input_dim, hidden_dim_1, add_self_loops=True, normalize=True)
# 无bn1

# 分类器为单层线性
self.classifier = nn.Linear(hidden_dim_2, num_classes)
```

### 2. 池化层修改

**论文要求（公式2,3）：**
\[
H^{(1)}_{pooled} = TopKPooling(H^{(1)}, k=0.8N)
\]
\[
H^{(1)}_{pooled} = MaxPool(H^{(1)}_{pooled})
\]

**修改后的实现：**
```python
# TopKPooling (公式2)
x, edge_index, _, batch, perm, score = self.pool1(x, edge_index, batch=batch)

# MaxPooling (公式3) - 原代码缺失，现已添加
num_graphs = batch.max().item() + 1
max_features = torch.zeros(num_graphs, x.size(1), device=x.device)
for i in range(num_graphs):
    mask = batch == i
    if mask.sum() > 0:
        max_features[i] = x[mask].max(dim=0)[0]
x = x * torch.sigmoid(max_features[batch])
```

### 3. 图构建修改 (`graph_builder_paper.py`)

| 修改项 | 原代码 | 修改后（符合论文） | 论文依据 |
|--------|--------|-------------------|----------|
| **边创建规则** | 双向流边 + 同IP对边 | 仅双向流边 | Algorithm 1, Step 3 |
| **SNI黑名单** | 占位符 | ✅ 完整实现 | Algorithm 1, Step 5 |

#### Algorithm 1 边创建规则

**论文原文：**
> "Edge creation rule: if flow A→B AND reverse flow B→A exists within 30s, then add undirected edge (A, B)"

**原代码（错误）：**
```python
# 额外添加了同IP对边 - 论文未提及
ip_pairs = defaultdict(list)
for flow_key, node_id in node_mapping.items():
    ip_pair = (flow_key.src_ip, flow_key.dst_ip)
    ip_pairs[ip_pair].append(node_id)

for ip_pair, node_ids in ip_pairs.items():
    for i in range(len(node_ids)):
        for j in range(i + 1, len(node_ids)):
            edges.append((node_ids[i], node_ids[j]))  # 错误：论文未提及
```

**修改后（正确）：**
```python
# 仅基于双向流创建边
if reverse_key in node_mapping:
    if time_diff <= self.flow_timeout or flows_overlap:
        edges.append([node_i, node_j])
        edges.append([node_j, node_i])
# 移除了同IP对边规则
```

### 4. 训练配置确认 (Table 8)

| 参数 | 值 | 状态 |
|------|-----|------|
| Optimizer | Adam | ✅ |
| Learning Rate | 0.01 | ✅ |
| Min LR (Cosine) | 1e-4 | ✅ |
| Weight Decay | 1e-5 | ✅ |
| Batch Size | 4096 | ✅ |
| Epochs | 50 | ✅ |
| Dropout | 0.2 | ✅ |
| TopK Ratio | 0.8 | ✅ |
| Attention Heads | 8 | ✅ |

---

## 文件结构

```
gcn_mha_paper/
├── models/
│   └── gcn_mha_paper.py      # 修改后的GCN-MHA模型
├── data/
│   └── graph_builder_paper.py # 修改后的图构建模块
├── train_paper.py             # 完整训练脚本
└── README.md                  # 本文档
```

---

## 使用方法

### 安装依赖

```bash
pip install torch torch-geometric numpy scikit-learn tqdm scipy
```

### 运行训练

```bash
python train_paper.py
```

### 使用10折交叉验证

在 `train_paper.py` 中取消注释以下代码：

```python
cv_results = train_with_cv(config, graphs, labels, binary_labels, n_folds=10)
```

---

## 模型架构图 (对应论文Figure 1)

```
Input (N nodes, 23 features)
         │
         ▼
┌─────────────────┐
│   GCN Layer 1   │  23 → 64, ReLU, Dropout(0.2)
└────────┬────────┘  公式(1): H^(1) = σ(D̃^(-1/2) Ã D̃^(-1/2) X W)
         │
         ▼
┌─────────────────┐
│  TopKPooling    │  k = 0.8N, 公式(2)
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│   MaxPooling    │  公式(3) - 原代码缺失
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│   GCN Layer 2   │  64 → 128, ReLU, Dropout(0.2)
└────────┬────────┘  公式(4)
         │
         ▼
┌─────────────────┐
│ Global MeanPool │  公式(5): Z = GlobalMeanPool(H^(2))
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Multi-Head Attn │  8 heads, Q/K/V dim=16
└────────┬────────┘  公式(8-12)
         │
         ▼
┌─────────────────┐
│   Classifier    │  Linear(128 → C) - 单层
└────────┬────────┘  Table 2
         │
         ▼
    Output (C classes)
```

---

## 预期性能 (论文Table 6, 7)

### 二分类任务
| 指标 | 论文值 |
|------|--------|
| Accuracy | 98.79% |
| Recall | 99.24% |

### 六分类任务
| 类别 | Accuracy | Precision | Recall | F1 |
|------|----------|-----------|--------|-----|
| Chat | 98.4% | 95.0% | 99.7% | 97.3% |
| Email | 98.0% | 95.0% | 99.6% | 97.2% |
| File | 99.6% | 91.5% | 93.1% | 92.3% |
| P2P | 100% | 100% | 100% | 100% |
| Stream | 98.6% | 92.1% | 94.8% | 93.5% |
| VoIP | 99.2% | 93.8% | 97.9% | 95.8% |

---

## 修改验证清单

- [x] 移除GCN层的BatchNorm
- [x] 添加MaxPooling步骤（公式3）
- [x] 分类器改为单层线性（Table 2）
- [x] 移除同IP对边规则（Algorithm 1）
- [x] 完善SNI黑名单检测（Algorithm 1, Step 5）
- [x] 注意力模块默认不使用残差连接
- [x] 训练配置与Table 8一致

---

## 引用

```bibtex
@article{liu2025gcnmha,
  title={GCN-MHA Method for Encrypted Malicious Traffic Detection and Classification},
  author={Liu, Yanan and Wang, Suhao and Zhang, Zheng and Hou, Tianhao and 
          Shen, Jipeng and Wang, Pengfei and Qiu, Shuo and Ma, Lejun},
  journal={Electronics},
  volume={14},
  number={23},
  pages={4627},
  year={2025},
  doi={10.3390/electronics14234627}
}
```

---

*复刻完成于 2026年1月15日*
