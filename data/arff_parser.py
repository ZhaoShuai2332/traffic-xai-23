"""
ARFF File Parser for ISCX-VPN2016 Dataset

ARFF (Attribute-Relation File Format) 是Weka使用的数据格式。
ISCX-VPN2016数据集的ARFF文件通常包含以下结构：

@RELATION <relation_name>
@ATTRIBUTE <attr_name> <type>
...
@DATA
<data_instances>

本模块将ARFF文件解析为适合GCN-MHA项目的格式。
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any
from pathlib import Path
from dataclasses import dataclass
import logging
import re

logger = logging.getLogger(__name__)


@dataclass
class ARFFAttribute:
    """ARFF属性定义"""
    name: str
    attr_type: str  # 'NUMERIC', 'STRING', 'NOMINAL', etc.
    values: Optional[List[str]] = None  # For nominal attributes


@dataclass
class ARFFData:
    """解析后的ARFF数据"""
    relation: str
    attributes: List[ARFFAttribute]
    data: np.ndarray
    attribute_names: List[str]
    class_column: Optional[str] = None
    labels: Optional[np.ndarray] = None


class ARFFParser:
    """
    ARFF文件解析器
    
    支持ISCX-VPN2016和类似数据集的ARFF格式。
    
    常见的ISCX-VPN2016 ARFF属性包括：
    - Flow Duration, Total Fwd Packets, Total Backward Packets
    - Fwd Packet Length Mean/Std/Max/Min
    - Bwd Packet Length Mean/Std/Max/Min
    - Flow Bytes/s, Flow Packets/s
    - Flow IAT Mean/Std/Max/Min
    - Fwd IAT Mean/Std/Max/Min
    - Bwd IAT Mean/Std/Max/Min
    - Fwd PSH Flags, Bwd PSH Flags
    - Fwd URG Flags, Bwd URG Flags
    - Fwd Header Length, Bwd Header Length
    - FIN Flag Count, SYN Flag Count, RST Flag Count
    - PSH Flag Count, ACK Flag Count, URG Flag Count
    - Down/Up Ratio, Average Packet Size
    - Avg Fwd Segment Size, Avg Bwd Segment Size
    - Init_Win_bytes_forward, Init_Win_bytes_backward
    - min_seg_size_forward
    - Label (traffic class)
    """
    
    # ISCX-VPN2016 常见的类别标签
    ISCX_LABELS = {
        'BENIGN': 'Benign',
        'Chat': 'Chat',
        'Email': 'Email', 
        'File Transfer': 'File',
        'P2P': 'P2P',
        'Streaming': 'Stream',
        'VoIP': 'VoIP',
        'VPN-Chat': 'Chat',
        'VPN-Email': 'Email',
        'VPN-File Transfer': 'File',
        'VPN-P2P': 'P2P',
        'VPN-Streaming': 'Stream',
        'VPN-VoIP': 'VoIP',
        'NonVPN': 'Benign',
        'VPN': 'Benign'  # 根据具体场景调整
    }
    
    # 二分类标签映射
    BINARY_LABELS = {
        'Benign': 0,
        'Chat': 1,
        'Email': 1,
        'File': 1,
        'P2P': 1,
        'Stream': 1,
        'VoIP': 1
    }
    
    # 多分类标签映射
    MULTI_LABELS = {
        'Chat': 0,
        'Email': 1,
        'File': 2,
        'P2P': 3,
        'Stream': 4,
        'VoIP': 5,
        'Benign': 6
    }
    
    def __init__(self):
        """初始化解析器"""
        self.relation = None
        self.attributes = []
        self.data = []
        
    def parse_file(self, filepath: str) -> ARFFData:
        """
        解析ARFF文件
        
        Args:
            filepath: ARFF文件路径
            
        Returns:
            ARFFData对象
        """
        filepath = Path(filepath)
        logger.info(f"Parsing ARFF file: {filepath}")
        
        self.relation = None
        self.attributes = []
        self.data = []
        
        with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
            content = f.read()
        
        # 解析文件
        self._parse_content(content)
        
        # 转换数据为numpy数组
        attribute_names = [attr.name for attr in self.attributes]
        
        # 找到类别列
        class_column = None
        for attr in self.attributes:
            if attr.name.lower() in ['label', 'class', 'traffic_type', 'category']:
                class_column = attr.name
                break
        
        # 处理数据
        if self.data:
            df = pd.DataFrame(self.data, columns=attribute_names)
            
            # 提取标签
            labels = None
            if class_column and class_column in df.columns:
                labels = df[class_column].values
                # 移除标签列用于特征
                feature_df = df.drop(columns=[class_column])
            else:
                feature_df = df
            
            # 转换为数值型
            for col in feature_df.columns:
                feature_df[col] = pd.to_numeric(feature_df[col], errors='coerce')
            
            feature_df = feature_df.fillna(0)
            data_array = feature_df.values.astype(np.float32)
            
            # 更新属性名（移除标签列）
            feature_names = list(feature_df.columns)
        else:
            data_array = np.array([])
            labels = None
            feature_names = attribute_names
        
        logger.info(f"Parsed {len(self.data)} instances with {len(self.attributes)} attributes")
        
        return ARFFData(
            relation=self.relation or "unknown",
            attributes=self.attributes,
            data=data_array,
            attribute_names=feature_names,
            class_column=class_column,
            labels=labels
        )
    
    def _parse_content(self, content: str):
        """解析ARFF文件内容"""
        lines = content.split('\n')
        in_data_section = False
        
        for line in lines:
            line = line.strip()
            
            # 跳过空行和注释
            if not line or line.startswith('%'):
                continue
            
            # 解析关系名
            if line.upper().startswith('@RELATION'):
                self.relation = line.split(None, 1)[1].strip().strip("'\"")
                continue
            
            # 解析属性
            if line.upper().startswith('@ATTRIBUTE'):
                attr = self._parse_attribute(line)
                if attr:
                    self.attributes.append(attr)
                continue
            
            # 数据段开始
            if line.upper().startswith('@DATA'):
                in_data_section = True
                continue
            
            # 解析数据行
            if in_data_section:
                row = self._parse_data_row(line)
                if row:
                    self.data.append(row)
    
    def _parse_attribute(self, line: str) -> Optional[ARFFAttribute]:
        """解析属性定义"""
        # @ATTRIBUTE name type
        # @ATTRIBUTE name {val1, val2, ...}
        
        # 移除 @ATTRIBUTE
        line = line[10:].strip()
        
        # 处理带引号的属性名
        if line.startswith("'") or line.startswith('"'):
            quote = line[0]
            end_quote = line.find(quote, 1)
            name = line[1:end_quote]
            rest = line[end_quote+1:].strip()
        else:
            parts = line.split(None, 1)
            name = parts[0]
            rest = parts[1] if len(parts) > 1 else ""
        
        # 解析类型
        rest = rest.strip()
        if rest.startswith('{'):
            # Nominal类型
            values_str = rest[1:rest.rfind('}')]
            values = [v.strip().strip("'\"") for v in values_str.split(',')]
            return ARFFAttribute(name=name, attr_type='NOMINAL', values=values)
        else:
            attr_type = rest.upper()
            if attr_type in ['NUMERIC', 'REAL', 'INTEGER']:
                return ARFFAttribute(name=name, attr_type='NUMERIC')
            elif attr_type == 'STRING':
                return ARFFAttribute(name=name, attr_type='STRING')
            else:
                return ARFFAttribute(name=name, attr_type='NUMERIC')
        
        return None
    
    def _parse_data_row(self, line: str) -> Optional[List[Any]]:
        """解析数据行"""
        if not line or line.startswith('%'):
            return None
        
        # 处理稀疏格式 {index value, ...}
        if line.startswith('{'):
            return self._parse_sparse_row(line)
        
        # 处理标准CSV格式
        values = []
        in_quote = False
        current = ""
        quote_char = None
        
        for char in line:
            if char in '"\'':
                if not in_quote:
                    in_quote = True
                    quote_char = char
                elif char == quote_char:
                    in_quote = False
                else:
                    current += char
            elif char == ',' and not in_quote:
                values.append(current.strip())
                current = ""
            else:
                current += char
        
        if current:
            values.append(current.strip())
        
        # 处理缺失值
        values = [v if v != '?' else '0' for v in values]
        
        return values if len(values) == len(self.attributes) else None
    
    def _parse_sparse_row(self, line: str) -> Optional[List[Any]]:
        """解析稀疏格式的数据行"""
        # {0 value, 2 value, ...}
        row = ['0'] * len(self.attributes)
        
        content = line[1:line.rfind('}')]
        for part in content.split(','):
            part = part.strip()
            if part:
                idx_val = part.split(None, 1)
                if len(idx_val) == 2:
                    idx = int(idx_val[0])
                    if 0 <= idx < len(row):
                        row[idx] = idx_val[1].strip()
        
        return row


class ARFFToFeature23Converter:
    """
    将ARFF数据转换为论文要求的23维特征
    
    论文Table 3定义的23维特征：
    0-3:   包长度统计 (mean/std/min/max)
    4-7:   到达间隔统计 (mean/std/min/max)
    8-11:  TLS指纹 (version, SNI length, cipher suites, extensions)
    12-14: TCP标志比率 (FIN/SYN/RST)
    15-18: 字节分布 (4阶矩)
    19-22: Window Size & TTL (mean/std)
    
    ARFF到23维特征的映射规则。
    """
    
    # ISCX-VPN2016 ARFF属性到23维特征的映射
    FEATURE_MAPPING = {
        # 0-3: 包长度统计
        'pkt_len_mean': [
            'Fwd Packet Length Mean', 'Bwd Packet Length Mean', 
            'Average Packet Size', 'Avg Fwd Segment Size',
            'fwd_pkt_len_mean', 'bwd_pkt_len_mean'
        ],
        'pkt_len_std': [
            'Fwd Packet Length Std', 'Bwd Packet Length Std',
            'fwd_pkt_len_std', 'bwd_pkt_len_std'
        ],
        'pkt_len_min': [
            'Fwd Packet Length Min', 'Bwd Packet Length Min',
            'Min Packet Length', 'fwd_pkt_len_min', 'bwd_pkt_len_min'
        ],
        'pkt_len_max': [
            'Fwd Packet Length Max', 'Bwd Packet Length Max',
            'Max Packet Length', 'fwd_pkt_len_max', 'bwd_pkt_len_max'
        ],
        
        # 4-7: 到达间隔统计
        'iat_mean': [
            'Flow IAT Mean', 'Fwd IAT Mean', 'Bwd IAT Mean',
            'flow_iat_mean', 'fwd_iat_mean', 'bwd_iat_mean'
        ],
        'iat_std': [
            'Flow IAT Std', 'Fwd IAT Std', 'Bwd IAT Std',
            'flow_iat_std', 'fwd_iat_std', 'bwd_iat_std'
        ],
        'iat_min': [
            'Flow IAT Min', 'Fwd IAT Min', 'Bwd IAT Min',
            'flow_iat_min', 'fwd_iat_min', 'bwd_iat_min'
        ],
        'iat_max': [
            'Flow IAT Max', 'Fwd IAT Max', 'Bwd IAT Max',
            'flow_iat_max', 'fwd_iat_max', 'bwd_iat_max'
        ],
        
        # 12-14: TCP标志比率
        'fin_ratio': [
            'FIN Flag Count', 'fin_flag_cnt', 'FIN Flag Cnt'
        ],
        'syn_ratio': [
            'SYN Flag Count', 'syn_flag_cnt', 'SYN Flag Cnt'
        ],
        'rst_ratio': [
            'RST Flag Count', 'rst_flag_cnt', 'RST Flag Cnt'
        ],
        
        # 19-22: Window Size & TTL
        'window_mean': [
            'Init_Win_bytes_forward', 'Init_Win_bytes_backward',
            'init_win_bytes_fwd', 'init_win_bytes_bwd',
            'Init Win bytes forward', 'Init Win bytes backward'
        ],
        'window_std': [
            'min_seg_size_forward', 'min_seg_size_fwd'
        ]
    }
    
    def __init__(self):
        """初始化转换器"""
        pass
    
    def convert(self, arff_data: ARFFData) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        将ARFF数据转换为23维特征
        
        Args:
            arff_data: 解析后的ARFF数据
            
        Returns:
            Tuple of (features_23d, binary_labels, multi_labels)
        """
        n_samples = len(arff_data.data)
        features_23d = np.zeros((n_samples, 23), dtype=np.float32)
        
        # 创建属性名到索引的映射
        attr_to_idx = {name.lower(): idx for idx, name in enumerate(arff_data.attribute_names)}
        
        logger.info(f"Converting {n_samples} samples to 23-dimensional features")
        logger.info(f"Available attributes: {list(arff_data.attribute_names)[:10]}...")
        
        # 遍历每个样本
        for i in range(n_samples):
            row = arff_data.data[i]
            
            # 0-3: 包长度统计
            features_23d[i, 0] = self._get_feature_value(row, attr_to_idx, self.FEATURE_MAPPING['pkt_len_mean'])
            features_23d[i, 1] = self._get_feature_value(row, attr_to_idx, self.FEATURE_MAPPING['pkt_len_std'])
            features_23d[i, 2] = self._get_feature_value(row, attr_to_idx, self.FEATURE_MAPPING['pkt_len_min'])
            features_23d[i, 3] = self._get_feature_value(row, attr_to_idx, self.FEATURE_MAPPING['pkt_len_max'])
            
            # 4-7: 到达间隔统计
            features_23d[i, 4] = self._get_feature_value(row, attr_to_idx, self.FEATURE_MAPPING['iat_mean'])
            features_23d[i, 5] = self._get_feature_value(row, attr_to_idx, self.FEATURE_MAPPING['iat_std'])
            features_23d[i, 6] = self._get_feature_value(row, attr_to_idx, self.FEATURE_MAPPING['iat_min'])
            features_23d[i, 7] = self._get_feature_value(row, attr_to_idx, self.FEATURE_MAPPING['iat_max'])
            
            # 8-11: TLS指纹 (ARFF通常不包含，设为0或从其他特征推断)
            features_23d[i, 8:12] = 0
            
            # 12-14: TCP标志比率
            total_packets = self._get_feature_value(row, attr_to_idx, 
                ['Total Fwd Packets', 'Total Backward Packets', 'total_fwd_pkts', 'total_bwd_pkts'])
            total_packets = max(total_packets, 1)  # 避免除零
            
            features_23d[i, 12] = self._get_feature_value(row, attr_to_idx, self.FEATURE_MAPPING['fin_ratio']) / total_packets
            features_23d[i, 13] = self._get_feature_value(row, attr_to_idx, self.FEATURE_MAPPING['syn_ratio']) / total_packets
            features_23d[i, 14] = self._get_feature_value(row, attr_to_idx, self.FEATURE_MAPPING['rst_ratio']) / total_packets
            
            # 15-18: 字节分布 (从可用特征计算)
            features_23d[i, 15] = self._get_feature_value(row, attr_to_idx,
                ['Flow Bytes/s', 'flow_bytes_s', 'Flow Byts/s'])
            features_23d[i, 16] = self._get_feature_value(row, attr_to_idx,
                ['Flow Packets/s', 'flow_pkts_s', 'Flow Pkts/s'])
            features_23d[i, 17] = self._get_feature_value(row, attr_to_idx,
                ['Down/Up Ratio', 'down_up_ratio'])
            features_23d[i, 18] = self._get_feature_value(row, attr_to_idx,
                ['Pkt Size Avg', 'pkt_size_avg', 'Average Packet Size'])
            
            # 19-22: Window Size & TTL
            features_23d[i, 19] = self._get_feature_value(row, attr_to_idx, self.FEATURE_MAPPING['window_mean'])
            features_23d[i, 20] = self._get_feature_value(row, attr_to_idx, self.FEATURE_MAPPING['window_std'])
            # TTL通常不在ARFF中，使用其他代理特征
            features_23d[i, 21] = self._get_feature_value(row, attr_to_idx,
                ['Fwd Header Length', 'fwd_header_len', 'Fwd Header Len'])
            features_23d[i, 22] = self._get_feature_value(row, attr_to_idx,
                ['Bwd Header Length', 'bwd_header_len', 'Bwd Header Len'])
        
        # 处理标签
        if arff_data.labels is not None:
            binary_labels, multi_labels = self._convert_labels(arff_data.labels)
        else:
            binary_labels = np.zeros(n_samples, dtype=np.int64)
            multi_labels = np.zeros(n_samples, dtype=np.int64)
        
        # 标准化特征
        features_23d = self._normalize_features(features_23d)
        
        logger.info(f"Conversion complete: {features_23d.shape}")
        
        return features_23d, binary_labels, multi_labels
    
    def _get_feature_value(self, row: np.ndarray, attr_to_idx: Dict[str, int], 
                          candidate_names: List[str]) -> float:
        """从多个候选属性名中获取特征值"""
        for name in candidate_names:
            name_lower = name.lower()
            if name_lower in attr_to_idx:
                idx = attr_to_idx[name_lower]
                if idx < len(row):
                    val = row[idx]
                    try:
                        return float(val)
                    except (ValueError, TypeError):
                        continue
        return 0.0
    
    def _convert_labels(self, labels: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """转换标签为二分类和多分类格式"""
        n = len(labels)
        binary_labels = np.zeros(n, dtype=np.int64)
        multi_labels = np.zeros(n, dtype=np.int64)
        
        for i, label in enumerate(labels):
            label_str = str(label).strip()
            
            # 标准化标签
            normalized = ARFFParser.ISCX_LABELS.get(label_str, label_str)
            
            # 二分类
            binary_labels[i] = ARFFParser.BINARY_LABELS.get(normalized, 1)
            
            # 多分类
            multi_labels[i] = ARFFParser.MULTI_LABELS.get(normalized, 6)
        
        return binary_labels, multi_labels
    
    def _normalize_features(self, features: np.ndarray) -> np.ndarray:
        """标准化特征"""
        # Z-score标准化
        mean = np.mean(features, axis=0, keepdims=True)
        std = np.std(features, axis=0, keepdims=True)
        std[std == 0] = 1  # 避免除零
        
        normalized = (features - mean) / std
        
        # 处理异常值
        normalized = np.clip(normalized, -10, 10)
        normalized = np.nan_to_num(normalized, nan=0.0, posinf=0.0, neginf=0.0)
        
        return normalized.astype(np.float32)


def load_arff_dataset(arff_path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    加载ARFF文件并转换为23维特征
    
    Args:
        arff_path: ARFF文件路径
        
    Returns:
        Tuple of (features_23d, binary_labels, multi_labels)
    """
    parser = ARFFParser()
    arff_data = parser.parse_file(arff_path)
    
    converter = ARFFToFeature23Converter()
    features, binary_labels, multi_labels = converter.convert(arff_data)
    
    return features, binary_labels, multi_labels


def load_multiple_arff_files(arff_dir: str, pattern: str = "*.arff") -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    加载目录下的多个ARFF文件
    
    Args:
        arff_dir: ARFF文件目录
        pattern: 文件匹配模式
        
    Returns:
        合并后的 (features, binary_labels, multi_labels)
    """
    from glob import glob
    
    arff_files = glob(str(Path(arff_dir) / pattern))
    logger.info(f"Found {len(arff_files)} ARFF files")
    
    all_features = []
    all_binary = []
    all_multi = []
    
    for arff_file in arff_files:
        try:
            features, binary_labels, multi_labels = load_arff_dataset(arff_file)
            all_features.append(features)
            all_binary.append(binary_labels)
            all_multi.append(multi_labels)
            logger.info(f"Loaded {len(features)} samples from {Path(arff_file).name}")
        except Exception as e:
            logger.warning(f"Failed to load {arff_file}: {e}")
    
    if all_features:
        return (
            np.vstack(all_features),
            np.concatenate(all_binary),
            np.concatenate(all_multi)
        )
    else:
        return np.array([]), np.array([]), np.array([])


def batch_convert_arff_to_features(
    input_dir: str = None, 
    output_dir: str = None,
    save_format: str = 'npz'
) -> None:
    """
    批量转换ARFF文件到特征数据
    
    按照 arff_data 的目录结构，将转换后的文件保存到 feature_data 中。
    
    Args:
        input_dir: ARFF文件输入目录，默认为 data/arff_data
        output_dir: 特征数据输出目录，默认为 data/feature_data
        save_format: 保存格式，'npz' 或 'npy'
    """
    import os
    
    # 获取当前文件所在目录
    current_dir = Path(__file__).parent
    
    if input_dir is None:
        input_dir = current_dir / "arff_data"
    else:
        input_dir = Path(input_dir)
    
    if output_dir is None:
        output_dir = current_dir / "feature_data"
    else:
        output_dir = Path(output_dir)
    
    logger.info(f"Input directory: {input_dir}")
    logger.info(f"Output directory: {output_dir}")
    
    # 确保输出目录存在
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 遍历所有场景子目录
    for scenario_dir in input_dir.iterdir():
        if not scenario_dir.is_dir():
            continue
        
        scenario_name = scenario_dir.name
        # 创建对应的输出子目录 (将 -ARFF 替换为 -Features 或保持原名)
        output_scenario_name = scenario_name.replace("-ARFF", "-Features")
        output_scenario_dir = output_dir / output_scenario_name
        output_scenario_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"\nProcessing scenario: {scenario_name}")
        
        # 处理该场景下的所有ARFF文件
        arff_files = list(scenario_dir.glob("*.arff"))
        logger.info(f"Found {len(arff_files)} ARFF files")
        
        for arff_file in arff_files:
            try:
                logger.info(f"  Converting: {arff_file.name}")
                
                # 加载并转换
                features, binary_labels, multi_labels = load_arff_dataset(str(arff_file))
                
                # 生成输出文件名
                base_name = arff_file.stem  # 去掉 .arff 扩展名
                
                if save_format == 'npz':
                    # 保存为单个压缩文件
                    output_file = output_scenario_dir / f"{base_name}.npz"
                    np.savez_compressed(
                        output_file,
                        features=features,
                        binary_labels=binary_labels,
                        multi_labels=multi_labels
                    )
                    logger.info(f"    Saved: {output_file.name} "
                               f"(features: {features.shape}, samples: {len(binary_labels)})")
                else:
                    # 保存为多个npy文件
                    np.save(output_scenario_dir / f"{base_name}_features.npy", features)
                    np.save(output_scenario_dir / f"{base_name}_binary_labels.npy", binary_labels)
                    np.save(output_scenario_dir / f"{base_name}_multi_labels.npy", multi_labels)
                    logger.info(f"    Saved: {base_name}_*.npy "
                               f"(features: {features.shape}, samples: {len(binary_labels)})")
                
            except Exception as e:
                logger.error(f"  Failed to convert {arff_file.name}: {e}")
    
    logger.info("\nBatch conversion complete!")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    
    import argparse
    
    parser = argparse.ArgumentParser(description="ARFF to Feature Converter")
    parser.add_argument("--input", "-i", type=str, default=None,
                       help="Input directory containing ARFF files (default: data/arff_data)")
    parser.add_argument("--output", "-o", type=str, default=None,
                       help="Output directory for feature files (default: data/feature_data)")
    parser.add_argument("--format", "-f", type=str, choices=['npz', 'npy'], default='npz',
                       help="Output format: npz (compressed) or npy (separate files)")
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("ARFF to 23-Dimensional Feature Converter")
    print("=" * 60)
    
    batch_convert_arff_to_features(
        input_dir=args.input,
        output_dir=args.output,
        save_format=args.format
    )
    
    print("\nUsage examples:")
    print("  python arff_parser.py")
    print("  python arff_parser.py -i path/to/arff -o path/to/output")
    print("  python arff_parser.py --format npy")
