"""
XAI CLI Entry Point for GCN-MHA Model Explanations.
(Paper-Compliant Version with ARFF/PCAP Support)

Usage:
    # 使用合成数据测试
    python -m xai.run_explain --use_synthetic --no_ckpt
    
    # 使用ARFF数据
    python -m xai.run_explain --ckpt <path> --arff_file <path.arff>
    python -m xai.run_explain --ckpt <path> --arff_dir <dir>
    
    # 使用PCAP数据
    python -m xai.run_explain --ckpt <path> --pcap_file <path.pcap>
    python -m xai.run_explain --ckpt <path> --pcap_dir <dir>
    
Output directory: outputs/xai/
- global_feature_importance.csv
- classwise_feature_importance.csv  
- sample_explanations.csv
- sample_explanations/sample_<id>.json
- sanity_check_report.json

适配说明：
- 支持ARFF文件输入（ISCX-VPN2016格式）
- 支持PCAP文件输入
- 兼容论文复刻版GCNMHA模型
"""

import argparse
import json
import logging
import sys
import torch
import numpy as np
from pathlib import Path
from typing import List, Optional, Tuple
from tqdm import tqdm

# Setup path for imports
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from torch_geometric.data import Data

# Import from paper-compliant modules
from models.gcn_mha import GCNMHA

from xai.attribution import FeatureAttributor, SampleAttribution
from xai.aggregation import FeatureImportanceAggregator
from xai.sanity_check import FaithfulnessChecker, run_faithfulness_checks
from xai.feature_names import get_feature_names, FeatureNameManager

logger = logging.getLogger(__name__)


def setup_logging(verbose: bool = False):
    """Configure logging."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(sys.stdout),
        ]
    )


def load_model(checkpoint_path: str, device: torch.device,
               input_dim: int = 23,
               hidden_dim_1: int = 64,
               hidden_dim_2: int = 128,
               num_heads: int = 8,
               num_classes: int = 6,
               topk_ratio: float = 0.8,
               dropout: float = 0.2) -> GCNMHA:
    """
    Load trained GCNMHA model from checkpoint.
    
    Args:
        checkpoint_path: Path to model checkpoint
        device: Computation device
        Other args: Model configuration (Table 2 and Table 8)
        
    Returns:
        Loaded model
    """
    model = GCNMHA(
        input_dim=input_dim,
        hidden_dim_1=hidden_dim_1,
        hidden_dim_2=hidden_dim_2,
        num_heads=num_heads,
        num_classes=num_classes,
        topk_ratio=topk_ratio,
        dropout=dropout
    ).to(device)
    
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    model.eval()
    logger.info(f"Loaded model from {checkpoint_path}")
    
    return model


# ============================================================================
# Data Loading Functions
# ============================================================================

def generate_synthetic_dataset(
    num_samples: int = 100,
    num_nodes_range: Tuple[int, int] = (10, 50),
    num_features: int = 23,
    num_classes: int = 6
) -> List[Data]:
    """Generate synthetic graph dataset for testing."""
    graphs = []
    
    for i in range(num_samples):
        n_nodes = np.random.randint(*num_nodes_range)
        n_edges = np.random.randint(n_nodes, n_nodes * 3)
        
        x = torch.randn(n_nodes, num_features)
        edge_index = torch.randint(0, n_nodes, (2, n_edges))
        y = torch.tensor(np.random.randint(0, num_classes))
        
        graphs.append(Data(x=x, edge_index=edge_index, y=y))
    
    return graphs


def load_arff_data(arff_path: str = None, arff_dir: str = None) -> List[Data]:
    """
    Load data from ARFF file(s).
    
    Args:
        arff_path: Single ARFF file path
        arff_dir: Directory containing ARFF files
        
    Returns:
        List of PyG Data objects
    """
    from data.arff_parser import load_arff_dataset, load_multiple_arff_files
    from data.graph_builder import GraphBuilder, FlowKey, FlowFeatures
    
    # Load features from ARFF
    if arff_path:
        features, binary_labels, multi_labels = load_arff_dataset(arff_path)
    elif arff_dir:
        features, binary_labels, multi_labels = load_multiple_arff_files(arff_dir)
    else:
        raise ValueError("Either arff_path or arff_dir must be specified")
    
    logger.info(f"Loaded {len(features)} samples from ARFF")
    
    # Convert to graph data
    # 由于ARFF数据没有流关系，我们为每个样本创建简单的图
    graphs = []
    
    for i in range(len(features)):
        # 单节点图（每个流作为一个节点）
        x = torch.tensor(features[i:i+1], dtype=torch.float)
        
        # 自环边
        edge_index = torch.tensor([[0], [0]], dtype=torch.long)
        
        # 标签
        y = torch.tensor(multi_labels[i], dtype=torch.long)
        y_binary = torch.tensor(binary_labels[i], dtype=torch.long)
        
        data = Data(x=x, edge_index=edge_index, y=y, y_binary=y_binary)
        graphs.append(data)
    
    return graphs


def load_arff_as_session_graphs(arff_path: str = None, arff_dir: str = None,
                                 session_size: int = 10) -> List[Data]:
    """
    Load ARFF data and group into session-level graphs.
    
    每session_size个流组成一个图，节点之间按顺序连接。
    
    Args:
        arff_path: Single ARFF file path
        arff_dir: Directory containing ARFF files
        session_size: Number of flows per session graph
        
    Returns:
        List of PyG Data objects (session-level graphs)
    """
    from data.arff_parser import load_arff_dataset, load_multiple_arff_files
    
    # Load features from ARFF
    if arff_path:
        features, binary_labels, multi_labels = load_arff_dataset(arff_path)
    elif arff_dir:
        features, binary_labels, multi_labels = load_multiple_arff_files(arff_dir)
    else:
        raise ValueError("Either arff_path or arff_dir must be specified")
    
    logger.info(f"Loaded {len(features)} samples from ARFF, grouping into session graphs")
    
    graphs = []
    n_samples = len(features)
    
    for start_idx in range(0, n_samples, session_size):
        end_idx = min(start_idx + session_size, n_samples)
        n_nodes = end_idx - start_idx
        
        if n_nodes < 2:
            continue
        
        # Node features
        x = torch.tensor(features[start_idx:end_idx], dtype=torch.float)
        
        # Create edges: sequential + reverse
        edges_src = []
        edges_dst = []
        for j in range(n_nodes - 1):
            # Forward edge
            edges_src.extend([j, j+1])
            edges_dst.extend([j+1, j])
        
        edge_index = torch.tensor([edges_src, edges_dst], dtype=torch.long)
        
        # Session label: majority vote
        session_labels = multi_labels[start_idx:end_idx]
        from collections import Counter
        label_counts = Counter(session_labels)
        majority_label = label_counts.most_common(1)[0][0]
        
        # Binary label: if any malicious
        session_binary = binary_labels[start_idx:end_idx]
        binary_label = 1 if sum(session_binary) > 0 else 0
        
        y = torch.tensor(majority_label, dtype=torch.long)
        y_binary = torch.tensor(binary_label, dtype=torch.long)
        
        data = Data(x=x, edge_index=edge_index, y=y, y_binary=y_binary)
        graphs.append(data)
    
    logger.info(f"Created {len(graphs)} session graphs")
    return graphs


def load_pcap_data(pcap_path: str = None, pcap_dir: str = None) -> List[Data]:
    """
    Load data from PCAP file(s).
    
    Args:
        pcap_path: Single PCAP file path
        pcap_dir: Directory containing PCAP files
        
    Returns:
        List of PyG Data objects
    """
    from data.pcap_processor import PCAPProcessor
    from data.graph_builder import GraphBuilder
    
    processor = PCAPProcessor()
    builder = GraphBuilder()
    
    if pcap_path:
        pcap_files = [pcap_path]
    elif pcap_dir:
        pcap_dir = Path(pcap_dir)
        pcap_files = list(pcap_dir.glob("*.pcap")) + list(pcap_dir.glob("*.pcapng"))
    else:
        raise ValueError("Either pcap_path or pcap_dir must be specified")
    
    logger.info(f"Processing {len(pcap_files)} PCAP files")
    
    all_flow_features = []
    
    for pcap_file in tqdm(pcap_files, desc="Processing PCAPs"):
        try:
            flow_features = processor.process_pcap(str(pcap_file))
            all_flow_features.extend(flow_features)
        except Exception as e:
            logger.warning(f"Failed to process {pcap_file}: {e}")
    
    if not all_flow_features:
        logger.warning("No flows extracted from PCAP files")
        return []
    
    # Build graph
    graph_data = builder.build_graph(all_flow_features)
    
    logger.info(f"Built graph with {graph_data.num_nodes} nodes")
    
    return [graph_data]


def load_data(
    arff_path: str = None,
    arff_dir: str = None,
    pcap_path: str = None,
    pcap_dir: str = None,
    use_synthetic: bool = False,
    n_samples: int = 100,
    session_graphs: bool = False,
    session_size: int = 10
) -> List[Data]:
    """
    Load data from various sources.
    
    Args:
        arff_path: Single ARFF file
        arff_dir: Directory of ARFF files
        pcap_path: Single PCAP file
        pcap_dir: Directory of PCAP files
        use_synthetic: Generate synthetic data
        n_samples: Number of synthetic samples
        session_graphs: Group flows into session graphs (ARFF only)
        session_size: Flows per session
        
    Returns:
        List of PyG Data objects
    """
    if use_synthetic:
        logger.info(f"Generating {n_samples} synthetic samples...")
        return generate_synthetic_dataset(num_samples=n_samples)
    
    if arff_path or arff_dir:
        if session_graphs:
            return load_arff_as_session_graphs(arff_path, arff_dir, session_size)
        else:
            return load_arff_data(arff_path, arff_dir)
    
    if pcap_path or pcap_dir:
        return load_pcap_data(pcap_path, pcap_dir)
    
    raise ValueError("Must specify data source: --use_synthetic, --arff_*, or --pcap_*")


def save_sample_json(attr: SampleAttribution, output_dir: Path):
    """Save individual sample explanation to JSON."""
    sample_dir = output_dir / "sample_explanations"
    sample_dir.mkdir(parents=True, exist_ok=True)
    
    filepath = sample_dir / f"sample_{attr.sample_id}.json"
    
    with open(filepath, 'w') as f:
        json.dump(attr.to_dict(), f, indent=2)


def run_explanation_pipeline(
    model: GCNMHA,
    device: torch.device,
    data_list: List[Data],
    output_dir: Path,
    feature_names: List[str],
    class_names: List[str],
    method: str = "auto",
    top_k: int = 10,
    n_samples_explain: int = 100,
    n_samples_sanity: int = 50,
    sanity_k: int = 5
):
    """
    Run complete XAI explanation pipeline.
    
    Args:
        model: GCNMHA model (paper-compliant version)
        device: Computation device
        data_list: List of graph data
        output_dir: Output directory
        feature_names: 23 feature names
        class_names: Class names
        method: Attribution method
        top_k: Top-K features per sample
        n_samples_explain: Number of samples to explain
        n_samples_sanity: Number of samples for sanity check
        sanity_k: K for sanity check masking
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Limit samples
    explain_data = data_list[:n_samples_explain]
    sanity_data = data_list[:n_samples_sanity]
    
    logger.info(f"Running explanation on {len(explain_data)} samples")
    
    # =========================================
    # Step 1: Feature Attribution
    # =========================================
    logger.info("\n" + "="*60)
    logger.info("Step 1: Computing Feature Attributions")
    logger.info("="*60)
    
    attributor = FeatureAttributor(model, device, method=method)
    
    attributions = []
    for i, data in enumerate(tqdm(explain_data, desc="Attributing")):
        attr = attributor.explain_sample(
            data, sample_id=i, top_k=top_k,
            baseline="zeros", feature_names=feature_names
        )
        attributions.append(attr)
        
        # Save individual JSON
        save_sample_json(attr, output_dir)
    
    logger.info(f"Computed {len(attributions)} attributions")
    
    # =========================================
    # Step 2: Global & Class-wise Aggregation
    # =========================================
    logger.info("\n" + "="*60)
    logger.info("Step 2: Aggregating Feature Importance")
    logger.info("="*60)
    
    aggregator = FeatureImportanceAggregator(feature_names, class_names)
    aggregator.add_samples(attributions)
    
    # Compute and save reports
    global_df = aggregator.compute_global_importance()
    classwise_df = aggregator.compute_classwise_importance()
    group_df = aggregator.compute_group_importance()
    
    aggregator.save_reports(output_dir)
    aggregator.save_sample_explanations(output_dir)
    
    # Print summary
    print("\n" + "="*60)
    print("Global Feature Importance (Top 10)")
    print("="*60)
    print(global_df.head(10).to_string(index=False))
    
    print("\n" + "="*60)
    print("Feature Group Importance")
    print("="*60)
    print(group_df.to_string(index=False))
    
    # =========================================
    # Step 3: Faithfulness Sanity Checks
    # =========================================
    logger.info("\n" + "="*60)
    logger.info("Step 3: Running Faithfulness Sanity Checks")
    logger.info("="*60)
    
    # Get attributions for sanity check samples
    sanity_attrs = attributions[:n_samples_sanity]
    
    sanity_report = run_faithfulness_checks(
        model, device,
        sanity_data, sanity_attrs,
        output_dir=str(output_dir),
        k=sanity_k,
        attributor=attributor
    )
    
    # Print sanity check summary
    print("\n" + "="*60)
    print("Faithfulness Sanity Check Results")
    print("="*60)
    print(f"Attribution Method: {sanity_report.attribution_method}")
    print(f"Samples Tested: {sanity_report.n_samples}")
    print(f"\nFeature Masking Deletion Test (k={sanity_k}):")
    print(f"  Top-K masking prob drop: {sanity_report.top_k_mean_prob_drop:.4f} ± {sanity_report.top_k_std_prob_drop:.4f}")
    print(f"  Random masking prob drop: {sanity_report.random_k_mean_prob_drop:.4f} ± {sanity_report.random_k_std_prob_drop:.4f}")
    print(f"  Difference: {sanity_report.top_vs_random_diff:.4f}")
    print(f"\nFaithfulness Assessment: {'✓ PASS' if sanity_report.is_faithful else '✗ FAIL'}")
    
    if sanity_report.top10_overlap_count is not None:
        print(f"\nBaseline Comparison (zeros vs mean):")
        print(f"  Top-10 Overlap: {sanity_report.top10_overlap_count}/10 ({sanity_report.top10_overlap_ratio:.1%})")
    
    # =========================================
    # Summary
    # =========================================
    print("\n" + "="*60)
    print("Output Files")
    print("="*60)
    print(f"  {output_dir}/global_feature_importance.csv")
    print(f"  {output_dir}/classwise_feature_importance.csv")
    print(f"  {output_dir}/group_feature_importance.csv")
    print(f"  {output_dir}/sample_explanations.csv")
    print(f"  {output_dir}/sample_explanations/sample_*.json")
    print(f"  {output_dir}/sanity_check_report.json")
    
    return {
        "attributions": attributions,
        "global_importance": global_df,
        "classwise_importance": classwise_df,
        "sanity_report": sanity_report
    }


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="GCN-MHA XAI Explanation Pipeline (Paper-Compliant Version)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Using synthetic data (no checkpoint needed for testing)
    python -m xai.run_explain --use_synthetic --no_ckpt
    
    # Using ARFF data
    python -m xai.run_explain --ckpt checkpoints/best.pt --arff_file data.arff
    python -m xai.run_explain --ckpt checkpoints/best.pt --arff_dir data/arff/
    
    # Using ARFF with session graphs
    python -m xai.run_explain --ckpt checkpoints/best.pt --arff_file data.arff --session_graphs
    
    # Using PCAP data
    python -m xai.run_explain --ckpt checkpoints/best.pt --pcap_file capture.pcap
    python -m xai.run_explain --ckpt checkpoints/best.pt --pcap_dir data/pcap/

Output: outputs/xai/
        """
    )
    
    # Data source - ARFF
    parser.add_argument(
        "--arff_file", type=str, default=None,
        help="Path to single ARFF file"
    )
    parser.add_argument(
        "--arff_dir", type=str, default=None,
        help="Path to directory containing ARFF files"
    )
    
    # Data source - PCAP
    parser.add_argument(
        "--pcap_file", type=str, default=None,
        help="Path to single PCAP file"
    )
    parser.add_argument(
        "--pcap_dir", type=str, default=None,
        help="Path to directory containing PCAP files"
    )
    
    # Data source - Synthetic
    parser.add_argument(
        "--use_synthetic", action="store_true",
        help="Use synthetic data for demonstration"
    )
    
    # Session graph options (for ARFF)
    parser.add_argument(
        "--session_graphs", action="store_true",
        help="Group flows into session-level graphs (ARFF only)"
    )
    parser.add_argument(
        "--session_size", type=int, default=10,
        help="Number of flows per session graph (default: 10)"
    )
    
    # Model
    parser.add_argument(
        "--ckpt", type=str, default=None,
        help="Path to model checkpoint"
    )
    parser.add_argument(
        "--no_ckpt", action="store_true",
        help="Use untrained model (for testing)"
    )
    
    # Model configuration (Table 8)
    parser.add_argument("--num_classes", type=int, default=6, help="Number of classes")
    
    # Attribution settings
    parser.add_argument(
        "--method", type=str, default="auto",
        choices=["auto", "ig", "deeplift", "grad_input"],
        help="Attribution method (default: auto)"
    )
    parser.add_argument(
        "--top_k", type=int, default=10,
        help="Number of top features per sample (default: 10)"
    )
    
    # Sample counts
    parser.add_argument(
        "--n_samples", type=int, default=100,
        help="Number of samples to explain (default: 100)"
    )
    parser.add_argument(
        "--n_sanity", type=int, default=50,
        help="Number of samples for sanity check (default: 50)"
    )
    parser.add_argument(
        "--sanity_k", type=int, default=5,
        help="K for sanity check masking (default: 5)"
    )
    
    # Feature names
    parser.add_argument(
        "--feature_json", type=str, default=None,
        help="Path to features_23.json for custom feature names"
    )
    
    # Output
    parser.add_argument(
        "--output_dir", type=str, default="outputs/xai",
        help="Output directory (default: outputs/xai)"
    )
    
    # Misc
    parser.add_argument(
        "--device", type=str, default="auto",
        help="Device (auto, cpu, cuda)"
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed"
    )
    parser.add_argument(
        "--verbose", "-v", action="store_true",
        help="Verbose output"
    )
    
    args = parser.parse_args()
    
    # Setup
    setup_logging(args.verbose)
    
    # Set seed
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    
    # Device
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    logger.info(f"Using device: {device}")
    
    # Feature names
    if args.feature_json:
        feature_manager = FeatureNameManager(args.feature_json)
    else:
        feature_manager = FeatureNameManager()
    feature_names = feature_manager.names
    
    # Class names
    class_names = ["Chat", "Email", "File", "P2P", "Stream", "VoIP"]
    
    # Load or create model
    if args.no_ckpt:
        logger.info("Using untrained model for testing")
        model = GCNMHA(
            input_dim=23,
            hidden_dim_1=64,
            hidden_dim_2=128,
            num_heads=8,
            num_classes=args.num_classes
        ).to(device)
        model.eval()
    elif args.ckpt:
        model = load_model(args.ckpt, device, num_classes=args.num_classes)
    else:
        parser.error("Either --ckpt or --no_ckpt must be specified")
    
    # Check data source
    has_arff = args.arff_file or args.arff_dir
    has_pcap = args.pcap_file or args.pcap_dir
    has_data = has_arff or has_pcap or args.use_synthetic
    
    if not has_data:
        parser.error("Must specify data source: --use_synthetic, --arff_*, or --pcap_*")
    
    # Load data
    data_list = load_data(
        arff_path=args.arff_file,
        arff_dir=args.arff_dir,
        pcap_path=args.pcap_file,
        pcap_dir=args.pcap_dir,
        use_synthetic=args.use_synthetic,
        n_samples=args.n_samples,
        session_graphs=args.session_graphs,
        session_size=args.session_size
    )
    
    if not data_list:
        logger.error("No data loaded!")
        return None
    
    # Output directory
    output_dir = Path(args.output_dir)
    
    # Run pipeline
    results = run_explanation_pipeline(
        model=model,
        device=device,
        data_list=data_list,
        output_dir=output_dir,
        feature_names=feature_names,
        class_names=class_names,
        method=args.method,
        top_k=args.top_k,
        n_samples_explain=min(args.n_samples, len(data_list)),
        n_samples_sanity=min(args.n_sanity, len(data_list)),
        sanity_k=args.sanity_k
    )
    
    logger.info("\nXAI explanation pipeline completed successfully!")
    
    return results


if __name__ == "__main__":
    main()
