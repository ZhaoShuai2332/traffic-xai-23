"""
Data processing modules for GCN-MHA Project.
(Paper-Compliant Version)

Supports:
- ARFF file parsing (ISCX-VPN2016 format)
- PCAP file processing
- Graph construction (Algorithm 1)
- 23-dimensional feature extraction (Table 3)

Modules:
- arff_parser: ARFF file parsing and feature conversion
- pcap_processor: PCAP file processing
- graph_builder: Graph construction from network flows
"""

from .graph_builder import (
    GraphBuilder,
    FlowKey,
    FlowFeatures,
    FeatureExtractor,
    create_synthetic_graph
)

from .arff_parser import (
    ARFFParser,
    ARFFToFeature23Converter,
    load_arff_dataset,
    load_multiple_arff_files,
    batch_convert_arff_to_features
)

from .dataset_loader import (
    load_npz_file,
    load_all_npz_files,
    load_feature_dataset,
    create_session_graphs,
    ISCXDataset
)

# PCAP processor is optional (requires scapy)
try:
    from .pcap_processor import (
        PCAPProcessor,
        process_pcap_to_features
    )
    PCAP_AVAILABLE = True
except ImportError:
    PCAP_AVAILABLE = False

__all__ = [
    # Graph Builder
    "GraphBuilder",
    "FlowKey", 
    "FlowFeatures",
    "FeatureExtractor",
    "create_synthetic_graph",
    
    # ARFF Parser
    "ARFFParser",
    "ARFFToFeature23Converter",
    "load_arff_dataset",
    "load_multiple_arff_files",
    "batch_convert_arff_to_features",
    
    # Dataset Loader
    "load_npz_file",
    "load_all_npz_files",
    "load_feature_dataset",
    "create_session_graphs",
    "ISCXDataset",
    
    # PCAP Processor (conditional)
    "PCAP_AVAILABLE",
]

if PCAP_AVAILABLE:
    __all__.extend([
        "PCAPProcessor",
        "process_pcap_to_features"
    ])
