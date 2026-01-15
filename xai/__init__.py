"""
XAI (eXplainable AI) Module for GCN-MHA Model.
(Paper-Compliant Version)

Provides feature-level explanations for encrypted malicious traffic detection,
mapping attributions back to the 23-dimensional node features from Table 3.

Components:
- feature_names: 23-dimensional feature name management
- attribution: Feature-level attribution (IG, DeepLift, Grad×Input)
- aggregation: Global and class-wise importance aggregation
- sanity_check: Faithfulness verification tests
- run_explain: CLI entry point

Usage:
    # CLI with synthetic data
    python -m xai.run_explain --use_synthetic --no_ckpt
    
    # CLI with ARFF data
    python -m xai.run_explain --ckpt model.pt --arff_file data.arff
    
    # CLI with PCAP data
    python -m xai.run_explain --ckpt model.pt --pcap_file capture.pcap
    
    # Programmatic
    from xai import FeatureAttributor, FeatureImportanceAggregator
    
    attributor = FeatureAttributor(model, device)
    attr = attributor.explain_sample(data)
    
    aggregator = FeatureImportanceAggregator()
    aggregator.add_samples(attributions)
    global_df = aggregator.compute_global_importance()
"""

from .feature_names import (
    DEFAULT_FEATURE_NAMES,
    FEATURE_GROUPS,
    GROUP_DESCRIPTIONS,
    FeatureNameManager,
    get_feature_names,
    get_feature_manager
)

from .attribution import (
    SampleAttribution,
    FeatureAttributor,
    IntegratedGradientsAttribution,
    DeepLiftAttribution,
    GradientInputAttribution,
    GCNMHAWrapper
)

from .aggregation import (
    FeatureImportanceAggregator,
    compute_feature_importance_from_attrs
)

from .sanity_check import (
    MaskingTestResult,
    SanityCheckReport,
    FaithfulnessChecker,
    run_faithfulness_checks
)

__all__ = [
    # Feature names
    "DEFAULT_FEATURE_NAMES",
    "FEATURE_GROUPS", 
    "GROUP_DESCRIPTIONS",
    "FeatureNameManager",
    "get_feature_names",
    "get_feature_manager",
    
    # Attribution
    "SampleAttribution",
    "FeatureAttributor",
    "IntegratedGradientsAttribution",
    "DeepLiftAttribution",
    "GradientInputAttribution",
    "GCNMHAWrapper",
    
    # Aggregation
    "FeatureImportanceAggregator",
    "compute_feature_importance_from_attrs",
    
    # Sanity check
    "MaskingTestResult",
    "SanityCheckReport",
    "FaithfulnessChecker",
    "run_faithfulness_checks",
]

__version__ = "1.0.0"
