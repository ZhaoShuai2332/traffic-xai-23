"""
Faithfulness Sanity Checks for XAI explanations.

Implements tests to verify that attributions are meaningful:
1. Feature Masking Deletion Test: Mask top-K features, measure prob drop
2. Random Baseline Comparison: Compare top-K vs random-K masking
3. Baseline Comparison: Compare zeros vs mean baseline consistency

These tests ensure the explanations are faithful to the model's behavior.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch_geometric.data import Data
from typing import List, Dict, Optional, Tuple, Union
from dataclasses import dataclass, field
from pathlib import Path
import json
import logging

from .attribution import SampleAttribution, FeatureAttributor
from .feature_names import get_feature_names

logger = logging.getLogger(__name__)


@dataclass
class MaskingTestResult:
    """Result of a single masking test."""
    sample_id: int
    original_prob: float
    masked_prob: float
    prob_drop: float
    masked_features: List[int]
    mask_type: str  # "top_k", "random", "bottom_k"
    baseline_type: str  # "zeros", "mean"
    k: int


@dataclass
class SanityCheckReport:
    """Complete sanity check report."""
    n_samples: int
    attribution_method: str
    
    # Feature masking deletion test
    top_k_mean_prob_drop: float
    top_k_std_prob_drop: float
    
    # Random baseline comparison
    random_k_mean_prob_drop: float
    random_k_std_prob_drop: float
    
    # Statistical test
    top_vs_random_diff: float
    is_faithful: bool  # top_k drop > random_k drop
    
    # Baseline comparison (optional)
    zeros_top10: Optional[List[str]] = None
    mean_top10: Optional[List[str]] = None
    top10_overlap_count: Optional[int] = None
    top10_overlap_ratio: Optional[float] = None
    
    # Detailed results
    masking_results: List[Dict] = field(default_factory=list)
    
    def to_dict(self) -> Dict:
        """Convert to dictionary for JSON serialization."""
        return {
            "n_samples": self.n_samples,
            "attribution_method": self.attribution_method,
            "feature_masking_deletion_test": {
                "top_k_mean_prob_drop": self.top_k_mean_prob_drop,
                "top_k_std_prob_drop": self.top_k_std_prob_drop,
            },
            "random_baseline_comparison": {
                "random_k_mean_prob_drop": self.random_k_mean_prob_drop,
                "random_k_std_prob_drop": self.random_k_std_prob_drop,
            },
            "faithfulness_assessment": {
                "top_vs_random_diff": self.top_vs_random_diff,
                "is_faithful": self.is_faithful,
                "interpretation": (
                    "PASS: Top-K masking causes larger probability drop than random masking"
                    if self.is_faithful else
                    "FAIL: Top-K masking does not cause larger drop than random masking"
                )
            },
            "baseline_comparison": {
                "zeros_baseline_top10": self.zeros_top10,
                "mean_baseline_top10": self.mean_top10,
                "top10_overlap_count": self.top10_overlap_count,
                "top10_overlap_ratio": self.top10_overlap_ratio,
            } if self.zeros_top10 is not None else None,
            "detailed_results_count": len(self.masking_results),
        }
    
    def save(self, path: Union[str, Path]):
        """Save report to JSON file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)
        
        logger.info(f"Saved sanity check report to {path}")


class FaithfulnessChecker:
    """
    Performs faithfulness sanity checks on XAI explanations.
    """
    
    def __init__(self, model: nn.Module, device: torch.device,
                 feature_names: Optional[List[str]] = None):
        """
        Initialize faithfulness checker.
        
        Args:
            model: GCNMHA model
            device: Computation device
            feature_names: List of 23 feature names
        """
        self.model = model
        self.device = device
        self.feature_names = feature_names or get_feature_names()
        
        self.model.eval()
    
    def _get_prediction_prob(self, data: Data, target_class: int) -> float:
        """Get model's probability for target class."""
        x = data.x.to(self.device)
        edge_index = data.edge_index.to(self.device)
        batch = getattr(data, 'batch', None)
        if batch is not None:
            batch = batch.to(self.device)
        
        with torch.no_grad():
            logits, _ = self.model(x, edge_index, batch)
            probs = F.softmax(logits, dim=-1)
            
            if probs.dim() > 1:
                return probs[0, target_class].item()
            return probs[target_class].item()
    
    def _mask_features(self, data: Data, feature_indices: List[int],
                       baseline: str = "zeros") -> Data:
        """
        Create masked copy of data with specified features set to baseline.
        
        Args:
            data: Original PyG Data
            feature_indices: Indices of features to mask (0-22)
            baseline: "zeros" or "mean"
            
        Returns:
            Masked data copy
        """
        x_masked = data.x.clone()
        
        if baseline == "zeros":
            for idx in feature_indices:
                x_masked[:, idx] = 0.0
        elif baseline == "mean":
            for idx in feature_indices:
                mean_val = data.x[:, idx].mean()
                x_masked[:, idx] = mean_val
        else:
            raise ValueError(f"Unknown baseline: {baseline}")
        
        # Create new Data object
        masked_data = Data(
            x=x_masked,
            edge_index=data.edge_index.clone(),
        )
        if hasattr(data, 'y'):
            masked_data.y = data.y
        if hasattr(data, 'batch'):
            masked_data.batch = data.batch.clone()
        
        return masked_data
    
    def feature_masking_test(self, data: Data, attribution: SampleAttribution,
                             k: int = 5, baseline: str = "zeros") -> MaskingTestResult:
        """
        Feature masking deletion test.
        
        Mask top-K important features and measure probability drop.
        
        Args:
            data: Original graph data
            attribution: Attribution result for this sample
            k: Number of features to mask
            baseline: Baseline type
            
        Returns:
            MaskingTestResult
        """
        # Get top-K feature indices
        top_k_indices = [f["feature_idx"] for f in attribution.top_k_features[:k]]
        
        target_class = attribution.target_class
        
        # Original probability
        original_prob = self._get_prediction_prob(data, target_class)
        
        # Masked probability
        masked_data = self._mask_features(data, top_k_indices, baseline)
        masked_prob = self._get_prediction_prob(masked_data, target_class)
        
        prob_drop = original_prob - masked_prob
        
        return MaskingTestResult(
            sample_id=attribution.sample_id,
            original_prob=original_prob,
            masked_prob=masked_prob,
            prob_drop=prob_drop,
            masked_features=top_k_indices,
            mask_type="top_k",
            baseline_type=baseline,
            k=k
        )
    
    def random_masking_test(self, data: Data, attribution: SampleAttribution,
                            k: int = 5, baseline: str = "zeros",
                            seed: Optional[int] = None) -> MaskingTestResult:
        """
        Random feature masking test.
        
        Mask random K features and measure probability drop.
        """
        if seed is not None:
            np.random.seed(seed)
        
        # Random K features
        random_indices = np.random.choice(23, size=k, replace=False).tolist()
        
        target_class = attribution.target_class
        
        original_prob = self._get_prediction_prob(data, target_class)
        
        masked_data = self._mask_features(data, random_indices, baseline)
        masked_prob = self._get_prediction_prob(masked_data, target_class)
        
        prob_drop = original_prob - masked_prob
        
        return MaskingTestResult(
            sample_id=attribution.sample_id,
            original_prob=original_prob,
            masked_prob=masked_prob,
            prob_drop=prob_drop,
            masked_features=random_indices,
            mask_type="random",
            baseline_type=baseline,
            k=k
        )
    
    def bottom_k_masking_test(self, data: Data, attribution: SampleAttribution,
                               k: int = 5, baseline: str = "zeros") -> MaskingTestResult:
        """
        Bottom-K feature masking test (sanity check).
        
        Mask least important K features - should cause minimal drop.
        """
        # Get bottom-K by sorting ascending
        sorted_features = sorted(
            attribution.top_k_features,
            key=lambda x: x["abs_sum"]
        )
        bottom_k_indices = [f["feature_idx"] for f in sorted_features[:k]]
        
        target_class = attribution.target_class
        
        original_prob = self._get_prediction_prob(data, target_class)
        
        masked_data = self._mask_features(data, bottom_k_indices, baseline)
        masked_prob = self._get_prediction_prob(masked_data, target_class)
        
        prob_drop = original_prob - masked_prob
        
        return MaskingTestResult(
            sample_id=attribution.sample_id,
            original_prob=original_prob,
            masked_prob=masked_prob,
            prob_drop=prob_drop,
            masked_features=bottom_k_indices,
            mask_type="bottom_k",
            baseline_type=baseline,
            k=k
        )
    
    def run_sanity_checks(self, data_list: List[Data],
                          attributions: List[SampleAttribution],
                          k: int = 5, n_random_trials: int = 5,
                          compare_baselines: bool = True,
                          attributor: Optional[FeatureAttributor] = None) -> SanityCheckReport:
        """
        Run complete sanity check suite.
        
        Args:
            data_list: List of graph data
            attributions: Corresponding attributions
            k: Number of features to mask
            n_random_trials: Number of random masking trials per sample
            compare_baselines: Whether to compare zeros vs mean baseline
            attributor: FeatureAttributor for baseline comparison
            
        Returns:
            SanityCheckReport
        """
        assert len(data_list) == len(attributions), "Data and attributions must match"
        
        top_k_drops = []
        random_drops = []
        masking_results = []
        
        logger.info(f"Running sanity checks on {len(data_list)} samples...")
        
        for data, attr in zip(data_list, attributions):
            # Top-K masking test
            top_result = self.feature_masking_test(data, attr, k=k, baseline="zeros")
            top_k_drops.append(top_result.prob_drop)
            masking_results.append({
                "sample_id": top_result.sample_id,
                "mask_type": "top_k",
                "prob_drop": top_result.prob_drop,
                "features": top_result.masked_features
            })
            
            # Random masking tests
            for trial in range(n_random_trials):
                rand_result = self.random_masking_test(
                    data, attr, k=k, baseline="zeros", seed=trial
                )
                random_drops.append(rand_result.prob_drop)
                
                if trial == 0:  # Only store first random trial
                    masking_results.append({
                        "sample_id": rand_result.sample_id,
                        "mask_type": "random",
                        "prob_drop": rand_result.prob_drop,
                        "features": rand_result.masked_features
                    })
        
        # Compute statistics
        top_k_mean = np.mean(top_k_drops)
        top_k_std = np.std(top_k_drops)
        random_mean = np.mean(random_drops)
        random_std = np.std(random_drops)
        
        top_vs_random_diff = top_k_mean - random_mean
        is_faithful = top_k_mean > random_mean
        
        logger.info(f"Top-K masking: mean drop = {top_k_mean:.4f} ± {top_k_std:.4f}")
        logger.info(f"Random masking: mean drop = {random_mean:.4f} ± {random_std:.4f}")
        logger.info(f"Faithfulness test: {'PASS' if is_faithful else 'FAIL'}")
        
        # Baseline comparison (optional)
        zeros_top10 = None
        mean_top10 = None
        overlap_count = None
        overlap_ratio = None
        
        if compare_baselines and attributor is not None:
            logger.info("Comparing zeros vs mean baseline...")
            zeros_top10, mean_top10, overlap_count, overlap_ratio = \
                self._compare_baselines(data_list[:min(10, len(data_list))], attributor)
        
        # Get attribution method name
        method_name = attributor.active_method_name if attributor else "unknown"
        
        return SanityCheckReport(
            n_samples=len(data_list),
            attribution_method=method_name,
            top_k_mean_prob_drop=float(top_k_mean),
            top_k_std_prob_drop=float(top_k_std),
            random_k_mean_prob_drop=float(random_mean),
            random_k_std_prob_drop=float(random_std),
            top_vs_random_diff=float(top_vs_random_diff),
            is_faithful=bool(is_faithful),
            zeros_top10=zeros_top10,
            mean_top10=mean_top10,
            top10_overlap_count=overlap_count,
            top10_overlap_ratio=overlap_ratio,
            masking_results=masking_results
        )
    
    def _compare_baselines(self, data_list: List[Data],
                           attributor: FeatureAttributor) -> Tuple[List[str], List[str], int, float]:
        """
        Compare Top-10 features between zeros and mean baseline.
        
        Returns:
            Tuple of (zeros_top10, mean_top10, overlap_count, overlap_ratio)
        """
        zeros_features = []
        mean_features = []
        
        for data in data_list:
            # Zeros baseline
            attr_zeros = attributor.explain_sample(
                data, baseline="zeros", top_k=10
            )
            zeros_set = {f["feature_name"] for f in attr_zeros.top_k_features[:10]}
            
            # Mean baseline
            attr_mean = attributor.explain_sample(
                data, baseline="mean", top_k=10
            )
            mean_set = {f["feature_name"] for f in attr_mean.top_k_features[:10]}
            
            zeros_features.extend(zeros_set)
            mean_features.extend(mean_set)
        
        # Count feature occurrences
        from collections import Counter
        zeros_counter = Counter(zeros_features)
        mean_counter = Counter(mean_features)
        
        # Top 10 most common features
        zeros_top10 = [f for f, _ in zeros_counter.most_common(10)]
        mean_top10 = [f for f, _ in mean_counter.most_common(10)]
        
        # Overlap
        overlap = set(zeros_top10) & set(mean_top10)
        overlap_count = len(overlap)
        overlap_ratio = overlap_count / 10.0
        
        logger.info(f"Baseline comparison: {overlap_count}/10 overlap ({overlap_ratio:.1%})")
        
        return zeros_top10, mean_top10, overlap_count, overlap_ratio


def run_faithfulness_checks(model: nn.Module, device: torch.device,
                            data_list: List[Data],
                            attributions: List[SampleAttribution],
                            output_dir: Optional[str] = None,
                            k: int = 5,
                            attributor: Optional[FeatureAttributor] = None) -> SanityCheckReport:
    """
    Convenience function to run faithfulness checks.
    
    Args:
        model: GCNMHA model
        device: Computation device
        data_list: List of graph data
        attributions: List of attributions
        output_dir: Optional output directory
        k: Number of features to mask
        attributor: Optional attributor for baseline comparison
        
    Returns:
        SanityCheckReport
    """
    checker = FaithfulnessChecker(model, device)
    
    report = checker.run_sanity_checks(
        data_list, attributions, k=k,
        compare_baselines=(attributor is not None),
        attributor=attributor
    )
    
    if output_dir:
        report.save(Path(output_dir) / "sanity_check_report.json")
    
    return report


if __name__ == "__main__":
    # Test with mock data
    print("Sanity check module loaded successfully")
    print("Run with: python -m xai.run_explain --help")
