"""
Global and Class-wise Feature Importance Aggregation.

Aggregates attribution results across multiple samples to produce:
- global_feature_importance.csv: Mean |attr| across all samples
- classwise_feature_importance.csv: Mean |attr| per target class

Based on the 23-dimensional feature pattern from Table 3.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import List, Dict, Optional, Union
from collections import defaultdict
import logging

from .attribution import SampleAttribution
from .feature_names import get_feature_names, FEATURE_GROUPS, GROUP_DESCRIPTIONS

logger = logging.getLogger(__name__)


class FeatureImportanceAggregator:
    """
    Aggregates feature attributions across samples.
    
    Produces global and class-wise feature importance statistics.
    """
    
    def __init__(self, feature_names: Optional[List[str]] = None,
                 class_names: Optional[List[str]] = None):
        """
        Initialize aggregator.
        
        Args:
            feature_names: List of 23 feature names
            class_names: List of class names (e.g., ["Chat", "Email", ...])
        """
        self.feature_names = feature_names or get_feature_names()
        self.class_names = class_names or [
            "Chat", "Email", "File", "P2P", "Stream", "VoIP"
        ]
        
        # Storage for attributions
        self.sample_attrs: List[SampleAttribution] = []
        
        # Aggregated statistics
        self.global_importance: Optional[pd.DataFrame] = None
        self.classwise_importance: Optional[pd.DataFrame] = None
        self.group_importance: Optional[pd.DataFrame] = None
    
    def add_sample(self, attr: SampleAttribution):
        """Add a sample attribution to the aggregation."""
        self.sample_attrs.append(attr)
    
    def add_samples(self, attrs: List[SampleAttribution]):
        """Add multiple sample attributions."""
        self.sample_attrs.extend(attrs)
    
    def clear(self):
        """Clear all stored attributions."""
        self.sample_attrs = []
        self.global_importance = None
        self.classwise_importance = None
        self.group_importance = None
    
    def compute_global_importance(self) -> pd.DataFrame:
        """
        Compute global feature importance across all samples.
        
        Returns:
            DataFrame with columns:
            - feature_idx: Feature index (0-22)
            - feature_name: Feature name
            - feature_group: Feature group name
            - mean_abs_attr: Mean |attribution| across all samples
            - std_abs_attr: Std of |attribution|
            - mean_signed_attr: Mean signed attribution
            - std_signed_attr: Std of signed attribution
            - rank: Importance rank (1 = most important)
        """
        if not self.sample_attrs:
            raise ValueError("No sample attributions available")
        
        n_samples = len(self.sample_attrs)
        n_features = 23
        
        # Stack all feature attributions
        abs_sums = np.array([attr.feat_attr_abs_sum for attr in self.sample_attrs])
        signed_sums = np.array([attr.feat_attr_signed_sum for attr in self.sample_attrs])
        
        # Compute statistics
        mean_abs = abs_sums.mean(axis=0)
        std_abs = abs_sums.std(axis=0)
        mean_signed = signed_sums.mean(axis=0)
        std_signed = signed_sums.std(axis=0)
        
        # Get feature groups
        feature_groups = []
        for i in range(n_features):
            group = None
            for group_name, indices in FEATURE_GROUPS.items():
                if i in indices:
                    group = group_name
                    break
            feature_groups.append(group or "unknown")
        
        # Create DataFrame
        df = pd.DataFrame({
            "feature_idx": range(n_features),
            "feature_name": self.feature_names,
            "feature_group": feature_groups,
            "mean_abs_attr": mean_abs,
            "std_abs_attr": std_abs,
            "mean_signed_attr": mean_signed,
            "std_signed_attr": std_signed,
        })
        
        # Add rank
        df["rank"] = df["mean_abs_attr"].rank(ascending=False).astype(int)
        df = df.sort_values("rank")
        
        self.global_importance = df
        
        logger.info(f"Computed global importance from {n_samples} samples")
        
        return df
    
    def compute_classwise_importance(self, 
                                      group_by: str = "target_class") -> pd.DataFrame:
        """
        Compute class-wise feature importance.
        
        Args:
            group_by: How to group samples:
                - "target_class": Group by attribution target class
                - "predicted_class": Group by model's predicted class
                - "true_label": Group by ground truth label
                
        Returns:
            DataFrame with class-wise feature importance
        """
        if not self.sample_attrs:
            raise ValueError("No sample attributions available")
        
        # Group samples by class
        class_attrs = defaultdict(list)
        
        for attr in self.sample_attrs:
            if group_by == "target_class":
                class_idx = attr.target_class
            elif group_by == "predicted_class":
                class_idx = attr.predicted_class
            elif group_by == "true_label":
                if attr.true_label is None:
                    continue
                class_idx = attr.true_label
            else:
                raise ValueError(f"Unknown group_by: {group_by}")
            
            class_attrs[class_idx].append(attr)
        
        # Compute per-class statistics
        rows = []
        for class_idx in sorted(class_attrs.keys()):
            attrs = class_attrs[class_idx]
            n_samples = len(attrs)
            
            abs_sums = np.array([a.feat_attr_abs_sum for a in attrs])
            signed_sums = np.array([a.feat_attr_signed_sum for a in attrs])
            
            mean_abs = abs_sums.mean(axis=0)
            mean_signed = signed_sums.mean(axis=0)
            
            class_name = (self.class_names[class_idx] 
                         if class_idx < len(self.class_names) else f"Class_{class_idx}")
            
            for feat_idx in range(23):
                rows.append({
                    "class_idx": class_idx,
                    "class_name": class_name,
                    "feature_idx": feat_idx,
                    "feature_name": self.feature_names[feat_idx],
                    "mean_abs_attr": mean_abs[feat_idx],
                    "mean_signed_attr": mean_signed[feat_idx],
                    "n_samples": n_samples,
                })
        
        df = pd.DataFrame(rows)
        
        # Add per-class rank
        df["class_rank"] = df.groupby("class_idx")["mean_abs_attr"].rank(
            ascending=False
        ).astype(int)
        
        self.classwise_importance = df
        
        logger.info(f"Computed class-wise importance for {len(class_attrs)} classes")
        
        return df
    
    def compute_group_importance(self) -> pd.DataFrame:
        """
        Compute feature group importance.
        
        Aggregates importance by feature groups (packet_length, iat, tls, etc.)
        
        Returns:
            DataFrame with group-level importance
        """
        if self.global_importance is None:
            self.compute_global_importance()
        
        rows = []
        for group_name, indices in FEATURE_GROUPS.items():
            group_df = self.global_importance[
                self.global_importance["feature_idx"].isin(indices)
            ]
            
            rows.append({
                "group_name": group_name,
                "group_description": GROUP_DESCRIPTIONS.get(group_name, ""),
                "mean_abs_attr": group_df["mean_abs_attr"].mean(),
                "sum_abs_attr": group_df["mean_abs_attr"].sum(),
                "max_abs_attr": group_df["mean_abs_attr"].max(),
                "n_features": len(indices),
                "top_feature": group_df.loc[
                    group_df["mean_abs_attr"].idxmax(), "feature_name"
                ]
            })
        
        df = pd.DataFrame(rows)
        df["rank"] = df["sum_abs_attr"].rank(ascending=False).astype(int)
        df = df.sort_values("rank")
        
        self.group_importance = df
        
        return df
    
    def get_top_k_global(self, k: int = 10) -> List[Dict]:
        """Get top-K globally important features."""
        if self.global_importance is None:
            self.compute_global_importance()
        
        top_df = self.global_importance.head(k)
        
        return top_df.to_dict("records")
    
    def get_top_k_for_class(self, class_idx: int, k: int = 10) -> List[Dict]:
        """Get top-K important features for a specific class."""
        if self.classwise_importance is None:
            self.compute_classwise_importance()
        
        class_df = self.classwise_importance[
            self.classwise_importance["class_idx"] == class_idx
        ].sort_values("class_rank").head(k)
        
        return class_df.to_dict("records")
    
    def save_reports(self, output_dir: Union[str, Path]):
        """
        Save all importance reports to CSV files.
        
        Args:
            output_dir: Output directory
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Compute if not already done
        if self.global_importance is None:
            self.compute_global_importance()
        if self.classwise_importance is None:
            self.compute_classwise_importance()
        if self.group_importance is None:
            self.compute_group_importance()
        
        # Save global importance
        global_path = output_dir / "global_feature_importance.csv"
        self.global_importance.to_csv(global_path, index=False)
        logger.info(f"Saved global importance to {global_path}")
        
        # Save class-wise importance
        classwise_path = output_dir / "classwise_feature_importance.csv"
        self.classwise_importance.to_csv(classwise_path, index=False)
        logger.info(f"Saved class-wise importance to {classwise_path}")
        
        # Save group importance
        group_path = output_dir / "group_feature_importance.csv"
        self.group_importance.to_csv(group_path, index=False)
        logger.info(f"Saved group importance to {group_path}")
        
        return {
            "global": str(global_path),
            "classwise": str(classwise_path),
            "group": str(group_path)
        }
    
    def save_sample_explanations(self, output_dir: Union[str, Path]) -> str:
        """
        Save individual sample explanations to CSV.
        
        Args:
            output_dir: Output directory
            
        Returns:
            Path to saved CSV file
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        rows = []
        for attr in self.sample_attrs:
            row = {
                "sample_id": attr.sample_id,
                "num_nodes": attr.num_nodes,
                "predicted_class": attr.predicted_class,
                "predicted_prob": attr.predicted_prob,
                "target_class": attr.target_class,
                "true_label": attr.true_label,
            }
            
            # Add feature attributions
            for i, feat_name in enumerate(self.feature_names):
                row[f"abs_{feat_name}"] = attr.feat_attr_abs_sum[i]
                row[f"signed_{feat_name}"] = attr.feat_attr_signed_sum[i]
            
            # Add top-5 features
            for j, feat in enumerate(attr.top_k_features[:5]):
                row[f"top{j+1}_feature"] = feat["feature_name"]
                row[f"top{j+1}_importance"] = feat["abs_sum"]
            
            rows.append(row)
        
        df = pd.DataFrame(rows)
        
        csv_path = output_dir / "sample_explanations.csv"
        df.to_csv(csv_path, index=False)
        logger.info(f"Saved {len(rows)} sample explanations to {csv_path}")
        
        return str(csv_path)
    
    def get_summary_stats(self) -> Dict:
        """Get summary statistics of the aggregation."""
        if not self.sample_attrs:
            return {"error": "No samples"}
        
        # Class distribution
        class_counts = defaultdict(int)
        for attr in self.sample_attrs:
            class_counts[attr.target_class] += 1
        
        # Top features
        if self.global_importance is not None:
            top_5 = self.global_importance.head(5)["feature_name"].tolist()
        else:
            top_5 = []
        
        return {
            "n_samples": len(self.sample_attrs),
            "class_distribution": dict(class_counts),
            "top_5_global_features": top_5,
        }


def compute_feature_importance_from_attrs(
    attrs: List[SampleAttribution],
    feature_names: Optional[List[str]] = None,
    class_names: Optional[List[str]] = None,
    output_dir: Optional[str] = None
) -> Dict[str, pd.DataFrame]:
    """
    Convenience function to compute all importance metrics.
    
    Args:
        attrs: List of sample attributions
        feature_names: Feature names
        class_names: Class names
        output_dir: Optional output directory for CSVs
        
    Returns:
        Dictionary with DataFrames: {"global", "classwise", "group"}
    """
    aggregator = FeatureImportanceAggregator(feature_names, class_names)
    aggregator.add_samples(attrs)
    
    results = {
        "global": aggregator.compute_global_importance(),
        "classwise": aggregator.compute_classwise_importance(),
        "group": aggregator.compute_group_importance(),
    }
    
    if output_dir:
        aggregator.save_reports(output_dir)
        aggregator.save_sample_explanations(output_dir)
    
    return results


if __name__ == "__main__":
    # Test with mock data
    from .attribution import SampleAttribution
    import numpy as np
    
    # Create mock attributions
    mock_attrs = []
    for i in range(50):
        attr = SampleAttribution(
            sample_id=i,
            node_attr=np.random.randn(10, 23),
            feat_attr_abs_sum=np.abs(np.random.randn(23)),
            feat_attr_signed_sum=np.random.randn(23),
            top_k_features=[],
            predicted_class=i % 6,
            predicted_prob=0.8,
            target_class=i % 6,
            true_label=i % 6,
            num_nodes=10
        )
        mock_attrs.append(attr)
    
    # Test aggregator
    aggregator = FeatureImportanceAggregator()
    aggregator.add_samples(mock_attrs)
    
    global_df = aggregator.compute_global_importance()
    print("\nGlobal Feature Importance (Top 5):")
    print(global_df.head())
    
    classwise_df = aggregator.compute_classwise_importance()
    print("\nClass-wise Importance (sample):")
    print(classwise_df[classwise_df["class_idx"] == 0].head())
    
    group_df = aggregator.compute_group_importance()
    print("\nGroup Importance:")
    print(group_df)
