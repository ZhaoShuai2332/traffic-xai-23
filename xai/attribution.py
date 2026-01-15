"""
Feature-level Attribution for GCN-MHA model (Paper-Compliant Version).

Implements attribution methods that map importance back to the 23 node features:
- Integrated Gradients (primary, via Captum)
- DeepLift (backup, via Captum)
- Gradient × Input (fallback, native PyTorch)

Based on the paper's 23-dimensional feature pattern (Table 3).

适配修改说明：
- 适配无BatchNorm、有MaxPooling、单层分类器的论文复刻模型
- 使用修改后的GCNMHA forward接口
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch_geometric.data import Data, Batch
from typing import Tuple, Optional, List, Dict, Union
from dataclasses import dataclass, field
import logging

logger = logging.getLogger(__name__)


@dataclass
class SampleAttribution:
    """
    Attribution result for a single graph sample.
    
    Attributes:
        sample_id: Sample identifier
        node_attr: Node-level attributions [N, 23]
        feat_attr_abs_sum: Sum of |node_attr| per feature [23]
        feat_attr_signed_sum: Sum of node_attr per feature [23]
        top_k_features: List of top-K important features
        predicted_class: Model's predicted class
        predicted_prob: Probability of predicted class
        target_class: Target class for attribution (same as predicted if not specified)
        true_label: Ground truth label (if available)
    """
    sample_id: int
    node_attr: np.ndarray  # [N, 23]
    feat_attr_abs_sum: np.ndarray  # [23]
    feat_attr_signed_sum: np.ndarray  # [23]
    top_k_features: List[Dict]
    predicted_class: int
    predicted_prob: float
    target_class: int
    true_label: Optional[int] = None
    num_nodes: int = 0
    
    def to_dict(self) -> Dict:
        """Convert to dictionary for JSON serialization."""
        return {
            "sample_id": self.sample_id,
            "num_nodes": self.num_nodes,
            "predicted_class": self.predicted_class,
            "predicted_prob": float(self.predicted_prob),
            "target_class": self.target_class,
            "true_label": self.true_label,
            "feat_attr_abs_sum": self.feat_attr_abs_sum.tolist(),
            "feat_attr_signed_sum": self.feat_attr_signed_sum.tolist(),
            "top_k_features": self.top_k_features,
            "node_attr_shape": list(self.node_attr.shape),
        }


class GCNMHAWrapper(nn.Module):
    """
    Wrapper to make GCNMHA compatible with Captum.
    
    Captum requires a simple forward(x) -> output interface.
    This wrapper handles the graph structure internally.
    
    适配说明：
    - 兼容论文复刻版GCNMHA模型
    - forward返回logits，忽略attention weights
    """
    
    def __init__(self, model: nn.Module, edge_index: torch.Tensor, 
                 batch: Optional[torch.Tensor] = None):
        """
        Initialize wrapper.
        
        Args:
            model: GCNMHA model (paper-compliant version)
            edge_index: Edge indices [2, E]
            batch: Batch assignment [N]
        """
        super().__init__()
        self.model = model
        self.edge_index = edge_index
        self.batch = batch
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass that only takes node features as input.
        
        Args:
            x: Node features [N, 23]
            
        Returns:
            Class logits [B, C]
        """
        # 论文复刻版GCNMHA返回 (logits, attn_weights)
        logits, _ = self.model(x, self.edge_index, self.batch)
        return logits


class AttributionMethod:
    """Base class for attribution methods."""
    
    def __init__(self, model: nn.Module, device: torch.device):
        self.model = model
        self.device = device
    
    def attribute(self, x: torch.Tensor, edge_index: torch.Tensor,
                  batch: Optional[torch.Tensor], target: int,
                  baseline: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Compute node-feature attributions.
        
        Args:
            x: Node features [N, 23]
            edge_index: Edge indices [2, E]
            batch: Batch assignment [N]
            target: Target class index
            baseline: Baseline input [N, 23] (zeros if None)
            
        Returns:
            Attributions [N, 23]
        """
        raise NotImplementedError


class IntegratedGradientsAttribution(AttributionMethod):
    """
    Integrated Gradients attribution method.
    
    Primary method using Captum library.
    """
    
    def __init__(self, model: nn.Module, device: torch.device, n_steps: int = 50):
        super().__init__(model, device)
        self.n_steps = n_steps
        self._captum_available = False
        
        try:
            from captum.attr import IntegratedGradients
            self._ig_class = IntegratedGradients
            self._captum_available = True
            logger.info("Captum IntegratedGradients available")
        except ImportError:
            logger.warning("Captum not available, will fall back to native implementation")
    
    @property
    def is_available(self) -> bool:
        return self._captum_available
    
    def attribute(self, x: torch.Tensor, edge_index: torch.Tensor,
                  batch: Optional[torch.Tensor], target: int,
                  baseline: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Compute Integrated Gradients attribution."""
        
        if baseline is None:
            baseline = torch.zeros_like(x)
        
        if self._captum_available:
            return self._captum_ig(x, edge_index, batch, target, baseline)
        else:
            return self._native_ig(x, edge_index, batch, target, baseline)
    
    def _captum_ig(self, x: torch.Tensor, edge_index: torch.Tensor,
                   batch: Optional[torch.Tensor], target: int,
                   baseline: torch.Tensor) -> torch.Tensor:
        """Use Captum's IntegratedGradients."""
        # Create wrapper model
        wrapper = GCNMHAWrapper(self.model, edge_index, batch)
        wrapper.eval()
        
        # Create IG attributor
        ig = self._ig_class(wrapper)
        
        # Compute attributions
        attr = ig.attribute(
            x.requires_grad_(True),
            baselines=baseline,
            target=target,
            n_steps=self.n_steps,
            return_convergence_delta=False
        )
        
        return attr.detach()
    
    def _native_ig(self, x: torch.Tensor, edge_index: torch.Tensor,
                   batch: Optional[torch.Tensor], target: int,
                   baseline: torch.Tensor) -> torch.Tensor:
        """Native PyTorch implementation of Integrated Gradients."""
        self.model.eval()
        
        # Generate interpolation points
        alphas = torch.linspace(0, 1, self.n_steps + 1, device=self.device)
        
        # Compute gradients at each interpolation point
        grads = []
        for alpha in alphas:
            x_interp = baseline + alpha * (x - baseline)
            x_interp = x_interp.requires_grad_(True)
            
            # 论文复刻版forward返回(logits, attn_weights)
            logits, _ = self.model(x_interp, edge_index, batch)
            
            # Get target class score
            score = logits[0, target] if logits.dim() > 1 else logits[target]
            
            # Compute gradient
            grad = torch.autograd.grad(score, x_interp, retain_graph=False)[0]
            grads.append(grad)
        
        # Riemann sum approximation
        grads = torch.stack(grads, dim=0)
        avg_grad = (grads[:-1] + grads[1:]).mean(dim=0) / 2
        
        # Attribution = (x - baseline) * avg_grad
        attr = (x - baseline) * avg_grad
        
        return attr.detach()


class DeepLiftAttribution(AttributionMethod):
    """
    DeepLift attribution method.
    
    Backup method using Captum library.
    """
    
    def __init__(self, model: nn.Module, device: torch.device):
        super().__init__(model, device)
        self._captum_available = False
        
        try:
            from captum.attr import DeepLift
            self._deeplift_class = DeepLift
            self._captum_available = True
            logger.info("Captum DeepLift available")
        except ImportError:
            logger.warning("Captum DeepLift not available")
    
    @property
    def is_available(self) -> bool:
        return self._captum_available
    
    def attribute(self, x: torch.Tensor, edge_index: torch.Tensor,
                  batch: Optional[torch.Tensor], target: int,
                  baseline: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Compute DeepLift attribution."""
        if not self._captum_available:
            raise RuntimeError("DeepLift requires Captum library")
        
        if baseline is None:
            baseline = torch.zeros_like(x)
        
        wrapper = GCNMHAWrapper(self.model, edge_index, batch)
        wrapper.eval()
        
        dl = self._deeplift_class(wrapper)
        
        attr = dl.attribute(
            x.requires_grad_(True),
            baselines=baseline,
            target=target
        )
        
        return attr.detach()


class GradientInputAttribution(AttributionMethod):
    """
    Gradient × Input attribution method.
    
    Fallback method using native PyTorch.
    """
    
    def __init__(self, model: nn.Module, device: torch.device):
        super().__init__(model, device)
    
    @property
    def is_available(self) -> bool:
        return True  # Always available
    
    def attribute(self, x: torch.Tensor, edge_index: torch.Tensor,
                  batch: Optional[torch.Tensor], target: int,
                  baseline: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Compute Gradient × Input attribution."""
        self.model.eval()
        
        x_input = x.clone().requires_grad_(True)
        
        # 论文复刻版forward返回(logits, attn_weights)
        logits, _ = self.model(x_input, edge_index, batch)
        
        # Get target class score
        score = logits[0, target] if logits.dim() > 1 else logits[target]
        
        # Compute gradient
        grad = torch.autograd.grad(score, x_input, retain_graph=False)[0]
        
        # Gradient × Input
        attr = grad * x_input
        
        return attr.detach()


class FeatureAttributor:
    """
    Main class for computing feature-level attributions.
    
    Automatically selects the best available method:
    1. Integrated Gradients (Captum) - primary
    2. DeepLift (Captum) - backup
    3. Gradient × Input - fallback
    
    适配说明：
    - 兼容论文复刻版GCNMHA模型
    """
    
    def __init__(self, model: nn.Module, device: torch.device,
                 method: str = "auto", n_steps: int = 50):
        """
        Initialize feature attributor.
        
        Args:
            model: GCNMHA model (paper-compliant version)
            device: Computation device
            method: Attribution method ("auto", "ig", "deeplift", "grad_input")
            n_steps: Number of steps for Integrated Gradients
        """
        self.model = model
        self.device = device
        self.method_name = method
        
        # Initialize attribution methods
        self.ig = IntegratedGradientsAttribution(model, device, n_steps)
        self.deeplift = DeepLiftAttribution(model, device)
        self.grad_input = GradientInputAttribution(model, device)
        
        # Select method
        self._select_method(method)
        
        logger.info(f"Using attribution method: {self.active_method_name}")
    
    def _select_method(self, method: str):
        """Select attribution method based on availability."""
        if method == "auto":
            if self.ig.is_available:
                self.active_method = self.ig
                self.active_method_name = "integrated_gradients"
            elif self.deeplift.is_available:
                self.active_method = self.deeplift
                self.active_method_name = "deeplift"
            else:
                self.active_method = self.grad_input
                self.active_method_name = "grad_input"
        elif method == "ig":
            if not self.ig.is_available:
                logger.warning("IG not available, falling back to grad_input")
                self.active_method = self.grad_input
                self.active_method_name = "grad_input"
            else:
                self.active_method = self.ig
                self.active_method_name = "integrated_gradients"
        elif method == "deeplift":
            if not self.deeplift.is_available:
                logger.warning("DeepLift not available, falling back to grad_input")
                self.active_method = self.grad_input
                self.active_method_name = "grad_input"
            else:
                self.active_method = self.deeplift
                self.active_method_name = "deeplift"
        elif method == "grad_input":
            self.active_method = self.grad_input
            self.active_method_name = "grad_input"
        else:
            raise ValueError(f"Unknown method: {method}")
    
    def explain_sample(self, data: Data, sample_id: int = 0,
                       target: Optional[int] = None, top_k: int = 10,
                       baseline: str = "zeros",
                       feature_names: Optional[List[str]] = None) -> SampleAttribution:
        """
        Explain a single graph sample.
        
        Args:
            data: PyG Data object with x, edge_index, (y optional)
            sample_id: Sample identifier
            target: Target class (None = use predicted class)
            top_k: Number of top features to return
            baseline: Baseline type ("zeros" or "mean")
            feature_names: Optional list of 23 feature names
            
        Returns:
            SampleAttribution object
        """
        self.model.eval()
        
        # Prepare inputs
        x = data.x.to(self.device)
        edge_index = data.edge_index.to(self.device)
        batch = getattr(data, 'batch', None)
        if batch is not None:
            batch = batch.to(self.device)
        
        # Get model prediction
        with torch.no_grad():
            # 论文复刻版forward返回(logits, attn_weights)
            logits, _ = self.model(x, edge_index, batch)
            probs = F.softmax(logits, dim=-1)
            pred_class = logits.argmax(dim=-1).item()
            pred_prob = probs[0, pred_class].item() if probs.dim() > 1 else probs[pred_class].item()
        
        # Set target class
        if target is None:
            target = pred_class
        
        # Create baseline
        if baseline == "zeros":
            baseline_tensor = torch.zeros_like(x)
        elif baseline == "mean":
            baseline_tensor = x.mean(dim=0, keepdim=True).expand_as(x)
        else:
            raise ValueError(f"Unknown baseline: {baseline}")
        
        # Compute attributions
        node_attr = self.active_method.attribute(
            x, edge_index, batch, target, baseline_tensor
        )
        
        # Convert to numpy
        node_attr_np = node_attr.cpu().numpy()
        
        # Compute feature-level aggregations
        feat_attr_abs_sum = np.abs(node_attr_np).sum(axis=0)  # [23]
        feat_attr_signed_sum = node_attr_np.sum(axis=0)  # [23]
        
        # Get top-K features
        top_k_features = self._get_top_k_features(
            feat_attr_abs_sum, feat_attr_signed_sum, top_k, feature_names
        )
        
        # Get true label if available
        true_label = data.y.item() if hasattr(data, 'y') and data.y is not None else None
        
        return SampleAttribution(
            sample_id=sample_id,
            node_attr=node_attr_np,
            feat_attr_abs_sum=feat_attr_abs_sum,
            feat_attr_signed_sum=feat_attr_signed_sum,
            top_k_features=top_k_features,
            predicted_class=pred_class,
            predicted_prob=pred_prob,
            target_class=target,
            true_label=true_label,
            num_nodes=x.size(0)
        )
    
    def _get_top_k_features(self, abs_sum: np.ndarray, signed_sum: np.ndarray,
                           top_k: int, feature_names: Optional[List[str]] = None) -> List[Dict]:
        """Get top-K important features."""
        if feature_names is None:
            from .feature_names import DEFAULT_FEATURE_NAMES
            feature_names = DEFAULT_FEATURE_NAMES
        
        # Sort by absolute importance
        indices = np.argsort(abs_sum)[::-1][:top_k]
        
        top_features = []
        for idx in indices:
            direction = "positive" if signed_sum[idx] >= 0 else "negative"
            top_features.append({
                "rank": len(top_features) + 1,
                "feature_idx": int(idx),
                "feature_name": feature_names[idx],
                "abs_sum": float(abs_sum[idx]),
                "signed_sum": float(signed_sum[idx]),
                "direction": direction
            })
        
        return top_features
    
    def explain_batch(self, data_list: List[Data], 
                      target: Optional[int] = None,
                      top_k: int = 10, baseline: str = "zeros",
                      feature_names: Optional[List[str]] = None) -> List[SampleAttribution]:
        """
        Explain multiple graph samples.
        
        Args:
            data_list: List of PyG Data objects
            target: Target class (None = use predicted)
            top_k: Number of top features
            baseline: Baseline type
            feature_names: Feature names
            
        Returns:
            List of SampleAttribution objects
        """
        results = []
        for i, data in enumerate(data_list):
            attr = self.explain_sample(
                data, sample_id=i, target=target,
                top_k=top_k, baseline=baseline,
                feature_names=feature_names
            )
            results.append(attr)
        return results


if __name__ == "__main__":
    # Test with synthetic data
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent.parent))
    
    from models.gcn_mha import GCNMHA
    from torch_geometric.data import Data
    
    # Create model and data
    device = torch.device('cpu')
    model = GCNMHA(input_dim=23, num_classes=6).to(device)
    model.eval()
    
    # Create synthetic graph
    num_nodes = 20
    x = torch.randn(num_nodes, 23)
    edge_index = torch.randint(0, num_nodes, (2, 50))
    data = Data(x=x, edge_index=edge_index, y=torch.tensor(0))
    
    # Create attributor
    attributor = FeatureAttributor(model, device)
    
    # Explain sample
    result = attributor.explain_sample(data, sample_id=0, top_k=5)
    
    print(f"Sample {result.sample_id}:")
    print(f"  Predicted class: {result.predicted_class} (prob: {result.predicted_prob:.3f})")
    print(f"  Node attr shape: {result.node_attr.shape}")
    print(f"  Top-5 features:")
    for f in result.top_k_features:
        print(f"    [{f['feature_idx']:2d}] {f['feature_name']}: "
              f"abs={f['abs_sum']:.4f}, signed={f['signed_sum']:.4f} ({f['direction']})")
