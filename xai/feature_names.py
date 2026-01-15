"""
23-dimensional node feature names based on Table 3 of the paper.

Feature Pattern:
- 0-3:   Package length statistics (mean/std/min/max)
- 4-7:   Arrival interval statistics (mean/std/min/max)
- 8-11:  TLS fingerprint (version, SNI length, cipher suites count, extensions count)
- 12-14: TCP flag ratio (FIN/SYN/RST)
- 15-18: Byte distribution (first 4 moments)
- 19-22: Window Size & TTL (mean/std)

Allows user override via features_23.json
"""

import json
from pathlib import Path
from typing import List, Dict, Optional


# Default 23-dimensional feature names (Table 3)
DEFAULT_FEATURE_NAMES: List[str] = [
    # 0-3: Package length statistics
    "pkt_len_mean",
    "pkt_len_std", 
    "pkt_len_min",
    "pkt_len_max",
    # 4-7: Arrival interval statistics
    "iat_mean",
    "iat_std",
    "iat_min",
    "iat_max",
    # 8-11: TLS fingerprint
    "tls_version",
    "tls_sni_len",
    "tls_cipher_suites_cnt",
    "tls_extensions_cnt",
    # 12-14: TCP flag ratio
    "tcp_fin_ratio",
    "tcp_syn_ratio",
    "tcp_rst_ratio",
    # 15-18: Byte distribution (first 4 moments)
    "payload_moment1_mean",
    "payload_moment2_var",
    "payload_moment3_skew",
    "payload_moment4_kurt",
    # 19-22: Window Size & TTL
    "window_size_mean",
    "window_size_std",
    "ttl_mean",
    "ttl_std",
]

# Feature groups for semantic analysis
FEATURE_GROUPS: Dict[str, List[int]] = {
    "packet_length": [0, 1, 2, 3],
    "inter_arrival_time": [4, 5, 6, 7],
    "tls_fingerprint": [8, 9, 10, 11],
    "tcp_flags": [12, 13, 14],
    "byte_distribution": [15, 16, 17, 18],
    "window_ttl": [19, 20, 21, 22],
}

# Human-readable group names
GROUP_DESCRIPTIONS: Dict[str, str] = {
    "packet_length": "Packet Length Statistics",
    "inter_arrival_time": "Inter-Arrival Time Statistics",
    "tls_fingerprint": "TLS Fingerprint Features",
    "tcp_flags": "TCP Flag Ratios",
    "byte_distribution": "Payload Byte Distribution Moments",
    "window_ttl": "Window Size & TTL Statistics",
}


class FeatureNameManager:
    """
    Manages 23-dimensional feature names with optional JSON override.
    """
    
    def __init__(self, json_path: Optional[str] = None):
        """
        Initialize feature name manager.
        
        Args:
            json_path: Optional path to features_23.json for custom names
        """
        self._names = DEFAULT_FEATURE_NAMES.copy()
        self._groups = FEATURE_GROUPS.copy()
        
        if json_path:
            self.load_from_json(json_path)
    
    def load_from_json(self, json_path: str) -> bool:
        """
        Load feature names from JSON file.
        
        Expected JSON format:
        {
            "feature_names": ["name0", "name1", ..., "name22"],
            "feature_groups": {
                "group_name": [idx0, idx1, ...]
            }
        }
        
        Args:
            json_path: Path to JSON file
            
        Returns:
            True if loaded successfully
        """
        path = Path(json_path)
        if not path.exists():
            return False
        
        try:
            with open(path, 'r') as f:
                data = json.load(f)
            
            if "feature_names" in data:
                names = data["feature_names"]
                if len(names) == 23:
                    self._names = names
                else:
                    raise ValueError(f"Expected 23 feature names, got {len(names)}")
            
            if "feature_groups" in data:
                self._groups = data["feature_groups"]
            
            return True
            
        except Exception as e:
            print(f"Warning: Failed to load feature names from {json_path}: {e}")
            return False
    
    def save_to_json(self, json_path: str):
        """Save current feature names to JSON file."""
        path = Path(json_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(path, 'w') as f:
            json.dump({
                "feature_names": self._names,
                "feature_groups": self._groups
            }, f, indent=2)
    
    @property
    def names(self) -> List[str]:
        """Get list of 23 feature names."""
        return self._names
    
    @property
    def groups(self) -> Dict[str, List[int]]:
        """Get feature group definitions."""
        return self._groups
    
    def get_name(self, idx: int) -> str:
        """Get feature name by index."""
        if 0 <= idx < 23:
            return self._names[idx]
        raise IndexError(f"Feature index {idx} out of range [0, 22]")
    
    def get_idx(self, name: str) -> int:
        """Get feature index by name."""
        try:
            return self._names.index(name)
        except ValueError:
            raise ValueError(f"Feature name '{name}' not found")
    
    def get_group_indices(self, group_name: str) -> List[int]:
        """Get feature indices for a group."""
        if group_name in self._groups:
            return self._groups[group_name]
        raise KeyError(f"Feature group '{group_name}' not found")
    
    def get_group_names(self, group_name: str) -> List[str]:
        """Get feature names for a group."""
        indices = self.get_group_indices(group_name)
        return [self._names[i] for i in indices]
    
    def idx_to_group(self, idx: int) -> Optional[str]:
        """Get the group name containing a feature index."""
        for group_name, indices in self._groups.items():
            if idx in indices:
                return group_name
        return None


# Global singleton instance
_feature_manager: Optional[FeatureNameManager] = None


def get_feature_manager(json_path: Optional[str] = None) -> FeatureNameManager:
    """
    Get or create the global feature name manager.
    
    Args:
        json_path: Optional path to features_23.json
        
    Returns:
        FeatureNameManager instance
    """
    global _feature_manager
    
    if _feature_manager is None or json_path is not None:
        _feature_manager = FeatureNameManager(json_path)
    
    return _feature_manager


def get_feature_names(json_path: Optional[str] = None) -> List[str]:
    """Convenience function to get feature names."""
    return get_feature_manager(json_path).names


if __name__ == "__main__":
    # Test and print feature names
    manager = FeatureNameManager()
    
    print("23-Dimensional Node Features (Table 3):")
    print("=" * 60)
    
    for group_name, indices in FEATURE_GROUPS.items():
        print(f"\n{GROUP_DESCRIPTIONS[group_name]}:")
        for idx in indices:
            print(f"  [{idx:2d}] {manager.get_name(idx)}")
    
    # Save default to JSON
    manager.save_to_json("features_23.json")
    print("\nSaved to features_23.json")
