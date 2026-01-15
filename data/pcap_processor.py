"""
PCAP File Processor for GCN-MHA Project.

Extracts network flows and 23-dimensional features from PCAP files.

Based on the paper's feature pattern (Table 3):
- 0-3:   Package length statistics (mean/std/min/max)
- 4-7:   Arrival interval statistics (mean/std/min/max)
- 8-11:  TLS fingerprint (version, SNI length, cipher suites, extensions)
- 12-14: TCP flag ratio (FIN/SYN/RST)
- 15-18: Byte distribution (first 4 moments)
- 19-22: Window Size & TTL (mean/std)

Dependencies:
- scapy: PCAP parsing
- numpy: Statistical computations
"""

import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
from collections import defaultdict
import logging

logger = logging.getLogger(__name__)

# Try to import scapy
try:
    from scapy.all import rdpcap, TCP, UDP, IP, TLS
    SCAPY_AVAILABLE = True
except ImportError:
    SCAPY_AVAILABLE = False
    logger.warning("Scapy not available. PCAP processing will be limited.")


@dataclass
class FlowKey:
    """Five-tuple flow identifier (Algorithm 1)."""
    src_ip: str
    dst_ip: str
    src_port: int
    dst_port: int
    protocol: int
    
    def get_reverse(self) -> 'FlowKey':
        """Get reverse flow key."""
        return FlowKey(
            src_ip=self.dst_ip,
            dst_ip=self.src_ip,
            src_port=self.dst_port,
            dst_port=self.src_port,
            protocol=self.protocol
        )
    
    def __hash__(self):
        return hash((self.src_ip, self.dst_ip, self.src_port, self.dst_port, self.protocol))
    
    def __eq__(self, other):
        if not isinstance(other, FlowKey):
            return False
        return (self.src_ip == other.src_ip and 
                self.dst_ip == other.dst_ip and
                self.src_port == other.src_port and 
                self.dst_port == other.dst_port and
                self.protocol == other.protocol)


@dataclass
class FlowFeatures:
    """23-dimensional features for a network flow."""
    features: np.ndarray  # Shape: (23,)
    flow_key: FlowKey
    label: Optional[str] = None
    is_malicious: Optional[bool] = None
    tls_version: Optional[float] = None
    sni: Optional[str] = None
    start_time: float = 0.0
    end_time: float = 0.0


class PCAPProcessor:
    """
    Process PCAP files and extract 23-dimensional features.
    
    Implements flow aggregation based on five-tuple with timeout (Algorithm 1).
    """
    
    def __init__(self, 
                 flow_timeout: int = 30,
                 max_packets_per_flow: int = 1024):
        """
        Initialize PCAP processor.
        
        Args:
            flow_timeout: Timeout for flow aggregation (default: 30s per Algorithm 1)
            max_packets_per_flow: Maximum packets to process per flow
        """
        if not SCAPY_AVAILABLE:
            raise ImportError("Scapy is required for PCAP processing. Install with: pip install scapy")
        
        self.flow_timeout = flow_timeout
        self.max_packets_per_flow = max_packets_per_flow
        
        logger.info(f"Initialized PCAPProcessor (timeout={flow_timeout}s)")
    
    def process_pcap(self, pcap_path: str, label: Optional[str] = None,
                     is_malicious: Optional[bool] = None) -> List[FlowFeatures]:
        """
        Process a PCAP file and extract flow features.
        
        Args:
            pcap_path: Path to PCAP file
            label: Optional traffic label
            is_malicious: Optional malicious flag
            
        Returns:
            List of FlowFeatures objects
        """
        logger.info(f"Processing PCAP: {pcap_path}")
        
        try:
            packets = rdpcap(pcap_path)
        except Exception as e:
            logger.error(f"Failed to read PCAP: {e}")
            return []
        
        logger.info(f"Read {len(packets)} packets")
        
        # Aggregate packets by flow
        flows = self._aggregate_flows(packets)
        
        # Extract features for each flow
        flow_features_list = []
        for flow_key, flow_packets in flows.items():
            features = self._extract_features(flow_packets, flow_key, label, is_malicious)
            flow_features_list.append(features)
        
        logger.info(f"Extracted features for {len(flow_features_list)} flows")
        
        return flow_features_list
    
    def _aggregate_flows(self, packets) -> Dict[FlowKey, List[Any]]:
        """
        Aggregate packets into flows by five-tuple with timeout.
        
        Algorithm 1, Step 1:
        "Five-tuple flow aggregation (srcIP, dstIP, srcPort, dstPort, proto) 
         with ≤30s timeout"
        """
        flows = defaultdict(list)
        flow_last_time = {}
        
        for pkt in packets:
            if not pkt.haslayer(IP):
                continue
            
            ip = pkt[IP]
            
            # Determine transport layer
            if pkt.haslayer(TCP):
                trans = pkt[TCP]
                proto = 6  # TCP
            elif pkt.haslayer(UDP):
                trans = pkt[UDP]
                proto = 17  # UDP
            else:
                continue
            
            # Create flow key
            flow_key = FlowKey(
                src_ip=ip.src,
                dst_ip=ip.dst,
                src_port=trans.sport,
                dst_port=trans.dport,
                protocol=proto
            )
            
            # Check timeout
            pkt_time = float(pkt.time)
            
            if flow_key in flow_last_time:
                if pkt_time - flow_last_time[flow_key] > self.flow_timeout:
                    # Flow timed out, create new flow
                    # Add suffix to distinguish
                    old_key = flow_key
                    flow_key = FlowKey(
                        src_ip=f"{ip.src}_{len(flows)}",
                        dst_ip=ip.dst,
                        src_port=trans.sport,
                        dst_port=trans.dport,
                        protocol=proto
                    )
            
            # Update flow
            flow_last_time[flow_key] = pkt_time
            
            if len(flows[flow_key]) < self.max_packets_per_flow:
                flows[flow_key].append(pkt)
        
        return dict(flows)
    
    def _extract_features(self, packets: List, flow_key: FlowKey,
                         label: Optional[str], is_malicious: Optional[bool]) -> FlowFeatures:
        """
        Extract 23-dimensional features from flow packets.
        
        Based on Table 3:
        - 0-3:   Package length statistics
        - 4-7:   Arrival interval statistics
        - 8-11:  TLS fingerprint
        - 12-14: TCP flag ratio
        - 15-18: Byte distribution (first 4 moments)
        - 19-22: Window Size & TTL
        """
        features = np.zeros(23, dtype=np.float32)
        tls_version = None
        sni = None
        start_time = 0.0
        end_time = 0.0
        
        if not packets:
            return FlowFeatures(
                features=features,
                flow_key=flow_key,
                label=label,
                is_malicious=is_malicious,
                tls_version=tls_version,
                sni=sni
            )
        
        # Collect packet info
        lengths = []
        timestamps = []
        tcp_flags = {'FIN': 0, 'SYN': 0, 'RST': 0}
        window_sizes = []
        ttls = []
        payload_bytes = []
        
        for pkt in packets:
            # Packet length
            lengths.append(len(pkt))
            
            # Timestamp
            timestamps.append(float(pkt.time))
            
            # IP layer info
            if pkt.haslayer(IP):
                ttls.append(pkt[IP].ttl)
            
            # TCP layer info
            if pkt.haslayer(TCP):
                tcp = pkt[TCP]
                window_sizes.append(tcp.window)
                
                # TCP flags
                flags = tcp.flags
                if flags.F:
                    tcp_flags['FIN'] += 1
                if flags.S:
                    tcp_flags['SYN'] += 1
                if flags.R:
                    tcp_flags['RST'] += 1
                
                # Payload
                if tcp.payload:
                    payload = bytes(tcp.payload)
                    payload_bytes.extend(payload[:500])  # Limit per packet
            
            # TLS info
            try:
                if pkt.haslayer(TLS):
                    tls_layer = pkt[TLS]
                    if hasattr(tls_layer, 'version'):
                        tls_version = tls_layer.version
            except:
                pass
        
        # Calculate timestamps
        timestamps = sorted(timestamps)
        if timestamps:
            start_time = timestamps[0]
            end_time = timestamps[-1]
        
        # 0-3: Package length statistics
        if lengths:
            features[0] = np.mean(lengths)
            features[1] = np.std(lengths) if len(lengths) > 1 else 0
            features[2] = np.min(lengths)
            features[3] = np.max(lengths)
        
        # 4-7: Arrival interval statistics
        if len(timestamps) > 1:
            iats = np.diff(timestamps)
            features[4] = np.mean(iats)
            features[5] = np.std(iats) if len(iats) > 1 else 0
            features[6] = np.min(iats)
            features[7] = np.max(iats)
        
        # 8-11: TLS fingerprint
        if tls_version is not None:
            features[8] = tls_version
        features[9] = len(sni) if sni else 0
        # Cipher suites and extensions would require deeper TLS parsing
        features[10] = 0
        features[11] = 0
        
        # 12-14: TCP flag ratio
        n_packets = len(packets)
        features[12] = tcp_flags['FIN'] / n_packets
        features[13] = tcp_flags['SYN'] / n_packets
        features[14] = tcp_flags['RST'] / n_packets
        
        # 15-18: Byte distribution (first 4 moments)
        if payload_bytes:
            byte_array = np.array(payload_bytes, dtype=np.float64)
            features[15] = np.mean(byte_array)
            features[16] = np.var(byte_array) if len(byte_array) > 1 else 0
            try:
                from scipy import stats
                features[17] = stats.skew(byte_array) if len(byte_array) > 2 else 0
                features[18] = stats.kurtosis(byte_array) if len(byte_array) > 3 else 0
            except ImportError:
                features[17] = 0
                features[18] = 0
        
        # 19-22: Window Size & TTL
        if window_sizes:
            features[19] = np.mean(window_sizes)
            features[20] = np.std(window_sizes) if len(window_sizes) > 1 else 0
        if ttls:
            features[21] = np.mean(ttls)
            features[22] = np.std(ttls) if len(ttls) > 1 else 0
        
        # Handle NaN
        features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
        
        return FlowFeatures(
            features=features,
            flow_key=flow_key,
            label=label,
            is_malicious=is_malicious,
            tls_version=tls_version,
            sni=sni,
            start_time=start_time,
            end_time=end_time
        )
    
    def process_directory(self, pcap_dir: str, 
                         label_mapping: Optional[Dict[str, str]] = None) -> List[FlowFeatures]:
        """
        Process all PCAP files in a directory.
        
        Args:
            pcap_dir: Directory containing PCAP files
            label_mapping: Optional mapping from filename patterns to labels
            
        Returns:
            List of FlowFeatures from all files
        """
        pcap_dir = Path(pcap_dir)
        pcap_files = list(pcap_dir.glob("*.pcap")) + list(pcap_dir.glob("*.pcapng"))
        
        logger.info(f"Found {len(pcap_files)} PCAP files in {pcap_dir}")
        
        all_flows = []
        
        for pcap_file in pcap_files:
            # Determine label from filename
            label = None
            is_malicious = None
            
            if label_mapping:
                for pattern, lbl in label_mapping.items():
                    if pattern.lower() in pcap_file.name.lower():
                        label = lbl
                        is_malicious = lbl.lower() not in ['benign', 'normal']
                        break
            
            flows = self.process_pcap(str(pcap_file), label, is_malicious)
            all_flows.extend(flows)
        
        return all_flows


def process_pcap_to_features(pcap_path: str) -> Tuple[np.ndarray, List[FlowKey]]:
    """
    Convenience function to process PCAP and get feature matrix.
    
    Args:
        pcap_path: Path to PCAP file
        
    Returns:
        Tuple of (feature_matrix [N, 23], flow_keys)
    """
    processor = PCAPProcessor()
    flow_features = processor.process_pcap(pcap_path)
    
    if not flow_features:
        return np.array([]).reshape(0, 23), []
    
    features = np.stack([ff.features for ff in flow_features])
    flow_keys = [ff.flow_key for ff in flow_features]
    
    return features, flow_keys


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    if SCAPY_AVAILABLE:
        print("PCAP Processor ready")
        print("Usage: processor = PCAPProcessor()")
        print("       flows = processor.process_pcap('file.pcap')")
    else:
        print("Scapy not available. Install with: pip install scapy")
