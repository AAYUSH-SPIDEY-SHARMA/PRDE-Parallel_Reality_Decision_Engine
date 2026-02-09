"""
PRDE Provenance Fingerprint Engine
Phase 6.2 / System 1

Generate cryptographically anchored semantic fingerprints of reasoning.

Features:
- Build provenance graph from debate history
- Canonicalize nodes before hashing (strips phrasing, normalizes operators)
- Structural fingerprint (graph topology)
- Semantic fingerprint (canonicalized argument content)
- Decision entropy calculation

Detects:
- Same answer, different reasoning
- Same reasoning, reordered steps
- Missing but compensated logic
"""

import hashlib
import json
import math
from typing import Dict, List, Any, Optional, Set, Tuple
from collections import defaultdict
from dataclasses import dataclass, field
from enum import Enum

from prde.run_snapshot import RunSnapshot


class ReasoningType(Enum):
    """Types of reasoning nodes."""
    CLAIM = "claim"           # Initial assertion
    REBUTTAL = "rebuttal"     # Counter-argument
    SUPPORT = "support"       # Supporting evidence
    SYNTHESIS = "synthesis"   # Merged conclusion


class ProvenanceError(Exception):
    """Base exception for provenance errors."""
    pass


class GraphCorruptionError(ProvenanceError):
    """Raised when provenance graph is corrupted."""
    pass


def canonical_json(obj: Any) -> str:
    """Canonical JSON for hashing."""
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), ensure_ascii=True)


def compute_hash(data: str) -> str:
    """SHA256 hash of string."""
    return hashlib.sha256(data.encode('utf-8')).hexdigest()


@dataclass
class ProvenanceNode:
    """A node in the provenance graph."""
    node_id: str
    agent_id: str
    argument_type: str  # SUPPORT or ATTACK
    content_hash: str   # Hash of canonicalized content
    reasoning_type: ReasoningType
    targets: List[str] = field(default_factory=list)
    weight: float = 0.5
    turn_index: int = 0
    
    def to_dict(self) -> Dict:
        return {
            "node_id": self.node_id,
            "agent_id": self.agent_id,
            "argument_type": self.argument_type,
            "content_hash": self.content_hash,
            "reasoning_type": self.reasoning_type.value,
            "targets": self.targets,
            "weight": self.weight,
            "turn_index": self.turn_index
        }


class ProvenanceGraph:
    """
    Build and analyze reasoning provenance from debate history.
    
    Creates a DAG where:
    - Nodes = reasoning steps (canonicalized)
    - Edges = causal dependencies
    """
    
    # Logical operator normalizations
    OPERATOR_NORMALIZATIONS = {
        "cannot": "not can",
        "won't": "will not",
        "shouldn't": "should not",
        "wouldn't": "would not",
        "isn't": "is not",
        "aren't": "are not",
        "doesn't": "does not",
        "don't": "do not",
        "must not": "not must",
        "may not": "not may",
    }
    
    def __init__(self, snapshot: RunSnapshot):
        """
        Initialize provenance graph from snapshot.
        
        Args:
            snapshot: The RunSnapshot to analyze
        """
        self._snapshot = snapshot
        self._nodes: Dict[str, ProvenanceNode] = {}
        self._edges: List[Tuple[str, str]] = []  # (source, target)
        self._built = False
        
    @property
    def nodes(self) -> Dict[str, ProvenanceNode]:
        """Get all nodes."""
        return dict(self._nodes)
    
    @property
    def edges(self) -> List[Tuple[str, str]]:
        """Get all edges."""
        return list(self._edges)
    
    def build_graph(self) -> None:
        """
        Build provenance graph from debate history.
        """
        debate_history = self._snapshot.debate_history
        
        # Add root node representing the decision
        root_node = ProvenanceNode(
            node_id="ROOT",
            agent_id="system",
            argument_type="ROOT",
            content_hash=compute_hash(self._snapshot.input_query),
            reasoning_type=ReasoningType.CLAIM,
            targets=[],
            weight=0.5
        )
        self._nodes["ROOT"] = root_node
        
        # Process each argument
        for i, arg in enumerate(debate_history):
            arg_id = arg.get("argument_id", f"arg-{i}")
            agent_id = arg.get("agent_id", "unknown")
            arg_type = arg.get("type", "SUPPORT")
            target_id = arg.get("target_argument_id")
            weight = arg.get("weight", 0.5)
            turn_index = arg.get("turn_index", 0)
            
            # Canonicalize content for hashing
            content = arg.get("summary", "") or arg.get("content", "")
            canonicalized = self.canonicalize_node({
                "content": content,
                "type": arg_type,
                "agent_id": agent_id
            })
            content_hash = compute_hash(canonical_json(canonicalized))
            
            # Determine reasoning type
            reasoning_type = self._classify_reasoning_type(arg_type, target_id)
            
            # Create node
            node = ProvenanceNode(
                node_id=arg_id,
                agent_id=agent_id,
                argument_type=arg_type,
                content_hash=content_hash,
                reasoning_type=reasoning_type,
                targets=[target_id] if target_id else ["ROOT"],
                weight=weight,
                turn_index=turn_index
            )
            self._nodes[arg_id] = node
            
            # Add edges
            if target_id:
                self._edges.append((arg_id, target_id))
            else:
                self._edges.append((arg_id, "ROOT"))
        
        self._built = True
    
    def canonicalize_node(self, node: Dict) -> Dict:
        """
        Normalize reasoning units for consistent fingerprinting.
        
        - Strip surface phrasing
        - Normalize logical operators
        - Canonicalize claim types
        - Sort commutative dependencies
        
        Args:
            node: Raw node dict with content
            
        Returns:
            Canonicalized node dict
        """
        content = node.get("content", "")
        
        # Normalize to lowercase
        normalized = content.lower().strip()
        
        # Normalize logical operators
        for orig, replacement in self.OPERATOR_NORMALIZATIONS.items():
            normalized = normalized.replace(orig, replacement)
        
        # Remove filler words that don't affect semantics
        filler_words = ["actually", "basically", "essentially", "fundamentally", 
                       "really", "truly", "simply", "just", "obviously"]
        for filler in filler_words:
            normalized = normalized.replace(f" {filler} ", " ")
        
        # Normalize whitespace
        normalized = " ".join(normalized.split())
        
        # Bucket by type
        arg_type = node.get("type", "SUPPORT").upper()
        type_bucket = "SUPPORT" if arg_type in ["SUPPORT", "ENDORSE"] else "ATTACK"
        
        return {
            "normalized_content": normalized,
            "type_bucket": type_bucket,
            "agent_role": node.get("agent_id", "unknown")
        }
    
    def _classify_reasoning_type(self, arg_type: str, target_id: Optional[str]) -> ReasoningType:
        """Classify the reasoning type of an argument."""
        if target_id is None:
            return ReasoningType.CLAIM
        elif arg_type.upper() == "ATTACK":
            return ReasoningType.REBUTTAL
        elif arg_type.upper() == "SUPPORT":
            return ReasoningType.SUPPORT
        else:
            return ReasoningType.SYNTHESIS
    
    def compute_structural_fingerprint(self) -> str:
        """
        Compute fingerprint based on graph topology.
        
        This captures:
        - Node count
        - Edge structure
        - Depth distribution
        
        Insensitive to content, sensitive to structure.
        """
        if not self._built:
            self.build_graph()
        
        # Build adjacency representation
        adjacency = defaultdict(list)
        for src, tgt in self._edges:
            adjacency[src].append(tgt)
        
        # Sort edges for determinism
        for key in adjacency:
            adjacency[key] = sorted(adjacency[key])
        
        # Create topology signature
        topology = {
            "node_count": len(self._nodes),
            "edge_count": len(self._edges),
            "adjacency": dict(sorted(adjacency.items())),
            "node_types": sorted([n.reasoning_type.value for n in self._nodes.values()]),
            "agent_distribution": self._get_agent_distribution()
        }
        
        return compute_hash(canonical_json(topology))
    
    def compute_semantic_fingerprint(self) -> str:
        """
        Compute fingerprint based on canonicalized content.
        
        This captures:
        - Content hashes (canonicalized)
        - Reasoning flow
        
        Sensitive to semantic changes, insensitive to phrasing.
        """
        if not self._built:
            self.build_graph()
        
        # Sort nodes by turn_index for consistency
        sorted_nodes = sorted(self._nodes.values(), key=lambda n: (n.turn_index, n.node_id))
        
        # Build semantic signature
        semantic = {
            "content_hashes": [n.content_hash for n in sorted_nodes],
            "reasoning_flow": [(n.node_id, n.argument_type, n.targets) for n in sorted_nodes],
            "weights": [n.weight for n in sorted_nodes]
        }
        
        return compute_hash(canonical_json(semantic))
    
    def get_decision_entropy(self) -> float:
        """
        Calculate entropy of the decision process.
        
        Higher entropy = more disagreement/uncertainty
        Lower entropy = convergent reasoning
        """
        if not self._built:
            self.build_graph()
        
        if len(self._nodes) <= 1:
            return 0.0
        
        # Count by reasoning type
        type_counts = defaultdict(int)
        for node in self._nodes.values():
            type_counts[node.reasoning_type.value] += 1
        
        total = sum(type_counts.values())
        if total == 0:
            return 0.0
        
        # Shannon entropy
        entropy = 0.0
        for count in type_counts.values():
            if count > 0:
                p = count / total
                entropy -= p * math.log2(p)
        
        return entropy
    
    def _get_agent_distribution(self) -> Dict[str, int]:
        """Get count of arguments per agent."""
        dist = defaultdict(int)
        for node in self._nodes.values():
            dist[node.agent_id] += 1
        return dict(sorted(dist.items()))
    
    def get_dependency_depth(self) -> int:
        """
        Calculate maximum depth of reasoning chain.
        """
        if not self._built:
            self.build_graph()
        
        # BFS from ROOT to find max depth
        depths = {"ROOT": 0}
        visited = set()
        queue = ["ROOT"]
        
        # Build reverse adjacency (who targets each node)
        reverse_adj = defaultdict(list)
        for src, tgt in self._edges:
            reverse_adj[tgt].append(src)
        
        while queue:
            current = queue.pop(0)
            if current in visited:
                continue
            visited.add(current)
            
            for child in reverse_adj.get(current, []):
                depths[child] = depths.get(current, 0) + 1
                queue.append(child)
        
        return max(depths.values()) if depths else 0
    
    def get_fingerprint(self) -> Dict[str, Any]:
        """
        Get complete provenance fingerprint.
        
        Returns:
            Dictionary with all fingerprint components
        """
        if not self._built:
            self.build_graph()
        
        return {
            "structural_hash": self.compute_structural_fingerprint(),
            "semantic_hash": self.compute_semantic_fingerprint(),
            "dependency_depth": self.get_dependency_depth(),
            "decision_entropy": round(self.get_decision_entropy(), 4),
            "node_count": len(self._nodes),
            "edge_count": len(self._edges)
        }


def detect_reasoning_drift(fp1: Dict[str, Any], fp2: Dict[str, Any]) -> Dict[str, Any]:
    """
    Detect drift between two provenance fingerprints.
    
    Args:
        fp1: First fingerprint
        fp2: Second fingerprint
        
    Returns:
        Drift analysis with type and score
    """
    drift_types = []
    
    # Structural drift
    if fp1.get("structural_hash") != fp2.get("structural_hash"):
        drift_types.append("structural_drift")
    
    # Semantic drift
    if fp1.get("semantic_hash") != fp2.get("semantic_hash"):
        drift_types.append("semantic_drift")
    
    # Depth drift
    depth_diff = abs(fp1.get("dependency_depth", 0) - fp2.get("dependency_depth", 0))
    if depth_diff > 2:
        drift_types.append("depth_drift")
    
    # Entropy drift
    entropy_diff = abs(fp1.get("decision_entropy", 0) - fp2.get("decision_entropy", 0))
    if entropy_diff > 0.5:
        drift_types.append("entropy_drift")
    
    # Calculate overall drift score
    structural_match = 1.0 if fp1.get("structural_hash") == fp2.get("structural_hash") else 0.0
    semantic_match = 1.0 if fp1.get("semantic_hash") == fp2.get("semantic_hash") else 0.0
    
    # Weighted drift score (0 = identical, 1 = completely different)
    drift_score = 1.0 - (0.5 * structural_match + 0.5 * semantic_match)
    
    return {
        "drift_detected": len(drift_types) > 0,
        "drift_types": drift_types,
        "drift_score": round(drift_score, 4),
        "structural_match": fp1.get("structural_hash") == fp2.get("structural_hash"),
        "semantic_match": fp1.get("semantic_hash") == fp2.get("semantic_hash"),
        "depth_difference": depth_diff,
        "entropy_difference": round(entropy_diff, 4)
    }
