"""
PRDE QBAF Graph Engine
Quantitative Bipolar Argumentation Framework

Mathematical Model:
- Nodes = Arguments with base confidence
- Edges = SUPPORT (+1) or ATTACK (-1) relations
- Strength propagation via damped iteration + sigmoid squashing

This implements Minimax Regret: if any world collapses, the decision collapses.

CRITICAL CONSTANTS (DO NOT MODIFY):
- DAMPING_FACTOR = 2.5
- ITERATIONS = 20
- These ensure numerical stability in cyclic attack graphs
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from enum import Enum


class EdgeType(Enum):
    """Edge types in the argumentation graph."""
    SUPPORT = 1
    ATTACK = -1


def sigmoid(x: np.ndarray) -> np.ndarray:
    """
    Numerically stable sigmoid function.
    
    Maps logit-space values to [0, 1] probability space.
    Uses clipping to prevent overflow in exp().
    
    Args:
        x: Input array in logit space
        
    Returns:
        Output array in [0, 1] range
    """
    # Clip to prevent overflow: exp(-x) for x > 709 causes inf
    x_clipped = np.clip(x, -500, 500)
    return 1.0 / (1.0 + np.exp(-x_clipped))


def inverse_sigmoid(p: float) -> float:
    """
    Inverse sigmoid (logit function).
    
    Maps [0, 1] probability to logit space [-inf, +inf].
    Used to convert agent confidence weights to base scores.
    
    Args:
        p: Probability in (0, 1) - will be clamped to avoid infinities
        
    Returns:
        Logit value
    """
    # Clamp to avoid log(0) or log(inf)
    p_clamped = np.clip(p, 0.01, 0.99)
    return np.log(p_clamped / (1.0 - p_clamped))


class QBAFGraph:
    """
    Quantitative Bipolar Argumentation Framework Graph.
    
    Implements adversarial argument strength propagation where:
    - Each argument has a base confidence (agent belief)
    - SUPPORT edges reinforce target arguments
    - ATTACK edges weaken target arguments
    - Final strengths emerge from iterative conflict resolution
    
    The system uses damped iteration to ensure convergence even
    in cyclic attack graphs (mutual attacks between agents).
    """
    
    def __init__(self):
        """Initialize empty QBAF graph."""
        self.nodes: Dict[str, Dict] = {}
        self.edges: List[Tuple[str, str, int]] = []
        self._strengths_computed = False
    
    def add_node(
        self, 
        argument_id: str, 
        agent_id: str, 
        weight: float
    ) -> None:
        """
        Add an argument node to the graph.
        
        Args:
            argument_id: Unique identifier for the argument
            agent_id: ID of the agent making this argument
            weight: Agent's confidence in [0.0, 1.0]
                    0.0 = complete disbelief
                    0.5 = neutral
                    1.0 = complete confidence
        
        The weight is internally mapped to base score in [-1, +1] logit-scaled space
        to enable proper influence propagation.
        """
        # Validate weight bounds
        weight = np.clip(weight, 0.0, 1.0)
        
        # Map [0, 1] weight to [-1, +1] base score
        # This centers neutral (0.5) at base=0
        base = 2.0 * weight - 1.0
        
        self.nodes[argument_id] = {
            "agent_id": agent_id,
            "weight": weight,
            "base": base,
            "current": 0.0,  # Initial state in logit space (neutral)
            "final_strength": 0.5  # Will be computed after propagation
        }
        
        self._strengths_computed = False
    
    def add_edge(
        self, 
        source_id: str, 
        target_id: str, 
        type_: str
    ) -> None:
        """
        Add a directional edge (SUPPORT or ATTACK) between arguments.
        
        Args:
            source_id: ID of the source argument
            target_id: ID of the target argument (null for opening statements)
            type_: Either "SUPPORT" or "ATTACK"
        
        Invalid targets (None, empty, or non-existent) are silently ignored.
        This handles opening arguments that don't target anything.
        """
        # Gracefully ignore invalid targets (opening arguments)
        if target_id is None or target_id == "" or target_id == "null":
            return
        
        # Ignore if source doesn't exist
        if source_id not in self.nodes:
            return
            
        # Ignore if target doesn't exist (graceful handling)
        if target_id not in self.nodes:
            return
        
        # Map type string to numeric value
        if type_.upper() == "SUPPORT":
            edge_value = EdgeType.SUPPORT.value  # +1
        elif type_.upper() == "ATTACK":
            edge_value = EdgeType.ATTACK.value   # -1
        else:
            raise ValueError(f"Invalid edge type: {type_}. Must be SUPPORT or ATTACK.")
        
        self.edges.append((source_id, target_id, edge_value))
        self._strengths_computed = False
    
    def update_strengths(
        self, 
        iterations: int = 20, 
        d: float = 2.5
    ) -> None:
        """
        Compute final argument strengths via damped iterative propagation.
        
        Algorithm:
        1. Build adjacency matrix from edges
        2. Iterate: current = base + (1/d) * sum(incoming influences)
        3. Apply sigmoid to get final strengths in [0, 1]
        
        Args:
            iterations: Number of propagation iterations (default: 20)
            d: Damping factor to ensure convergence (default: 2.5)
        
        CRITICAL: Do not modify defaults. They ensure numerical stability
        in cyclic graphs (e.g., mutual attacks between agents).
        """
        if len(self.nodes) == 0:
            self._strengths_computed = True
            return
        
        # Create ordered list of node IDs for matrix indexing
        node_ids = list(self.nodes.keys())
        n = len(node_ids)
        id_to_idx = {nid: i for i, nid in enumerate(node_ids)}
        
        # Initialize base scores vector
        bases = np.zeros(n)
        for nid, node in self.nodes.items():
            bases[id_to_idx[nid]] = node["base"]
        
        # Build adjacency matrix
        # adj[i, j] = influence of node j on node i
        adj = np.zeros((n, n))
        for source_id, target_id, edge_value in self.edges:
            if source_id in id_to_idx and target_id in id_to_idx:
                src_idx = id_to_idx[source_id]
                tgt_idx = id_to_idx[target_id]
                # Source influences target: target's strength affected by source
                adj[tgt_idx, src_idx] += edge_value
        
        # Initialize current values (neutral in logit space)
        current = np.zeros(n)
        
        # Damped iterative propagation
        for _ in range(iterations):
            # Influence = sum of (edge_value * source_current)
            # We use the current strength (in logit space) of sources
            influence = adj @ current
            
            # Update: base + damped influence
            current = bases + (1.0 / d) * influence
        
        # Apply sigmoid to get final strengths in [0, 1]
        final_strengths = sigmoid(current)
        
        # Store results back in nodes
        for nid in node_ids:
            idx = id_to_idx[nid]
            self.nodes[nid]["current"] = current[idx]
            self.nodes[nid]["final_strength"] = float(final_strengths[idx])
        
        self._strengths_computed = True
    
    def get_min_utility(self) -> float:
        """
        Compute minimum average utility across all agent worlds.
        
        This implements Minimax Regret:
        - Group arguments by agent (each agent represents a world)
        - Compute average strength per agent
        - Return the minimum across all agents
        
        If any world yields low utility, the decision is fragile.
        
        Returns:
            Minimum utility score in [0.0, 1.0]
            Returns 0.5 (neutral) if no nodes exist
        """
        if not self._strengths_computed:
            self.update_strengths()
        
        if len(self.nodes) == 0:
            return 0.5  # Neutral when no arguments
        
        # Group arguments by agent
        agent_strengths: Dict[str, List[float]] = {}
        for node in self.nodes.values():
            agent_id = node["agent_id"]
            strength = node["final_strength"]
            
            if agent_id not in agent_strengths:
                agent_strengths[agent_id] = []
            agent_strengths[agent_id].append(strength)
        
        if len(agent_strengths) == 0:
            return 0.5
        
        # Compute average strength per agent
        agent_utilities = []
        for agent_id, strengths in agent_strengths.items():
            avg_strength = sum(strengths) / len(strengths)
            agent_utilities.append(avg_strength)
        
        # Return minimum (worst-case world)
        return min(agent_utilities)
    
    def get_graph_state(self) -> Dict:
        """
        Export the current graph state for debugging/visualization.
        
        Returns:
            Dictionary with nodes, edges, and global_min_utility
        """
        if not self._strengths_computed:
            self.update_strengths()
        
        nodes_export = []
        for nid, node in self.nodes.items():
            nodes_export.append({
                "id": nid,
                "agent": node["agent_id"],
                "base_score": node["base"],
                "final_strength": node["final_strength"]
            })
        
        edges_export = []
        for source_id, target_id, edge_value in self.edges:
            edges_export.append({
                "source": source_id,
                "target": target_id,
                "type": "SUPPORT" if edge_value > 0 else "ATTACK"
            })
        
        return {
            "nodes": nodes_export,
            "edges": edges_export,
            "global_min_utility": self.get_min_utility()
        }
    
    def reset(self) -> None:
        """Clear all nodes and edges."""
        self.nodes.clear()
        self.edges.clear()
        self._strengths_computed = False
