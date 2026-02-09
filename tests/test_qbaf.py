"""
Unit Tests for PRDE QBAF Graph Engine

Tests verify:
1. Stability in cyclic attack graphs
2. Correct sigmoid mapping
3. Minimax regret calculation
4. Edge case handling
"""

import pytest
import numpy as np
import sys
import os

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from prde.qbaf import QBAFGraph, sigmoid, inverse_sigmoid


class TestSigmoid:
    """Tests for the sigmoid function."""
    
    def test_sigmoid_at_zero(self):
        """sigmoid(0) should equal 0.5"""
        result = sigmoid(np.array([0.0]))
        assert np.isclose(result[0], 0.5, atol=1e-10)
    
    def test_sigmoid_positive(self):
        """Large positive values should approach 1.0"""
        result = sigmoid(np.array([10.0]))
        assert result[0] > 0.9999
    
    def test_sigmoid_negative(self):
        """Large negative values should approach 0.0"""
        result = sigmoid(np.array([-10.0]))
        assert result[0] < 0.0001
    
    def test_sigmoid_symmetry(self):
        """sigmoid(-x) = 1 - sigmoid(x)"""
        x = np.array([2.5])
        assert np.isclose(sigmoid(-x), 1.0 - sigmoid(x), atol=1e-10)
    
    def test_sigmoid_numerical_stability(self):
        """Should not overflow on extreme values"""
        extreme = np.array([1000.0, -1000.0])
        result = sigmoid(extreme)
        assert np.all(np.isfinite(result))
        assert np.isclose(result[0], 1.0, atol=1e-10)
        assert np.isclose(result[1], 0.0, atol=1e-10)
    
    def test_sigmoid_vector(self):
        """Should work on arrays"""
        x = np.array([-1.0, 0.0, 1.0])
        result = sigmoid(x)
        assert len(result) == 3
        assert result[0] < 0.5 < result[2]
        assert np.isclose(result[1], 0.5)


class TestInverseSigmoid:
    """Tests for the inverse sigmoid (logit) function."""
    
    def test_inverse_at_half(self):
        """inverse_sigmoid(0.5) should equal 0"""
        result = inverse_sigmoid(0.5)
        assert np.isclose(result, 0.0, atol=1e-10)
    
    def test_inverse_sigmoid_roundtrip(self):
        """sigmoid(inverse_sigmoid(p)) should equal p"""
        for p in [0.1, 0.3, 0.5, 0.7, 0.9]:
            logit = inverse_sigmoid(p)
            recovered = sigmoid(np.array([logit]))[0]
            assert np.isclose(recovered, p, atol=1e-6)


class TestQBAFGraphBasic:
    """Basic tests for QBAFGraph."""
    
    def test_empty_graph(self):
        """Empty graph should have neutral utility."""
        graph = QBAFGraph()
        assert graph.get_min_utility() == 0.5
    
    def test_single_node(self):
        """Single node should have strength based on its weight."""
        graph = QBAFGraph()
        graph.add_node("arg1", "agent_a", 0.8)
        graph.update_strengths()
        
        # High confidence should yield high strength
        strength = graph.nodes["arg1"]["final_strength"]
        assert 0.5 < strength <= 1.0
    
    def test_node_weight_clamping(self):
        """Weights should be clamped to [0, 1]."""
        graph = QBAFGraph()
        graph.add_node("arg1", "agent_a", 1.5)  # Over 1
        graph.add_node("arg2", "agent_b", -0.5)  # Under 0
        
        assert graph.nodes["arg1"]["weight"] == 1.0
        assert graph.nodes["arg2"]["weight"] == 0.0
    
    def test_add_edge_support(self):
        """SUPPORT edge should increase target strength."""
        graph = QBAFGraph()
        graph.add_node("arg1", "agent_a", 0.7)
        graph.add_node("arg2", "agent_b", 0.5)
        graph.add_edge("arg1", "arg2", "SUPPORT")
        graph.update_strengths()
        
        # Supported node should have higher strength than if alone
        graph2 = QBAFGraph()
        graph2.add_node("arg2_alone", "agent_b", 0.5)
        graph2.update_strengths()
        
        assert graph.nodes["arg2"]["final_strength"] >= graph2.nodes["arg2_alone"]["final_strength"]
    
    def test_add_edge_attack(self):
        """ATTACK edge should decrease target strength."""
        graph = QBAFGraph()
        graph.add_node("arg1", "agent_a", 0.8)
        graph.add_node("arg2", "agent_b", 0.7)
        graph.add_edge("arg1", "arg2", "ATTACK")
        graph.update_strengths()
        
        # Attacked node should have lower strength than if alone
        graph2 = QBAFGraph()
        graph2.add_node("arg2_alone", "agent_b", 0.7)
        graph2.update_strengths()
        
        assert graph.nodes["arg2"]["final_strength"] <= graph2.nodes["arg2_alone"]["final_strength"]
    
    def test_invalid_edge_target(self):
        """Invalid edge targets should be silently ignored."""
        graph = QBAFGraph()
        graph.add_node("arg1", "agent_a", 0.7)
        
        # These should not raise
        graph.add_edge("arg1", None, "SUPPORT")
        graph.add_edge("arg1", "", "ATTACK")
        graph.add_edge("arg1", "nonexistent", "SUPPORT")
        
        assert len(graph.edges) == 0


class TestQBAFCyclicStability:
    """
    CRITICAL TEST: Stability in cyclic attack graphs.
    
    This tests the damping mechanism that prevents oscillation
    in mutual attack scenarios (Agent A attacks B, B attacks A).
    """
    
    def test_two_node_mutual_attack_stability(self):
        """
        Two agents mutually attacking should converge, not oscillate.
        
        This is the classic cyclic graph that naive implementations fail on.
        """
        graph = QBAFGraph()
        graph.add_node("arg_a", "agent_a", 0.8)
        graph.add_node("arg_b", "agent_b", 0.8)
        
        # Mutual attacks
        graph.add_edge("arg_a", "arg_b", "ATTACK")
        graph.add_edge("arg_b", "arg_a", "ATTACK")
        
        graph.update_strengths()
        
        # Both should have finite, bounded strengths
        strength_a = graph.nodes["arg_a"]["final_strength"]
        strength_b = graph.nodes["arg_b"]["final_strength"]
        
        assert 0.0 <= strength_a <= 1.0
        assert 0.0 <= strength_b <= 1.0
        
        # They should be equal due to symmetry
        assert np.isclose(strength_a, strength_b, atol=0.01)
    
    def test_three_agent_cycle_stability(self):
        """Three agents in a cycle: A attacks B, B attacks C, C attacks A."""
        graph = QBAFGraph()
        graph.add_node("a", "agent_a", 0.7)
        graph.add_node("b", "agent_b", 0.7)
        graph.add_node("c", "agent_c", 0.7)
        
        graph.add_edge("a", "b", "ATTACK")
        graph.add_edge("b", "c", "ATTACK")
        graph.add_edge("c", "a", "ATTACK")
        
        graph.update_strengths()
        
        # All should be finite and bounded
        for node in graph.nodes.values():
            assert 0.0 <= node["final_strength"] <= 1.0
    
    def test_convergence_consistency(self):
        """Running update_strengths twice should give same result."""
        graph = QBAFGraph()
        graph.add_node("a", "agent_a", 0.6)
        graph.add_node("b", "agent_b", 0.7)
        graph.add_edge("a", "b", "ATTACK")
        
        graph.update_strengths()
        first_result = graph.nodes["b"]["final_strength"]
        
        graph.update_strengths()
        second_result = graph.nodes["b"]["final_strength"]
        
        assert np.isclose(first_result, second_result, atol=1e-10)


class TestQBAFMinUtility:
    """Tests for minimax regret calculation."""
    
    def test_single_agent_utility(self):
        """Single agent utility should be its average strength."""
        graph = QBAFGraph()
        graph.add_node("arg1", "agent_a", 0.9)
        graph.add_node("arg2", "agent_a", 0.7)
        graph.update_strengths()
        
        # With no attacks, both should be above neutral
        min_util = graph.get_min_utility()
        assert min_util > 0.5
    
    def test_multi_agent_utility_takes_minimum(self):
        """Min utility should be from the weakest agent."""
        graph = QBAFGraph()
        
        # Agent A with high confidence
        graph.add_node("a1", "agent_a", 0.9)
        
        # Agent B with low confidence
        graph.add_node("b1", "agent_b", 0.2)
        
        graph.update_strengths()
        min_util = graph.get_min_utility()
        
        # Should be closer to agent B's weak position
        assert min_util < 0.5
    
    def test_attack_reduces_utility(self):
        """Strong attacks should reduce min utility."""
        # Without attack
        graph1 = QBAFGraph()
        graph1.add_node("a", "agent_a", 0.8)
        graph1.add_node("b", "agent_b", 0.8)
        graph1.update_strengths()
        util_no_attack = graph1.get_min_utility()
        
        # With attack
        graph2 = QBAFGraph()
        graph2.add_node("a", "agent_a", 0.8)
        graph2.add_node("b", "agent_b", 0.8)
        graph2.add_edge("a", "b", "ATTACK")
        graph2.update_strengths()
        util_with_attack = graph2.get_min_utility()
        
        assert util_with_attack < util_no_attack


class TestQBAFGraphState:
    """Tests for graph state export."""
    
    def test_get_graph_state_structure(self):
        """get_graph_state should return proper structure."""
        graph = QBAFGraph()
        graph.add_node("a", "agent_a", 0.7)
        graph.add_node("b", "agent_b", 0.6)
        graph.add_edge("a", "b", "ATTACK")
        
        state = graph.get_graph_state()
        
        assert "nodes" in state
        assert "edges" in state
        assert "global_min_utility" in state
        assert len(state["nodes"]) == 2
        assert len(state["edges"]) == 1


class TestQBAFReset:
    """Tests for graph reset functionality."""
    
    def test_reset_clears_graph(self):
        """Reset should clear all nodes and edges."""
        graph = QBAFGraph()
        graph.add_node("a", "agent_a", 0.7)
        graph.add_edge("a", "a", "SUPPORT")
        
        graph.reset()
        
        assert len(graph.nodes) == 0
        assert len(graph.edges) == 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
