"""
PRDE Provenance Fingerprint Engine Tests
Phase 6.2 / Test Suite 1

Tests for:
- ProvenanceGraph construction
- Node canonicalization
- Structural fingerprinting
- Semantic fingerprinting
- Decision entropy
- Reasoning drift detection
"""

import pytest
from unittest.mock import Mock, patch
import hashlib
import json

from prde.run_snapshot import RunSnapshot, AgentSnapshot
from prde.security.provenance import (
    ProvenanceGraph,
    ProvenanceNode,
    ReasoningType,
    detect_reasoning_drift,
    compute_hash,
    canonical_json,
    ProvenanceError,
    GraphCorruptionError
)


# Test fixtures

@pytest.fixture
def sample_snapshot():
    """Create a sample snapshot for testing."""
    return RunSnapshot(
        run_id="test-run-001",
        input_query="Should we expand into market X?",
        decision_context={"type": "business_decision"},
        world_models=[
            {"world_id": "optimistic", "type": "optimistic"},
            {"world_id": "baseline", "type": "baseline"},
            {"world_id": "pessimistic", "type": "pessimistic"}
        ],
        agents=[
            AgentSnapshot("agent-1", "Optimistic", "optimistic", []),
            AgentSnapshot("agent-2", "Baseline", "baseline", []),
            AgentSnapshot("agent-3", "Pessimistic", "pessimistic", [])
        ],
        debate_history=[
            {
                "argument_id": "arg-1",
                "agent_id": "agent-1",
                "type": "SUPPORT",
                "target_argument_id": None,
                "weight": 0.8,
                "turn_index": 0,
                "summary": "Market X shows strong growth potential"
            },
            {
                "argument_id": "arg-2",
                "agent_id": "agent-3",
                "type": "ATTACK",
                "target_argument_id": "arg-1",
                "weight": 0.6,
                "turn_index": 1,
                "summary": "Competition is fierce in market X"
            },
            {
                "argument_id": "arg-3",
                "agent_id": "agent-2",
                "type": "SUPPORT",
                "target_argument_id": "arg-1",
                "weight": 0.7,
                "turn_index": 2,
                "summary": "Our product has unique advantages"
            }
        ],
        qbaf_state={},
        sprt_state={},
        final_status="CONVERGED_ROBUST",
        final_utility=0.72,
        refusal_reason=None,
        audit_hash_head="abc123"
    )


@pytest.fixture
def empty_debate_snapshot():
    """Snapshot with no debate history."""
    return RunSnapshot(
        run_id="test-run-empty",
        input_query="Empty test",
        decision_context={},
        world_models=[{}, {}, {}],
        agents=[
            AgentSnapshot("a1", "Optimistic", "w1", []),
            AgentSnapshot("a2", "Baseline", "w2", []),
            AgentSnapshot("a3", "Pessimistic", "w3", [])
        ],
        debate_history=[],
        qbaf_state={},
        sprt_state={},
        final_status="CONVERGED_ROBUST",
        final_utility=0.5,
        refusal_reason=None,
        audit_hash_head=None
    )


# ProvenanceGraph Construction Tests

class TestProvenanceGraphConstruction:
    """Tests for ProvenanceGraph construction."""
    
    def test_graph_initializes_with_snapshot(self, sample_snapshot):
        """Graph initializes correctly with snapshot."""
        pg = ProvenanceGraph(sample_snapshot)
        assert pg._snapshot == sample_snapshot
        assert pg._built is False
    
    def test_build_graph_creates_nodes(self, sample_snapshot):
        """Building graph creates nodes from debate history."""
        pg = ProvenanceGraph(sample_snapshot)
        pg.build_graph()
        
        # Should have ROOT + 3 argument nodes
        assert len(pg.nodes) == 4
        assert "ROOT" in pg.nodes
        assert "arg-1" in pg.nodes
        assert "arg-2" in pg.nodes
        assert "arg-3" in pg.nodes
    
    def test_build_graph_creates_edges(self, sample_snapshot):
        """Building graph creates edges from arguments."""
        pg = ProvenanceGraph(sample_snapshot)
        pg.build_graph()
        
        # arg-1 -> ROOT (no target)
        # arg-2 -> arg-1 (attacks arg-1)
        # arg-3 -> arg-1 (supports arg-1)
        assert len(pg.edges) == 3
    
    def test_build_graph_marks_as_built(self, sample_snapshot):
        """Building graph sets _built flag."""
        pg = ProvenanceGraph(sample_snapshot)
        assert pg._built is False
        pg.build_graph()
        assert pg._built is True
    
    def test_empty_debate_still_has_root(self, empty_debate_snapshot):
        """Empty debate creates graph with just ROOT."""
        pg = ProvenanceGraph(empty_debate_snapshot)
        pg.build_graph()
        
        assert len(pg.nodes) == 1
        assert "ROOT" in pg.nodes


# Canonicalization Tests

class TestCanonicalization:
    """Tests for node canonicalization."""
    
    def test_canonicalize_lowercases_content(self, sample_snapshot):
        """Canonicalization lowercases content."""
        pg = ProvenanceGraph(sample_snapshot)
        result = pg.canonicalize_node({"content": "UPPERCASE TEXT"})
        
        assert result["normalized_content"] == "uppercase text"
    
    def test_canonicalize_normalizes_operators(self, sample_snapshot):
        """Canonicalization normalizes logical operators."""
        pg = ProvenanceGraph(sample_snapshot)
        result = pg.canonicalize_node({"content": "We cannot do this"})
        
        assert "not can" in result["normalized_content"]
    
    def test_canonicalize_removes_fillers(self, sample_snapshot):
        """Canonicalization removes filler words."""
        pg = ProvenanceGraph(sample_snapshot)
        result = pg.canonicalize_node({"content": "This is obviously true"})
        
        # "obviously" should be removed
        assert "obviously" not in result["normalized_content"]
    
    def test_canonicalize_buckets_types(self, sample_snapshot):
        """Canonicalization buckets argument types."""
        pg = ProvenanceGraph(sample_snapshot)
        
        support_result = pg.canonicalize_node({"content": "test", "type": "SUPPORT"})
        attack_result = pg.canonicalize_node({"content": "test", "type": "ATTACK"})
        
        assert support_result["type_bucket"] == "SUPPORT"
        assert attack_result["type_bucket"] == "ATTACK"
    
    def test_canonicalize_preserves_agent_role(self, sample_snapshot):
        """Canonicalization preserves agent role."""
        pg = ProvenanceGraph(sample_snapshot)
        result = pg.canonicalize_node({"content": "test", "agent_id": "agent-1"})
        
        assert result["agent_role"] == "agent-1"


# Structural Fingerprint Tests

class TestStructuralFingerprint:
    """Tests for structural fingerprinting."""
    
    def test_structural_fingerprint_is_hash(self, sample_snapshot):
        """Structural fingerprint is a valid hash string."""
        pg = ProvenanceGraph(sample_snapshot)
        fp = pg.compute_structural_fingerprint()
        
        assert isinstance(fp, str)
        assert len(fp) == 64  # SHA256 hex
    
    def test_structural_fingerprint_is_deterministic(self, sample_snapshot):
        """Same graph produces same structural fingerprint."""
        pg1 = ProvenanceGraph(sample_snapshot)
        pg2 = ProvenanceGraph(sample_snapshot)
        
        fp1 = pg1.compute_structural_fingerprint()
        fp2 = pg2.compute_structural_fingerprint()
        
        assert fp1 == fp2
    
    def test_different_structure_different_fingerprint(self, sample_snapshot, empty_debate_snapshot):
        """Different structures produce different fingerprints."""
        pg1 = ProvenanceGraph(sample_snapshot)
        pg2 = ProvenanceGraph(empty_debate_snapshot)
        
        fp1 = pg1.compute_structural_fingerprint()
        fp2 = pg2.compute_structural_fingerprint()
        
        assert fp1 != fp2
    
    def test_structural_fingerprint_auto_builds(self, sample_snapshot):
        """Structural fingerprint auto-builds if not built."""
        pg = ProvenanceGraph(sample_snapshot)
        assert pg._built is False
        
        pg.compute_structural_fingerprint()
        assert pg._built is True


# Semantic Fingerprint Tests

class TestSemanticFingerprint:
    """Tests for semantic fingerprinting."""
    
    def test_semantic_fingerprint_is_hash(self, sample_snapshot):
        """Semantic fingerprint is a valid hash string."""
        pg = ProvenanceGraph(sample_snapshot)
        fp = pg.compute_semantic_fingerprint()
        
        assert isinstance(fp, str)
        assert len(fp) == 64
    
    def test_semantic_fingerprint_is_deterministic(self, sample_snapshot):
        """Same content produces same semantic fingerprint."""
        pg1 = ProvenanceGraph(sample_snapshot)
        pg2 = ProvenanceGraph(sample_snapshot)
        
        fp1 = pg1.compute_semantic_fingerprint()
        fp2 = pg2.compute_semantic_fingerprint()
        
        assert fp1 == fp2


# Decision Entropy Tests

class TestDecisionEntropy:
    """Tests for decision entropy calculation."""
    
    def test_entropy_is_float(self, sample_snapshot):
        """Entropy returns a float."""
        pg = ProvenanceGraph(sample_snapshot)
        entropy = pg.get_decision_entropy()
        
        assert isinstance(entropy, float)
    
    def test_entropy_is_non_negative(self, sample_snapshot):
        """Entropy is non-negative."""
        pg = ProvenanceGraph(sample_snapshot)
        entropy = pg.get_decision_entropy()
        
        assert entropy >= 0.0
    
    def test_empty_debate_zero_entropy(self, empty_debate_snapshot):
        """Empty debate has zero entropy."""
        pg = ProvenanceGraph(empty_debate_snapshot)
        entropy = pg.get_decision_entropy()
        
        assert entropy == 0.0


# Full Fingerprint Tests

class TestFullFingerprint:
    """Tests for complete fingerprint generation."""
    
    def test_get_fingerprint_returns_dict(self, sample_snapshot):
        """get_fingerprint returns a dictionary."""
        pg = ProvenanceGraph(sample_snapshot)
        fp = pg.get_fingerprint()
        
        assert isinstance(fp, dict)
    
    def test_fingerprint_has_all_fields(self, sample_snapshot):
        """Fingerprint has all required fields."""
        pg = ProvenanceGraph(sample_snapshot)
        fp = pg.get_fingerprint()
        
        assert "structural_hash" in fp
        assert "semantic_hash" in fp
        assert "dependency_depth" in fp
        assert "decision_entropy" in fp
        assert "node_count" in fp
        assert "edge_count" in fp
    
    def test_fingerprint_node_count_correct(self, sample_snapshot):
        """Fingerprint has correct node count."""
        pg = ProvenanceGraph(sample_snapshot)
        fp = pg.get_fingerprint()
        
        # ROOT + 3 arguments
        assert fp["node_count"] == 4


# Drift Detection Tests

class TestDriftDetection:
    """Tests for reasoning drift detection."""
    
    def test_detect_no_drift_identical(self, sample_snapshot):
        """Identical fingerprints show no drift."""
        pg = ProvenanceGraph(sample_snapshot)
        fp = pg.get_fingerprint()
        
        result = detect_reasoning_drift(fp, fp)
        
        assert result["drift_detected"] is False
        assert result["drift_score"] == 0.0
    
    def test_detect_drift_different_structure(self, sample_snapshot, empty_debate_snapshot):
        """Different structures detected as drift."""
        pg1 = ProvenanceGraph(sample_snapshot)
        pg2 = ProvenanceGraph(empty_debate_snapshot)
        
        fp1 = pg1.get_fingerprint()
        fp2 = pg2.get_fingerprint()
        
        result = detect_reasoning_drift(fp1, fp2)
        
        assert result["drift_detected"] is True
        assert "structural_drift" in result["drift_types"]
    
    def test_drift_score_in_range(self, sample_snapshot, empty_debate_snapshot):
        """Drift score is in [0, 1] range."""
        pg1 = ProvenanceGraph(sample_snapshot)
        pg2 = ProvenanceGraph(empty_debate_snapshot)
        
        fp1 = pg1.get_fingerprint()
        fp2 = pg2.get_fingerprint()
        
        result = detect_reasoning_drift(fp1, fp2)
        
        assert 0.0 <= result["drift_score"] <= 1.0


# Metamorphic Tests (Benign Changes)

class TestMetamorphicBenign:
    """Metamorphic tests for benign changes."""
    
    def test_whitespace_changes_dont_affect_canonicalization(self, sample_snapshot):
        """Extra whitespace doesn't affect canonicalized output."""
        pg = ProvenanceGraph(sample_snapshot)
        
        result1 = pg.canonicalize_node({"content": "hello world"})
        result2 = pg.canonicalize_node({"content": "hello   world"})
        
        # Both should normalize to same
        assert result1["normalized_content"] == result2["normalized_content"]
