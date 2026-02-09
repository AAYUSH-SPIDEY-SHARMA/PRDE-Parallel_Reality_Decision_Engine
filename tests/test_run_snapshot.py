"""
Unit Tests for PRDE Run Snapshot
Phase 6.1 / Task 2

Tests verify:
1. Immutability of snapshots
2. Deep copy protection
3. Serialization/deserialization
4. Schema correctness
"""

import pytest
import sys
import os
import json

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from prde.run_snapshot import (
    RunSnapshot,
    AgentSnapshot,
    SnapshotBuilder,
    SnapshotError,
    SnapshotSerializationError,
    deep_copy
)


class TestDeepCopy:
    """Tests for deep copy utility."""
    
    def test_nested_dict_copy(self):
        """Should deep copy nested dicts."""
        original = {"a": {"b": {"c": 1}}}
        copy = deep_copy(original)
        copy["a"]["b"]["c"] = 2
        assert original["a"]["b"]["c"] == 1
    
    def test_list_copy(self):
        """Should deep copy lists."""
        original = [[1, 2], [3, 4]]
        copy = deep_copy(original)
        copy[0][0] = 99
        assert original[0][0] == 1


class TestAgentSnapshot:
    """Tests for AgentSnapshot class."""
    
    def test_to_dict(self):
        """to_dict should produce valid dict."""
        agent = AgentSnapshot(
            agent_id="agent-1",
            role="Baseline",
            world_id="world-1",
            thought_signature_chain=["sig1", "sig2"]
        )
        d = agent.to_dict()
        assert d["agent_id"] == "agent-1"
        assert d["role"] == "Baseline"
    
    def test_from_dict(self):
        """from_dict should reconstruct agent."""
        data = {
            "agent_id": "agent-1",
            "role": "Optimistic",
            "world_id": "world-1",
            "thought_signature_chain": ["sig1"]
        }
        agent = AgentSnapshot.from_dict(data)
        assert agent.agent_id == "agent-1"
        assert agent.role == "Optimistic"


class TestRunSnapshot:
    """Tests for RunSnapshot class."""
    
    @pytest.fixture
    def sample_snapshot(self):
        """Create sample snapshot for testing."""
        return RunSnapshot(
            run_id="test-run-123",
            input_query="Should we invest in solar energy?",
            decision_context={"decision_id": "dec-1", "query": "test"},
            world_models=[
                {"world_id": "w1", "world_type": "OPTIMISTIC"},
                {"world_id": "w2", "world_type": "BASELINE"},
                {"world_id": "w3", "world_type": "PESSIMISTIC"}
            ],
            agents=[
                AgentSnapshot("a1", "Optimistic", "w1", []),
                AgentSnapshot("a2", "Baseline", "w2", []),
                AgentSnapshot("a3", "Pessimistic", "w3", [])
            ],
            debate_history=[{"arg": "test"}],
            qbaf_state={"nodes": 3},
            sprt_state={"status": "ROBUST", "rounds_executed": 5},
            final_status="CONVERGED_ROBUST",
            final_utility=0.85,
            refusal_reason=None,
            audit_hash_head="abc123hash"
        )
    
    def test_properties_return_copies(self, sample_snapshot):
        """Properties should return deep copies."""
        ctx = sample_snapshot.decision_context
        ctx["decision_id"] = "modified"
        assert sample_snapshot.decision_context["decision_id"] == "dec-1"
    
    def test_world_models_immutable(self, sample_snapshot):
        """World models should be immutable."""
        worlds = sample_snapshot.world_models
        worlds[0]["world_type"] = "MODIFIED"
        assert sample_snapshot.world_models[0]["world_type"] == "OPTIMISTIC"
    
    def test_run_id_accessible(self, sample_snapshot):
        """run_id should be accessible."""
        assert sample_snapshot.run_id == "test-run-123"
    
    def test_final_status_accessible(self, sample_snapshot):
        """final_status should be accessible."""
        assert sample_snapshot.final_status == "CONVERGED_ROBUST"
    
    def test_to_dict(self, sample_snapshot):
        """to_dict should produce complete dict."""
        d = sample_snapshot.to_dict()
        assert d["run_id"] == "test-run-123"
        assert len(d["world_models"]) == 3
        assert len(d["agents"]) == 3
    
    def test_to_json(self, sample_snapshot):
        """to_json should produce valid JSON."""
        json_str = sample_snapshot.to_json()
        parsed = json.loads(json_str)
        assert parsed["run_id"] == "test-run-123"
    
    def test_from_dict(self, sample_snapshot):
        """from_dict should reconstruct snapshot."""
        d = sample_snapshot.to_dict()
        restored = RunSnapshot.from_dict(d)
        assert restored.run_id == "test-run-123"
        assert restored.final_utility == 0.85
    
    def test_from_json(self, sample_snapshot):
        """from_json should reconstruct snapshot."""
        json_str = sample_snapshot.to_json()
        restored = RunSnapshot.from_json(json_str)
        assert restored.run_id == sample_snapshot.run_id
    
    def test_equality(self, sample_snapshot):
        """Equal snapshots should compare equal."""
        json_str = sample_snapshot.to_json()
        restored = RunSnapshot.from_json(json_str)
        assert sample_snapshot == restored
    
    def test_get_world_by_type(self, sample_snapshot):
        """get_world_by_type should find world."""
        world = sample_snapshot.get_world_by_type("PESSIMISTIC")
        assert world is not None
        assert world["world_id"] == "w3"
    
    def test_get_rounds_executed(self, sample_snapshot):
        """get_rounds_executed should return count."""
        assert sample_snapshot.get_rounds_executed() == 5
    
    def test_is_refusal_false(self, sample_snapshot):
        """is_refusal should return False for ROBUST."""
        assert not sample_snapshot.is_refusal()
    
    def test_is_refusal_true(self):
        """is_refusal should return True for FAILED_UNCERTAIN."""
        snapshot = RunSnapshot(
            run_id="test",
            input_query="test",
            decision_context={},
            world_models=[{}, {}, {}],
            agents=[],
            debate_history=[],
            qbaf_state={},
            sprt_state={},
            final_status="FAILED_UNCERTAIN",
            final_utility=0.5,
            refusal_reason="Test refusal",
            audit_hash_head=None
        )
        assert snapshot.is_refusal()


class TestSnapshotBuilder:
    """Tests for SnapshotBuilder class."""
    
    def test_from_prde_result(self):
        """Should build snapshot from PRDE result."""
        from unittest.mock import Mock
        
        # Mock result
        result = {
            "status": "CONVERGED_ROBUST",
            "decision_context": {"decision_id": "test-123", "query": "test"},
            "worlds": [
                {"world_id": "w1", "world_type": "OPTIMISTIC"},
                {"world_id": "w2", "world_type": "BASELINE"},
                {"world_id": "w3", "world_type": "PESSIMISTIC"}
            ],
            "debate_history": [],
            "qbaf_state": {},
            "sprt_state": {},
            "final_utility": 0.8,
            "refusal_reason": None
        }
        
        # Mock agents
        class MockAgent:
            def __init__(self, agent_id, role, world_id):
                self.agent_id = agent_id
                self.role = Mock()
                self.role.value = role
                self._signature_history = []
                self.world_model = {"world_id": world_id}
        
        agents = [
            MockAgent("a1", "Optimistic", "w1"),
            MockAgent("a2", "Baseline", "w2"),
            MockAgent("a3", "Pessimistic", "w3")
        ]
        
        snapshot = SnapshotBuilder.from_prde_result(
            result=result,
            input_query="Should we invest?",
            agents=agents,
            audit_hash_head="hash123"
        )
        
        assert snapshot.run_id == "test-123"
        assert snapshot.final_status == "CONVERGED_ROBUST"
        assert len(snapshot.agents) == 3


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
